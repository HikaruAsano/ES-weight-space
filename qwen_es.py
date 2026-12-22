"""Six-block mirrored ES on a local causal LM. See docs/qwen.md."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

import pilot

TASKS = ("gsm8k", "ifeval")
OBSERVATIONS = ("score_only", "weight_stats", "shuffled", "errors")
NUMBER = re.compile(r"####[ \t]*([-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)\s*\Z")


def digest(obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def answer(text):
    match = NUMBER.search(text)
    return Decimal(match[1].replace(",", "")) if match else None


def judge(task, row, text):
    """Return the failure category, or None for strict success."""
    if task == "gsm8k":
        expected = answer(row["answer"])
        if expected is None:
            raise ValueError("GSM8K label must end in #### and a number")
        result = answer(text)
        if result is None:
            return "invalid_format"
        return None if result == expected else "wrong_answer"
    from instruction_following_eval import evaluation_lib

    # Arrow fills missing kwargs with None, which the official checker rejects.
    kwargs = [{k: v for k, v in args.items() if v is not None} for args in row["kwargs"]]
    if not kwargs or len(kwargs) != len(row["instruction_id_list"]):
        raise ValueError("malformed IFEval constraints")
    example = evaluation_lib.InputExample(
        key=row["key"], prompt=row["prompt"],
        instruction_id_list=row["instruction_id_list"], kwargs=kwargs,
    )
    # A checker may generate defaults with Python's module-level RNG.
    rng = random.getstate()
    try:
        random.seed(f"ifeval:{row['key']}")
        result = evaluation_lib.test_instruction_following_strict(example, {row["prompt"]: text})
    finally:
        random.setstate(rng)
    return None if result.follow_all_instructions else "instruction_violation"


def rows_for(task, split, path):
    if path:
        with open(path, encoding="utf-8") as source:
            return [json.loads(line) for line in source if line.strip()]
    from datasets import load_dataset

    if task == "gsm8k":
        return list(load_dataset("openai/gsm8k", "main", split=split, token=False))
    return list(load_dataset("google/IFEval", split="train", token=False))


def prompt(task, row):
    if task == "gsm8k":
        return row["question"] + "\nSolve step by step. End with #### followed by the numeric answer."
    return row["prompt"]


def prepare_data(args):
    """Keep the held-out partition independent of the perturbation seed."""
    task = args.task
    train = rows_for(task, "train", args.train_file)

    def partition(rows):
        rows = list(rows)
        random.Random("ifeval:partition:v1").shuffle(rows)
        k = math.ceil(len(rows) / 5)
        return rows[k:], rows[:k]

    if task == "ifeval" and not args.heldout_file:
        train, heldout = partition(train)
    else:
        heldout = rows_for(task, "test", args.heldout_file)
    names = {"train": task, "heldout": task}
    pools = {"train": train, "heldout": heldout}
    if args.retention_task:
        other = names["retention"] = args.retention_task
        pool = rows_for(other, "test", args.retention_file)
        if other == "ifeval" and not args.retention_file:
            _, pool = partition(pool)
        pools["retention"] = pool
    if "ifeval" in names.values():
        from langdetect import DetectorFactory

        DetectorFactory.seed = 0
    seen = set()
    data = {}
    # Reserve selected evaluation questions before taking the fixed search batch.
    for key in ("heldout", "retention", "train"):
        if key not in pools:
            continue
        name = names[key]
        size = args.batch_size if key == "train" else args.heldout_size
        rng = random.Random(f"train:{args.seed}" if key == "train" else f"test:{name}")
        rng.shuffle(pools[key])
        selected = []
        for row in pools[key]:
            question = " ".join(row["question" if name == "gsm8k" else "prompt"].split())
            if not question or question in seen:
                continue
            if name == "gsm8k" and answer(row["answer"]) is None:
                raise ValueError("invalid GSM8K label")
            seen.add(question)
            selected.append(row)
            if len(selected) == size:
                break
        if len(selected) < size:
            raise ValueError(f"need {size} distinct, disjoint examples for {key}")
        data[key] = (name, selected)
    return data


def block_id(name, depth):
    match = re.fullmatch(r"(?:.*\.)?layers\.(\d+)\.(self_attn|mlp)\..*\.weight", name)
    if not match:
        return None
    layer = int(match[1])
    if not 0 <= layer < depth:
        raise ValueError(f"invalid layer number in {name}")
    return 2 * (3 * layer // depth) + int(match[2] == "mlp")


def scales(sizes, focus):
    if len(sizes) != 6 or min(sizes) <= 0:
        raise ValueError("expected six nonempty attention/MLP groups")
    pilot.validate({"focus": focus})
    weights = [pilot.FOCUS_RATIO if i == focus else 1 for i in range(6)]
    norm = sum(n * w for n, w in zip(sizes, weights)) / sum(sizes)
    return [math.sqrt(w / norm) for w in weights]


def noise_seed(seed, step, pair, name):
    # Perturbations do not depend on the arm, sign or iteration order.
    return int(digest([seed, step, pair, name])[:15], 16)


def coefficients(scores, sigma):
    return [(a - b) / (2 * sigma) for a, b in zip(scores[::2], scores[1::2])]


class ModelES:
    """Keep one FP32 center. Stream noise and the update one tensor at a time."""

    def __init__(self, args):
        import torch
        import transformers

        self.args = args
        self.torch = torch
        self.cuda = args.device == "cuda"
        torch.manual_seed(args.seed)
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        params = dict(revision=args.revision, local_files_only=args.local_files_only,
                      trust_remote_code=False, token=False)
        tok = transformers.AutoTokenizer.from_pretrained(args.model, **params)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        self.tok = tok
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=getattr(torch, args.dtype), **params,
        ).to(args.device).eval()
        self.model.requires_grad_(False)
        self.parts = []
        self.sizes = [0] * 6
        for name, p in self.model.named_parameters():
            group = block_id(name, self.model.config.num_hidden_layers)
            if group is not None and p.ndim == 2:
                self.sizes[group] += p.numel()
                self.parts.append((name, p, group, p.detach().to(torch.float32, copy=True)))
        scales(self.sizes, None)
        self.dim = sum(self.sizes)
        local = Path(args.model)
        self.metadata = {
            "sizes": self.sizes, "model_commit": getattr(self.model.config, "_commit_hash", None),
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name() if self.cuda else "cpu",
            "cuda": torch.version.cuda,
            "structure": digest([(n, list(p.shape)) for n, p, _, _ in self.parts]),
            "local_model_files": digest([
                (p.name, p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted(local.iterdir())
                if p.is_file() and p.suffix in (".safetensors", ".bin", ".json", ".model")
            ]) if local.is_dir() else None,
        }

    def noise(self, name, center, step, pair):
        generator = self.torch.Generator(device=center.device)
        generator.manual_seed(noise_seed(self.args.seed, step, pair, name))
        return self.torch.randn(center.shape, dtype=center.dtype,
                                generator=generator, device=center.device)

    def restore(self):
        for _, p, _, center in self.parts:
            p.copy_(center)

    def candidate(self, step, focus, pair, sign):
        """Write from the FP32 center, never by reversing a rounded add."""
        s = scales(self.sizes, focus)
        norm2 = self.torch.zeros((), dtype=self.torch.float64, device=self.args.device)
        for name, p, b, center in self.parts:
            u = self.noise(name, center, step, pair)
            p.copy_(u.mul_(sign * self.args.sigma * s[b]).add_(center))
            # Measure the actual perturbation after rounding both matrices.
            u.copy_(p).sub_(center.to(p.dtype))
            norm2.add_(u.square_().sum(dtype=self.torch.float64))
        return math.sqrt(norm2.item() / self.dim)

    def direction(self, step, focus, h, cross=None):
        s = scales(self.sizes, focus)
        for name, _, b, center in self.parts:
            total = self.torch.zeros_like(center)
            for pair, value in enumerate(h):
                if not value:
                    continue
                v = self.noise(name, center, step, pair).mul_(value * s[b])
                if cross is not None:
                    # Cross terms only. Correct h*u by the inverse variance
                    # in each factor, but leave the ES update uncorrected.
                    dot = (v * total).sum(dtype=self.torch.float64)
                    cross[b].add_(dot, alpha=2 / s[b] ** 4)
                total.add_(v)
            yield center, total

    def estimate(self, step, focus, h):
        torch = self.torch
        cross = torch.zeros(6, dtype=torch.float64, device=self.args.device)
        norm2 = torch.zeros((), dtype=torch.float64, device=self.args.device)
        if any(h):
            for _, total in self.direction(step, focus, h, cross):
                norm2.add_(total.square_().sum(dtype=torch.float64))
        sens = (cross / (len(h) * (len(h) - 1))).tolist()
        rms = math.sqrt(norm2.item() / self.dim)
        rate = self.args.update_rms * (1 - 0.85 * step / max(1, self.args.steps - 1))
        return sens, rate / rms if rms else 0.0

    def update(self, step, focus, h, multiplier):
        if multiplier:
            for center, total in self.direction(step, focus, h):
                center.add_(total, alpha=multiplier)
            self.restore()

    def evaluate(self, task, rows):
        torch, tok, args = self.torch, self.tok, self.args
        errors = {}
        tokens_in = tokens_out = 0
        seconds = gpu_seconds = 0.0
        for i in range(0, len(rows), args.microbatch_size):
            batch = rows[i:i + args.microbatch_size]
            prompts = [tok.apply_chat_template(
                [{"role": "user", "content": prompt(task, row)}],
                tokenize=False, add_generation_prompt=True,
            ) for row in batch]
            ids = tok(prompts, return_tensors="pt", padding=True,
                      add_special_tokens=False).to(args.device)
            tokens_in += ids.attention_mask.sum().item()
            if self.cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
            before = time.perf_counter()
            with torch.inference_mode():
                generated = self.model.generate(
                    **ids, do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
                    pad_token_id=tok.pad_token_id, use_cache=True,
                )
            if self.cuda:
                end.record()
                end.synchronize()
                gpu_seconds += start.elapsed_time(end) / 1000
            seconds += time.perf_counter() - before
            suffixes = generated[:, ids.input_ids.shape[1]:].tolist()
            eos = self.model.generation_config.eos_token_id
            ends = set(eos if isinstance(eos, list) else [eos])
            for row, ids_out in zip(batch, suffixes):
                tokens_out += next((j for j, t in enumerate(ids_out, 1) if t in ends), len(ids_out))
                text = tok.decode(ids_out, skip_special_tokens=True)
                error = judge(task, row, text)
                if error:
                    errors[error] = errors.get(error, 0) + 1
        return {
            "score": (len(rows) - sum(errors.values())) / len(rows), "error_counts": errors,
            "input_tokens": tokens_in, "generated_tokens": tokens_out,
            "generation_seconds": seconds, "generation_cuda_seconds": gpu_seconds,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if self.cuda else 0,
        }


def observe(args, history):
    mode = args.observation if args.controller in ("opus", "offline") else args.controller
    masked = []
    for step, row in enumerate(history):
        item = {k: row[k] for k in ("focus", "score", "gain")}
        if mode in ("weight_stats", "shuffled", "errors"):
            item["sensitivity"] = list(row["sensitivity"])
            if mode == "shuffled":
                random.Random(f"permutation:{args.seed}:{step}").shuffle(item["sensitivity"])
        masked.append(item)
    observation = {
        "history": masked, "target": args.target, "generation": len(history),
        "remaining_evaluations": (args.steps - len(history)) * (2 * args.pairs + 1),
        "allowed_actions": pilot.ACTIONS,
    }
    if mode == "errors":
        errors = history[-1]["error_counts"]
        observation["error_counts"] = {
            k: errors[k] for k in ("invalid_format", "wrong_answer", "instruction_violation")
            if k in errors
        }
    return observation


def decision(args, state):
    from opus_controller import ControllerPaused, OpusController

    history = state["history"]
    step = len(history)
    if not step:
        return {"focus": None}
    if (step - 1) % args.cadence:
        return {"focus": history[-1]["focus"]}
    obs = observe(args, history)
    if args.controller in pilot.MODES:
        rng = random.Random(f"ctrl:{args.seed}:{step}")
        return pilot.choose(args.controller, obs["history"], rng)
    identifier = f"qwen-{digest([state['config'], obs])[:16]}-g{step:03}"
    if args.controller == "offline":
        request = args.output / "requests" / f"{identifier}.json"
        response = args.output / "responses" / f"{identifier}.json"
        write_json(request, obs)
        if not response.is_file():
            raise ControllerPaused(f"observation in {request}, waiting for {response}")
        action = read_json(response)
    else:
        ctrl = OpusController(args.opus_directory, binary=args.binary, model=args.opus_model,
                              credits_disabled=args.credits_disabled, limit=args.limit)
        action = ctrl.choose(identifier, obs)
    pilot.validate(action)
    if action not in obs["allowed_actions"]:
        raise ValueError("action outside allowed list")
    state["decision_ids"].append(identifier)
    return action


def describe(args, engine, data):
    settings = {k: v for k, v in vars(args).items()
                if k not in ("resume", "output", "credits_disabled", "binary", "local_files_only")}
    return {
        "version": 1, "settings": settings, "runtime": engine.metadata,
        "dataset_hashes": {key: digest(value) for key, value in data.items()},
        "python": sys.version.split()[0],
    }


def report(state):
    cfg = state["config"]["settings"]
    scores = [state["initial"]["train"]["score"]] + [r["score"] for r in state["history"]]
    hit = next((i for i, score in enumerate(scores) if score >= cfg["target"]), None)
    cost = state["cost"]
    metrics = {
        "generation_tokens_per_second": cost["generated_tokens"] /
        max(1e-12, cost["generation_seconds"]),
        "training_evaluations": 1 + cfg["steps"] * (2 * cfg["pairs"] + 1),
        "independent_evaluations": 2 * len(state["final"]),
        "reached": hit is not None,
        "capped_evaluations": 1 + (hit if hit is not None else cfg["steps"]) * (2 * cfg["pairs"] + 1),
        "initial_score": scores[0], "final_score": scores[-1],
        "tie_fraction": sum(r["tie_fraction"] for r in state["history"]) / cfg["steps"],
        "mean_perturbation_rms": sum(r["perturbation_rms"] for r in state["history"]) / cfg["steps"],
    }
    for key, result in state["final"].items():
        before = state["initial"][key]["score"]
        metrics[key] = {"initial": before, "final": result["score"], "delta": result["score"] - before}
    return {"config": state["config"], "metrics": metrics, "cost": cost,
            "decision_ids": state["decision_ids"]}


def experiment(args, data, engine, start_time=None):
    """Save a compact update log. Reconstruct the center without rerunning evaluations."""
    last_save = start_time if start_time is not None else time.perf_counter()
    checkpoint = args.output / "checkpoint.json"
    config = describe(args, engine, data)
    if args.resume:
        state = read_json(checkpoint)
        if config != state["config"]:
            raise ValueError("checkpoint configuration, dataset or runtime changed")
        for step, row in enumerate(state["history"]):
            engine.update(step, row["focus"], row["h"], row["multiplier"])
    else:
        if checkpoint.exists():
            raise ValueError("existing checkpoint, use --resume or choose a new output")
        state = {"config": config, "history": [], "initial": {}, "final": {}, "cost": {},
                 "decision_ids": [], "pending": None}

    def save():
        nonlocal last_save
        now = time.perf_counter()
        cost = state["cost"]
        cost["active_wall_seconds"] = cost.get("active_wall_seconds", 0) + now - last_save
        last_save = now
        write_json(checkpoint, state)

    def evaluate(key):
        result = engine.evaluate(*data[key])
        cost = state["cost"]
        for name in ("input_tokens", "generated_tokens", "generation_seconds", "generation_cuda_seconds"):
            cost[name] = cost.get(name, 0) + result[name]
        cost["peak_gpu_bytes"] = max(cost.get("peak_gpu_bytes", 0), result["peak_gpu_bytes"])
        cost["evaluations"] = cost.get("evaluations", 0) + 1
        cost["examples"] = cost.get("examples", 0) + len(data[key][1])
        return {"score": result["score"], "error_counts": result["error_counts"]}

    for key in data:
        if key not in state["initial"]:
            state["initial"][key] = evaluate(key)
            save()
    history = state["history"]
    for step in range(len(history), args.steps):
        if state["pending"] is None:
            action = decision(args, state)
            state["pending"] = {"focus": pilot.validate(action), "scores": [], "rms": []}
            save()
        pending = state["pending"]
        focus = pending["focus"]
        try:
            for i in range(len(pending["scores"]), 2 * args.pairs):
                rms = engine.candidate(step, focus, i // 2, 1 if i % 2 == 0 else -1)
                pending["scores"].append(evaluate("train")["score"])
                pending["rms"].append(rms)
                save()
        finally:
            engine.restore()
        h = coefficients(pending["scores"], args.sigma)
        sensitivity, multiplier = engine.estimate(step, focus, h)
        engine.update(step, focus, h, multiplier)
        after = evaluate("train")
        previous = history[-1] if step else state["initial"]["train"]
        history.append({
            "focus": focus, **after, "gain": after["score"] - previous["score"],
            "sensitivity": sensitivity, "h": h, "multiplier": multiplier,
            "candidate_scores": pending["scores"],
            "tie_fraction": h.count(0.) / args.pairs,
            "perturbation_rms": sum(pending["rms"]) / len(pending["rms"]),
        })
        state["pending"] = None
        save()
        print(json.dumps({"generation": step + 1, "score": after["score"],
                          "tie_fraction": history[-1]["tie_fraction"]}), flush=True)
    for key in data:
        if key != "train" and key not in state["final"]:
            state["final"][key] = evaluate(key)
            save()
    summary = report(state)
    write_json(args.output / "summary.json", summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="one directory per run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="use smaller defaults")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--task", choices=TASKS, default="gsm8k")
    parser.add_argument("--train-file")
    parser.add_argument("--heldout-file")
    parser.add_argument("--retention-task", choices=TASKS)
    parser.add_argument("--retention-file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=float, default=0.80)
    parser.add_argument("--sigma", type=float, default=2e-4)
    parser.add_argument("--update-rms", type=float, default=2e-5)
    parser.add_argument("--controller", choices=(*pilot.MODES, "opus", "offline"), default="uniform")
    parser.add_argument("--observation", choices=OBSERVATIONS, default="weight_stats")
    parser.add_argument("--opus-directory", default="runs/opus-journal")
    parser.add_argument("--binary", default="claude")
    parser.add_argument("--opus-model", default="claude-opus-5-6")
    parser.add_argument("--credits-disabled", action="store_true")
    parser.add_argument("--limit", type=int, default=108)
    parser.add_argument("--cadence", type=int, default=4)
    defaults = {"steps": (24, 1), "pairs": (16, 2), "batch_size": (8, 2),
                "microbatch_size": (8, 2), "heldout_size": (32, 2), "max_new_tokens": (256, 64)}
    for key, (normal, smoke) in defaults.items():
        parser.add_argument("--" + key.replace("_", "-"), type=int,
                            help=f"default {normal}, smoke {smoke}")
    args = parser.parse_args(argv)
    for key, values in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, values[args.smoke])
    if min(getattr(args, k) for k in defaults) < 1 or args.pairs < 2 or args.cadence < 1:
        parser.error("positive sizes and at least two pairs required")
    if not all(math.isfinite(x) and x > 0 for x in (args.sigma, args.update_rms)):
        parser.error("sigma and update RMS must be finite and positive")
    if not 0 <= args.target <= 1:
        parser.error("target outside [0, 1]")
    if bool(args.train_file) != bool(args.heldout_file):
        parser.error("supply both --train-file and --heldout-file")
    if args.retention_task == args.task or (args.retention_file and not args.retention_task):
        parser.error("retention must use a different explicit task")
    if args.controller == "opus" and not args.credits_disabled:
        parser.error("live Opus requires confirmation that usage credits are disabled")
    return args


def main():
    from opus_controller import ControllerPaused

    args = parse_args()
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
    started = time.perf_counter()
    try:
        data = prepare_data(args)
        summary = experiment(args, data, ModelES(args), started)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except ControllerPaused as exc:
        print(f"Paused: {exc}", file=sys.stderr)
        sys.exit(75)
    except (ValueError, ImportError, OSError) as exc:
        sys.exit(f"Cannot run ES: {exc}")


if __name__ == "__main__":
    main()
