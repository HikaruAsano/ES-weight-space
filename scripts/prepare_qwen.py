"""Prepare pinned public artifacts for local qwen_es.py runs. See docs/setup-qwen.md."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from urllib.request import urlopen


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISIONS = {
    MODEL: "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "openai/gsm8k": "e53f048856ff4f594e959d75785d2c2d37b678ee",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "google-research/google-research": "0709b1488f8a92bc7afc8324bda04729b0306f0e",
}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def download(repo, filename, destination):
    from huggingface_hub import hf_hub_download

    print(f"Preparing {repo}/{filename}")
    return Path(hf_hub_download(
        repo_id=repo, filename=filename, revision=REVISIONS[repo],
        repo_type="model" if repo == MODEL else "dataset",
        local_dir=destination, token=False,
    ))


def model(cache, check):
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    directory = cache / "model"
    if not check:
        for name in ("config.json", "generation_config.json", "tokenizer.json",
                     "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors"):
            download(MODEL, name, directory)
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if config.model_type != "qwen2" or not tokenizer.chat_template:
        raise ValueError("invalid model configuration or missing chat template")
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as weights:
        if "model.embed_tokens.weight" not in weights.keys():
            raise ValueError("incomplete Qwen weights")
    print("Model configuration, tokenizer and safetensors header verified.")


def save_rows(path, rows):
    lines = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    write(path, "".join(lines).encode())


def prepare_gsm8k(cache):
    import pyarrow.parquet as parquet

    for split in ("train", "test"):
        path = download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", cache / "raw")
        save_rows(cache / "gsm8k" / f"{split}.jsonl", parquet.read_table(path).to_pylist())


def prepare_ifeval(cache):
    import nltk

    path = download("google/IFEval", "ifeval_input_data.jsonl", cache / "raw")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    random.Random("ifeval:partition:v1").shuffle(rows)
    k = math.ceil(len(rows) / 5)
    save_rows(cache / "ifeval" / "train.jsonl", rows[k:])
    save_rows(cache / "ifeval" / "test.jsonl", rows[:k])
    source = "google-research/google-research"
    url = f"https://raw.githubusercontent.com/{source}/{REVISIONS[source]}/instruction_following_eval"
    directory = cache / "google-research" / "instruction_following_eval"
    for name in ("evaluation_lib", "instructions", "instructions_registry", "instructions_util"):
        path = directory / f"{name}.py"
        with urlopen(f"{url}/{path.name}", timeout=60) as response:
            data = response.read()
        compile(data, str(path), "exec")
        write(path, data)
    if not nltk.download("punkt_tab", download_dir=str(cache / "nltk_data"), raise_on_error=True):
        raise RuntimeError("NLTK punkt_tab download failed")


def validate_data(cache, task):
    result = {}
    counts = (7473, 1319) if task == "gsm8k" else (432, 109)
    for split, count in zip(("train", "test"), counts):
        relative = f"{task}/{split}.jsonl"
        data = (cache / relative).read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        if len(rows) != count:
            raise ValueError(f"expected {count} rows in {relative}, got {len(rows)}")
        for row in rows:
            if task == "gsm8k":
                if not row["question"] or "####" not in row["answer"]:
                    raise ValueError("invalid GSM8K row")
            elif not row["prompt"] or len(row["kwargs"]) != len(row["instruction_id_list"]):
                raise ValueError("invalid IFEval row")
        result[relative] = hashlib.sha256(data).hexdigest()
        print(f"Verified {relative} ({count} rows)")
    return result


def manifest(path, sources, hashes, check):
    record = {"revisions": {k: REVISIONS[k] for k in sources}, "sha256": hashes}
    if check:
        if json.loads(path.read_bytes()) != record:
            raise ValueError(f"cache disagrees with {path}")
    else:
        write(path, (json.dumps(record, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--skip-ifeval", action="store_true")
    parser.add_argument("--check", action="store_true", help="check cached assets offline")
    args = parser.parse_args()
    cache = args.cache.resolve()
    if not args.check and os.environ.get("PBS_JOBID"):
        parser.error("use --check inside PBS")
    os.environ["NLTK_DATA"] = str(cache / "nltk_data")
    os.environ["HF_HOME"] = str(cache / "huggingface")
    if args.check:
        os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"

    import torch

    if torch.version.cuda != "12.4":
        raise RuntimeError(f"expected torch with CUDA 12.4, got {torch.version.cuda!r}")
    print(f"PyTorch {torch.__version__}, CUDA build {torch.version.cuda}")
    model(cache, args.check)
    if not args.check:
        prepare_gsm8k(cache)
    hashes = validate_data(cache, "gsm8k")
    manifest(cache / "gsm8k-manifest.json", [MODEL, "openai/gsm8k"], hashes, args.check)
    if not args.skip_ifeval:
        if not args.check:
            prepare_ifeval(cache)
        sys.path.insert(0, str(cache / "google-research"))
        from instruction_following_eval import evaluation_lib, instructions_util

        if not callable(evaluation_lib.test_instruction_following_strict):
            raise ValueError("IFEval strict evaluator unavailable")
        instructions_util.count_sentences("Check the offline tokenizer.")
        hashes.update(validate_data(cache, "ifeval"))
        manifest(cache / "manifest.json", REVISIONS, hashes, args.check)
    print(f"Ready at {cache}")


if __name__ == "__main__":
    main()
