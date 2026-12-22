"""A dependency-free, offline blockwise ES pilot. See docs/pilot.md."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path

BLOCKS, WIDTH, PAIRS, STEPS = 6, 6, 16, 24
DIM = BLOCKS * WIDTH
SIGMA, RATE, FOCUS_RATIO = 0.08, 0.32, 5
MODES = ("uniform", "score_only", "weight_stats", "shuffled")
ACTIONS = [{"focus": i} for i in [None, *range(BLOCKS)]]


def validate(action):
    if type(action) is not dict or set(action) != {"focus"}:
        raise ValueError('expected exactly {"focus": null} or {"focus": block_index}')
    i = action["focus"]
    if i is not None and (type(i) is not int or i not in range(BLOCKS)):
        raise ValueError("focus must be null or a valid integer block index")
    return i


def scales(focus):
    """Keep the trace of the search covariance fixed, including the control."""
    var = [FOCUS_RATIO if b == focus else 1 for b in range(BLOCKS)]
    return [math.sqrt(v / statistics.mean(var)) for v in var for _ in range(WIDTH)]


def make_task(seed):
    rng = random.Random(f"task:{seed}")
    target = [rng.choice((-1, 1)) for _ in range(DIM)]
    weights = [1.0, 0.45] + [0.025] * (BLOCKS - 2)
    rng.shuffle(weights)
    norm = sum(weights) * WIDTH

    def score(x):
        return 1 - sum(weights[j // WIDTH] * (v - target[j]) ** 2
                       for j, v in enumerate(x)) / norm

    return score


def generation(x, focus, rng, score, t):
    s = scales(focus)
    sums, squares = [0.0] * DIM, [0.0] * DIM
    for _ in range(PAIRS):
        u = [rng.gauss(0, scale) for scale in s]
        plus = score([v + SIGMA * z for v, z in zip(x, u)])
        minus = score([v - SIGMA * z for v, z in zip(x, u)])
        h = (plus - minus) / (2 * SIGMA)
        for j, z in enumerate(u):
            hz = h * z
            sums[j] += hz
            squares[j] += hz * hz

    # Off-diagonal pair products estimate squared gradient by block.
    # s^2 corrects the covariance of h*u before comparing different blocks.
    sensitivity = [sum((sums[j] ** 2 - squares[j]) / s[j] ** 4
                       for j in range(b * WIDTH, (b + 1) * WIDTH))
                   / (PAIRS * (PAIRS - 1)) for b in range(BLOCKS)]
    rate = RATE * (1.0 - 0.85 * t / (STEPS - 1))
    length = math.sqrt(sum(v * v for v in sums))
    if length:
        x = [v + rate * z / length for v, z in zip(x, sums)]
    return x, sensitivity


def choose(mode, history, rng):
    """The controller cannot inspect the task, target, seed or raw ES samples."""
    if not history or mode == "uniform":
        return {"focus": None}
    if mode == "score_only":
        # Explore each arm once, then use optimistic average center-score gain.
        gains = [[] for _ in range(BLOCKS)]
        for row in history:
            if row["focus"] is not None:
                gains[row["focus"]].append(row["gain"])
        unused = [i for i, values in enumerate(gains) if not values]
        if unused:
            return {"focus": rng.choice(unused)}
        index = [statistics.mean(v) + 0.025 * math.sqrt(math.log(len(history)) / len(v))
                 for v in gains]
    else:
        index = history[-1]["sensitivity"]
    return {"focus": max(range(BLOCKS), key=index.__getitem__)}


def run(seed, mode, actions=None):
    if mode not in (*MODES, "external"):
        raise ValueError("unknown mode")
    if mode == "external":
        if type(actions) is not list or len(actions) > STEPS:
            raise ValueError(f"actions must be a JSON list of at most {STEPS} objects")
        for action in actions:
            validate(action)
        if actions and actions[0]["focus"] is not None:
            raise ValueError("the first action must use uniform exploration")
    score = make_task(seed)
    noise = random.Random(f"noise:{seed}")
    ctrl = random.Random(f"ctrl:{seed}")
    x, history = [0.0] * DIM, []
    current = score(x)
    steps = len(actions) if mode == "external" else STEPS
    for t in range(steps):
        action = actions[t] if mode == "external" else choose(mode, history, ctrl)
        focus = validate(action)
        x, signal = generation(x, focus, noise, score, t)
        after = score(x)
        row = {"focus": focus, "score": after, "gain": after - current}
        if mode == "shuffled":
            ctrl.shuffle(signal)
        if mode in ("weight_stats", "shuffled", "external"):
            row["sensitivity"] = signal
        history.append(row)
        current = after
    return {"history": history, "score": current,
            "evaluations": 1 + steps * (2 * PAIRS + 1),
            "remaining_steps": STEPS - steps,
            "allowed_actions": [] if steps == STEPS else ACTIONS if steps else ACTIONS[:1]}


def first_hit(result, target):
    """Return (attained, capped call count), checking only deployable centers."""
    if target <= 0:  # The quadratic's initial score is zero by construction.
        return True, 1
    for t, row in enumerate(result["history"], 1):
        if row["score"] >= target:
            return True, 1 + t * (2 * PAIRS + 1)
    return False, result["evaluations"]


def compare(seed, count, target=0.80):
    if count < 2:
        raise ValueError("use at least two seeds for paired standard errors")
    if not math.isfinite(target):
        raise ValueError("target must be finite")
    runs = {m: [run(s, m) for s in range(seed, seed + count)] for m in MODES}
    reference = [first_hit(r, target) for r in runs["uniform"]]
    report = {}
    for name, group in runs.items():
        final = [r["score"] for r in group]
        paired = [v - ref["score"] for v, ref in zip(final, runs["uniform"])]
        hits = [first_hit(r, target) for r in group]
        costs = [v - ref for (_, v), (_, ref) in zip(hits, reference)]
        report[name] = {
            "mean_final": statistics.mean(final),
            "mean_over_steps": statistics.mean(
                row["score"] for r in group for row in r["history"]),
            "delta_vs_uniform": statistics.mean(paired),
            "paired_se": statistics.stdev(paired) / math.sqrt(count),
            "reached_fraction": sum(hit for hit, _ in hits) / count,
            "restricted_mean_evaluations": statistics.mean(v for _, v in hits),
            "evaluations_delta_vs_uniform": statistics.mean(costs),
            "evaluations_paired_se": statistics.stdev(costs) / math.sqrt(count),
        }
    return {"task": "synthetic_block_quadratic", "first_seed": seed, "seeds": count,
            "target": target, "evaluations_per_run": runs["uniform"][0]["evaluations"],
            "results": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("compare", help="benchmark four non-LLM controllers")
    bench.add_argument("--seed", type=int, default=0)
    bench.add_argument("--seeds", type=int, default=32)
    bench.add_argument("--target", type=float, default=0.80,
                       help="first center score to reach (default 0.80)")
    step = commands.add_parser("step", help="replay the supplied action prefix")
    step.add_argument("--seed", type=int, default=7)
    step.add_argument("--actions", type=Path, help="JSON array, starts with a uniform action")
    args = parser.parse_args()
    try:
        if args.command == "compare":
            result = compare(args.seed, args.seeds, args.target)
        else:
            actions = ([{"focus": None}] if args.actions is None
                       else json.loads(args.actions.read_text(encoding="utf-8")))
            result = run(args.seed, "external", actions)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
