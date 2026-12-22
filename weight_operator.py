"""A small, explicit weight-space edit operator. Pure Python, row-major matrices.

The controller names an observed matrix delta by index and selects the expected
fraction of perturbation energy assigned to that direction. No code is evaluated.
In production the backend should do the same operations on one tensor at a time.
"""
import json
import math
import random

SHARES = (0.0, 0.25, 0.5, 0.75)


def flatten(matrix, shape):
    rows, cols = shape
    if not rows or not cols or len(matrix) != rows or any(len(r) != cols for r in matrix):
        raise ValueError("expected a nonempty rectangular matrix with matching shape")
    values = [float(v) for row in matrix for v in row]
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite matrix entries")
    return values


def propose(parent, past_deltas, action, rng, sigma=0.01):
    """Make antithetic candidate matrices around parent, with fixed expected energy.

    action={"axis": null, "share": 0} is isotropic. Otherwise axis is an
    observed delta index, and share is one of 0.25, 0.5 or 0.75.
    """
    if not parent or not parent[0] or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("need a nonempty parent and positive finite sigma")
    if type(action) is not dict or set(action) != {"axis", "share"}:
        raise ValueError("action must contain only axis and share")
    axis, share = action["axis"], action["share"]
    if type(share) not in (int, float) or share not in SHARES:
        raise ValueError("unsupported share")
    shape = len(parent), len(parent[0])
    x = flatten(parent, shape)
    if share == 0:
        if axis is not None:
            raise ValueError("isotropic proposals have no axis")
        v = [0.] * len(x)
    else:
        if type(axis) is not int or not 0 <= axis < len(past_deltas):
            raise ValueError("choose an observed delta")
        v = flatten(past_deltas[axis], shape)
        length = math.hypot(*v)
        if not (0 < length < math.inf):
            raise ValueError("direction must have positive finite norm")
        v = [y / length for y in v]
    rank_one = math.sqrt(share * len(x)) * rng.gauss(0, 1)
    residual = math.sqrt(1 - share)
    noise = [sigma * (rank_one * y + residual * rng.gauss(0, 1)) for y in v]

    def candidate(sign):
        out = [a + sign * b for a, b in zip(x, noise)]
        if not all(map(math.isfinite, out)):
            raise ValueError("non-finite candidate")
        return [out[j:j + shape[1]] for j in range(0, len(out), shape[1])]

    return candidate(+1), candidate(-1)


if __name__ == "__main__":
    base = [[0.5, -0.2], [0.4, 0.1]]
    bank = [[[0.02, 0.03], [-0.01, 0.0]]]
    proposal = {"axis": 0, "share": 0.5}
    plus, minus = propose(base, bank, proposal, random.Random(7))
    print(json.dumps({"example": "synthetic 2x2 weight matrix", "parent": base,
                      "action": proposal, "plus": plus, "minus": minus}, indent=2))
