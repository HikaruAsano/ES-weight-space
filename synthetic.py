"""P1 synthetic objectives and direction-aware ES, using the P0 evaluation budget."""

import math
import operator
import random

import pilot
from pilot import BLOCKS, DIM, PAIRS, RATE, SIGMA, STEPS, WIDTH
from weight_operator import SHARES

TASKS = ("block", "isotropic", "switching", "rotated", "noisy")
NOISE_SD = 0.01


def _dot(x, y):
    return sum(map(operator.mul, x, y))


def _rotation(seed):
    """Orthonormalize Gaussian rows once per task, independently of the ES draws."""
    rng = random.Random(f"rotation:{seed}")
    rows = []
    for _ in range(DIM):
        row = [rng.gauss(0, 1) for _ in range(DIM)]
        for basis in rows:
            projection = _dot(row, basis)
            row = [v - projection * b for v, b in zip(row, basis)]
        length = math.hypot(*row)
        rows.append([v / length for v in row])
    return rows


class Task:
    """Seeded quadratic. The caller switches the objective after generation 12."""

    def __init__(self, name, seed):
        if name not in TASKS:
            raise ValueError("unknown synthetic task")
        self.name, self.seed = name, seed
        # Keep the target, weight permutation and arithmetic identical to pilot.make_task.
        rng = random.Random(f"task:{seed}")
        self._target = [rng.choice((-1, 1)) for _ in range(DIM)]
        weights = [1.0, 0.45] + [0.025] * (BLOCKS - 2)
        rng.shuffle(weights)
        self._initial = [1.0] * BLOCKS if name == "isotropic" else weights
        self._weights = self._initial
        self._rotation = _rotation(seed) if name == "rotated" else None
        self._noise = random.Random(f"observation:{seed}") if name == "noisy" else None
        self._switched = False

    def switch(self):
        """Move both high weights to distinct low-weight blocks without moving the target."""
        if self.name != "switching" or self._switched:
            return
        weights = self._initial.copy()
        rng = random.Random(f"switch:{self.seed}")
        low = rng.sample([i for i, w in enumerate(weights) if w == 0.025], 2)
        for weight, dest in zip((1.0, 0.45), low):
            source = weights.index(weight)
            weights[source], weights[dest] = weights[dest], weights[source]
        self._weights = weights
        self._switched = True

    def _coordinates(self, x):
        if len(x) != DIM:
            raise ValueError(f"expected {DIM} coordinates")
        return x if self._rotation is None else [_dot(row, x) for row in self._rotation]

    def clean_score(self, x):
        """Expected score, independent of the observation RNG."""
        y = self._coordinates(x)
        weights = self._weights
        return 1 - sum(weights[j // WIDTH] * (v - self._target[j]) ** 2
                       for j, v in enumerate(y)) / (sum(weights) * WIDTH)

    def __call__(self, x):
        score = self.clean_score(x)
        return score if self._noise is None else score + self._noise.gauss(0, NOISE_SD)

    def gradient(self, x):
        """Exact gradient of the expected score for analysis only."""
        y = self._coordinates(x)
        norm = sum(self._weights) * WIDTH
        g = [2 * self._weights[j // WIDTH] * (self._target[j] - v) / norm
             for j, v in enumerate(y)]
        if self._rotation is None:
            return g
        return [_dot(column, g) for column in zip(*self._rotation)]

    def state(self):
        """JSON-safe dynamic state. The seed regenerates all fixed task parameters."""
        state = {"name": self.name, "seed": self.seed, "switched": self._switched}
        if self._noise is not None:
            version, internal, cached = self._noise.getstate()
            state["noise"] = [version, list(internal), cached]
        return state

    def restore(self, state):
        if state["name"] != self.name or state["seed"] != self.seed:
            raise ValueError("task or seed mismatch")
        self._weights, self._switched = self._initial, False
        if state["switched"]:
            self.switch()
        if self._noise is not None:
            version, internal, cached = state["noise"]
            self._noise.setstate((version, tuple(internal), cached))


def _unit(vector, focus):
    if len(vector) != DIM or not all(map(math.isfinite, vector)):
        raise ValueError(f"expected a finite axis of dimension {DIM}")
    if focus is not None:
        vector = [v if j // WIDTH == focus else 0.0 for j, v in enumerate(vector)]
    length = math.hypot(*vector)
    if not math.isfinite(length):
        raise ValueError("non-finite axis length")
    return [v / length for v in vector] if length else None


def choose_axis(mode, history_deltas, focus, rng):
    """Choose from at most four past center updates, without additional scores."""
    pilot.validate({"focus": focus})
    if mode == "random_axis":
        return _unit([rng.gauss(0, 1) for _ in range(DIM)], focus)
    if mode not in ("last_delta", "best_delta", "block_delta"):
        raise ValueError("unknown direction policy")
    if not history_deltas or (mode == "block_delta" and focus is None):
        return None
    recent = history_deltas[-4:]
    delta, _ = max(recent, key=operator.itemgetter(1)) if mode == "best_delta" else recent[-1]
    return _unit(delta, focus)


def _directed_generation(x, focus, rng, score, t, axis, share, axis_rng):
    """Use a rank-one component globally or within just the focused block."""
    v = _unit(axis, focus)
    if v is None:
        raise ValueError("axis must have positive norm in the selected coordinates")
    if axis_rng is None or axis_rng is rng:
        raise ValueError("direction sampling requires a separate axis_rng")
    s = pilot.scales(focus)
    active = range(DIM) if focus is None else range(focus * WIDTH, (focus + 1) * WIDTH)
    # Inside this subspace, C = s² [(1-rho) I + rho k vv^T], so tr(C) = s² k.
    residual = 1.0 - share
    rank = share * len(active)
    amplitude = s[active.start] * math.sqrt(rank)
    inverse_factor = rank / (residual + rank)
    update, sums, squares = [0.0] * DIM, [0.0] * DIM, [0.0] * DIM
    for _ in range(PAIRS):
        u = [rng.gauss(0, scale) for scale in s]
        z = amplitude * axis_rng.gauss(0, 1)
        for j in active:
            u[j] = math.sqrt(residual) * u[j] + z * v[j]
        plus = score([a + SIGMA * b for a, b in zip(x, u)])
        minus = score([a - SIGMA * b for a, b in zip(x, u)])
        h = (plus - minus) / (2 * SIGMA)
        # Only the sensitivity estimator uses C^{-1}. Keep the ES update as h*u.
        projection = inverse_factor * _dot(u, v)
        for j, value in enumerate(u):
            update[j] += h * value
            if j in active:
                value = (value - projection * v[j]) / residual
            corrected = h * value / s[j] ** 2
            sums[j] += corrected
            squares[j] += corrected * corrected
    sensitivity = [sum(sums[j] ** 2 - squares[j]
                       for j in range(b * WIDTH, (b + 1) * WIDTH))
                   / (PAIRS * (PAIRS - 1)) for b in range(BLOCKS)]
    length = math.hypot(*update)
    if length:
        rate = RATE * (1.0 - 0.85 * t / (STEPS - 1))
        x = [a + rate * b / length for a, b in zip(x, update)]
    return x, sensitivity


def generation(x, focus, rng, score, t, *, axis=None, share=0.0, axis_rng=None, stats=None):
    """Run one generation. Optional stats describe actual ||sigma*u|| over its pairs."""
    pilot.validate({"focus": focus})
    if type(share) not in (int, float) or share not in SHARES:
        raise ValueError("unsupported share")
    if share and axis is None:
        raise ValueError("a positive share requires an axis")
    norms = []
    if stats is not None:
        evaluate = score
        calls = 0

        def score(candidate):
            nonlocal calls
            if calls % 2 == 0:
                norms.append(math.dist(x, candidate))
            calls += 1
            return evaluate(candidate)

    if share:
        result = _directed_generation(x, focus, rng, score, t, axis, share, axis_rng)
    else:
        result = pilot.generation(x, focus, rng, score, t)
    if stats is not None:
        stats.update(count=len(norms), mean_norm=sum(norms) / len(norms),
                     rms_norm=math.sqrt(_dot(norms, norms) / len(norms)), max_norm=max(norms))
    return result
