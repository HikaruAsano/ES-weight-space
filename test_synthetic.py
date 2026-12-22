import json
import math
import random
import unittest
from unittest.mock import Mock

import pilot
from pilot import BLOCKS, DIM, PAIRS, SIGMA, WIDTH
from synthetic import TASKS, Task, choose_axis, generation


class TaskTests(unittest.TestCase):
    def test_replay_focus_only(self):
        # Include the monitoring wrapper and every focus in an exact P0 replay.
        task, reference = Task("block", 4), pilot.make_task(4)
        rng, original = random.Random(1), random.Random(1)
        x = [0.0] * DIM
        for t in range(pilot.STEPS):
            focus = pilot.ACTIONS[t % len(pilot.ACTIONS)]["focus"]
            expected = pilot.generation(x, focus, original, reference, t)
            stats = {}
            actual = generation(x, focus, rng, task, t, stats=stats)
            self.assertEqual(actual, expected)
            self.assertEqual(stats["count"], PAIRS)
            x = actual[0]
            self.assertEqual(task(x), reference(x))
        self.assertEqual(rng.getstate(), original.getstate())

    def test_gradient_and_initial_value(self):
        x = [math.sin(j) for j in range(DIM)]
        for name in TASKS:
            task = Task(name, 9)
            self.assertAlmostEqual(task.clean_score([0.0] * DIM), 0)
            task.switch()
            gradient = task.gradient(x)
            for j in range(DIM):
                plus, minus = x.copy(), x.copy()
                plus[j] += 1e-4
                minus[j] -= 1e-4
                estimate = (task.clean_score(plus) - task.clean_score(minus)) / 2e-4
                self.assertAlmostEqual(gradient[j], estimate, places=8, msg=name)

    def test_structure(self):
        x = [0.0] * DIM
        base = Task("block", 7).gradient(x)
        rotated = Task("rotated", 7).gradient(x)
        self.assertNotEqual(base, rotated)
        self.assertAlmostEqual(math.hypot(*base), math.hypot(*rotated))
        self.assertEqual(set(map(abs, Task("isotropic", 7).gradient(x))), {2 / DIM})
        switch = Task("switching", 7)
        initial = switch.state()
        self.assertEqual(switch.gradient(x), base)
        switch.switch()
        changed = switch.gradient(x)
        self.assertEqual(sum(abs(v) > 0.05 and abs(w) > 0.05
                             for v, w in zip(base, changed)), 0)
        self.assertAlmostEqual(math.hypot(*base), math.hypot(*changed))
        switch.switch()
        self.assertEqual(switch.gradient(x), changed)
        switch.restore(initial)
        self.assertEqual(switch.gradient(x), base)

    def test_json_restart_preserves_switch_and_noise(self):
        x = [0.15] * DIM
        for name in TASKS:
            task = Task(name, 15)
            task.switch()
            first = task(x)  # leave a cached Gaussian draw in the noisy RNG
            state = json.loads(json.dumps(task.state()))
            replay = Task(name, 15)
            replay.restore(state)
            task.gradient(x)
            task.clean_score(x)
            self.assertEqual([task(x) for _ in range(5)], [replay(x) for _ in range(5)])
            if name == "noisy":
                self.assertNotEqual(first, task(x))
                self.assertEqual(task.clean_score(x), Task("block", 15)(x))
            with self.assertRaises(ValueError):
                Task(name, 14).restore(state)


class AxisTests(unittest.TestCase):
    def test_selection(self):
        rng = random.Random(6)
        a, b = [1.0] + [0.0] * (DIM - 1), [0.0] * (DIM - 1) + [1.0]
        c = [u + v for u, v in zip(a, b)]
        history = [(b, 100), (a, 5), (b, 1), (b, 2), (c, 4)]
        self.assertIsNone(choose_axis("last_delta", [], None, rng))
        self.assertEqual(choose_axis("best_delta", history, None, rng), a)
        self.assertEqual(choose_axis("last_delta", history, None, rng),
                         [v / math.sqrt(2) for v in c])
        self.assertEqual(choose_axis("block_delta", history, BLOCKS - 1, rng), b)
        self.assertIsNone(choose_axis("block_delta", history, 1, rng))
        self.assertIsNone(choose_axis("block_delta", history, None, rng))
        axis = choose_axis("random_axis", history, 0, rng)
        self.assertAlmostEqual(math.hypot(*axis), 1.0)
        self.assertFalse(any(axis[WIDTH:]))

    def test_exact_covariance_trace(self):
        # Realize identity second moments exactly with scaled coordinate basis draws.
        # One additional Gaussian supplies the rank-one component.
        batches = math.ceil((DIM + 1) / PAIRS)
        n = batches * PAIRS
        for focus in (None, 1):
            rng = Mock()
            axis_rng = Mock()
            draws = iter(math.sqrt(n) if i == j else 0.0
                         for i in range(n) for j in range(DIM))
            rng.gauss.side_effect = lambda mu, s: s * next(draws)
            axis_rng.gauss.side_effect = [math.sqrt(n) if i == DIM else 0.0 for i in range(n)]
            samples = []

            def score(y):
                samples.append(y)
                return 0.0

            for t in range(batches):
                generation([0.0] * DIM, focus, rng, score, t, axis=[1.0] * DIM,
                           share=0.5, axis_rng=axis_rng)
            scales = pilot.scales(focus)
            for j in range(DIM):
                # A flat direction keeps the variance of each coordinate unchanged.
                self.assertAlmostEqual(sum(y[j] ** 2 for y in samples[::2]) / (n * SIGMA**2),
                                       scales[j] ** 2)
            for j in range(0, DIM, WIDTH):
                expected = 0.5 * scales[j] ** 2 if focus in (None, j // WIDTH) else 0.0
                self.assertAlmostEqual(sum(y[j] * y[j + 1] for y in samples[::2])
                                       / (n * SIGMA**2), expected)

    def test_inverse_covariance_and_measurements(self):
        # On coordinates 0 and 1 the sum and difference are covariance eigenvectors.
        x = [0.0] * DIM
        samples = []

        def score(y):
            samples.append(y)
            return y[0] + 2 * y[1] - y[-1]

        for focus in (None, 0):
            samples.clear()
            stats = {}
            rng, baseline = random.Random(1), random.Random(1)
            next_x, sensitivity = generation(
                x, focus, rng, score, 0, axis=[1, 1] + [0] * (DIM - 2), share=0.25,
                axis_rng=random.Random(2), stats=stats)
            self.assertEqual(len(samples), 2 * PAIRS)
            self.assertAlmostEqual(math.hypot(*next_x), pilot.RATE)
            norms = [math.hypot(*y) for y in samples[::2]]
            self.assertEqual(stats["count"], PAIRS)
            self.assertAlmostEqual(stats["mean_norm"], sum(norms) / PAIRS)
            self.assertAlmostEqual(stats["rms_norm"], math.hypot(*norms) / math.sqrt(PAIRS))
            self.assertAlmostEqual(stats["max_norm"], max(norms))
            k = WIDTH if focus is not None else DIM
            s = pilot.scales(focus)
            corrected = []
            for plus, minus in zip(samples[::2], samples[1::2]):
                self.assertEqual(plus, [-y for y in minus])
                u = [v / SIGMA for v in plus]
                h = u[0] + 2 * u[1] - u[-1]
                principal = (u[0] + u[1]) / (0.75 + 0.25 * k)
                orthogonal = (u[0] - u[1]) / 0.75
                w = [(principal + orthogonal) / 2, (principal - orthogonal) / 2]
                w.extend(v / 0.75 for v in u[2:k])
                w.extend(u[k:])
                corrected.append([h * v / z**2 for v, z in zip(w, s)])
                original_u = [baseline.gauss(0, z) for z in s]
                self.assertEqual(plus[k:], [SIGMA * z for z in original_u[k:]])
            self.assertEqual(rng.getstate(), baseline.getstate())
            for b in range(BLOCKS):
                expected = sum(a[j] * z[j] for a in corrected for z in corrected if a is not z
                               for j in range(b * WIDTH, (b + 1) * WIDTH))
                self.assertAlmostEqual(sensitivity[b], expected / (PAIRS * (PAIRS - 1)))

    def test_bad_axes(self):
        rng = random.Random(0)
        for axis in (None, [1], [0] * DIM, [math.nan] * DIM, [1] + [0] * (DIM - 1)):
            with self.assertRaises(ValueError):
                generation([0.0] * DIM, 1, rng, sum, 0, axis=axis,
                           share=0.5, axis_rng=random.Random(1))


if __name__ == "__main__":
    unittest.main()
