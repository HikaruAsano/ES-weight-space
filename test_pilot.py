import math
import unittest
from unittest.mock import patch

import pilot as p


class TestPilot(unittest.TestCase):
    def test_covariance_trace_and_focus(self):
        for action in p.ACTIONS:
            focus = p.validate(action)
            scales = p.scales(focus)
            self.assertAlmostEqual(sum(v * v for v in scales), p.DIM)
            if focus is not None:
                self.assertAlmostEqual((scales[focus * p.WIDTH] / min(scales))**2,
                                       p.FOCUS_RATIO)

    def test_invalid_actions(self):
        for item in [None, {}, {"focus": True}, {"focus": -1}, {"focus": p.BLOCKS},
                     {"focus": 1.5}, {"focus": 0, "sigma": 100}]:
            with self.assertRaises(ValueError):
                p.validate(item)
        for actions in [{}, [{"focus": 2}], [{"focus": None}] * (p.STEPS + 1)]:
            with self.assertRaises(ValueError):
                p.run(1, "external", actions)

    def test_equal_actual_calls_and_observations(self):
        initial = []
        for mode in p.MODES:
            task = p.make_task(22)
            with patch.object(p, "make_task", return_value=unittest.mock.Mock(wraps=task)) as f:
                out = p.run(22, mode)
                self.assertEqual(f.return_value.call_count, out["evaluations"])
            self.assertEqual(out["evaluations"], 793)
            self.assertEqual(out["allowed_actions"], [])
            for row in out["history"]:
                self.assertEqual("sensitivity" in row, mode in ("weight_stats", "shuffled"))
                self.assertTrue(math.isfinite(row["score"]))
            initial.append(out["history"][0]["score"])
        self.assertEqual(len(set(initial)), 1)

    def test_replay_and_blinding(self):
        ref = p.run(5, "weight_stats")
        actions = [{"focus": row["focus"]} for row in ref["history"]]
        self.assertEqual(ref, p.run(5, "external", actions))
        obs = p.run(5, "external", actions[:2])
        self.assertEqual(obs["history"], ref["history"][:2])
        self.assertEqual(obs["remaining_steps"], p.STEPS - 2)
        self.assertEqual(set(obs), {"history", "score", "evaluations", "remaining_steps",
                                    "allowed_actions"})
        self.assertEqual(set(obs["history"][0]), {"focus", "gain", "score", "sensitivity"})

    def test_shuffled_values_are_a_permutation(self):
        true = p.run(7, "weight_stats")["history"][0]["sensitivity"]
        fake = p.run(7, "shuffled")["history"][0]["sensitivity"]
        self.assertEqual(sorted(true), sorted(fake))
        self.assertNotEqual(true, fake)

    def test_paired_report(self):
        with self.assertRaises(ValueError):
            p.compare(3, 1)
        summary = p.compare(0, 3)["results"]
        self.assertEqual(summary["uniform"]["delta_vs_uniform"], 0)
        for mode in p.MODES:
            self.assertAlmostEqual(summary[mode]["mean_final"] - summary["uniform"]["mean_final"],
                                   summary[mode]["delta_vs_uniform"])
            self.assertAlmostEqual(summary[mode]["restricted_mean_evaluations"]
                                   - summary["uniform"]["restricted_mean_evaluations"],
                                   summary[mode]["evaluations_delta_vs_uniform"])

    def test_initial_and_first_update_hits(self):
        result = p.run(7, "uniform")
        self.assertEqual(p.first_hit(result, 0), (True, 1))
        self.assertEqual(p.first_hit(result, result["history"][0]["score"]), (True, 34))
        with self.assertRaises(ValueError):
            p.compare(1, 2, math.nan)

    def test_impossible_target_and_last_update(self):
        report = p.compare(0, 2, 1.1)
        for row in report["results"].values():
            self.assertEqual(row["reached_fraction"], 0)
            self.assertEqual(row["restricted_mean_evaluations"], 793)
            self.assertEqual(row["evaluations_delta_vs_uniform"], 0)
        result = {"history": [{"score": 0.1}] * (p.STEPS - 1) + [{"score": 0.8}],
                  "evaluations": 793}
        self.assertEqual(p.first_hit(result, 0.8), (True, 793))


if __name__ == "__main__":
    unittest.main()
