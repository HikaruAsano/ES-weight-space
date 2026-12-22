import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import qwen_es as q
from opus_controller import ControllerPaused


class FakeES:
    """No Torch or network. Distinguish candidate, restored center and held-out scoring."""
    metadata = {"sizes": [1] * 6}

    def __init__(self, fail=None):
        self.center = 0.25
        self.shift = 0.
        self.calls = 0
        self.fail = fail

    def evaluate(self, task, rows):
        self.calls += 1
        if self.calls == self.fail:
            raise RuntimeError("preemption")
        return {"score": self.center + self.shift if rows[0] == "train" else .9375,
                "error_counts": {"wrong_answer": 1},
                "input_tokens": 11, "generated_tokens": 7, "peak_gpu_bytes": 90,
                "generation_seconds": 0.5, "generation_cuda_seconds": .25}

    def candidate(self, step, focus, pair, sign):
        self.shift = sign * (.0625 if pair == 0 else 0.)
        return abs(self.shift)

    def restore(self):
        self.shift = 0.

    def estimate(self, step, focus, h):
        return list(range(6)), .125

    def update(self, step, focus, h, multiplier):
        self.center += multiplier


class QwenTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dest = Path(directory.name)
        self.data = {"train": ("gsm8k", ["train"]), "heldout": ("gsm8k", ["validation"]),
                     "retention": ("ifeval", ["retention"])}
        stdout = contextlib.redirect_stdout(io.StringIO())
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)

    def args(self, *other):
        return q.parse_args(["--smoke", "--output", str(self.dest), *other])

    def test_scoring(self):
        item = {"question": "A?", "answer": "working\n#### -1234"}
        self.assertIsNone(q.judge("gsm8k", item, "solution\n#### -1,234.0\n"))
        self.assertEqual(q.judge("gsm8k", item, "#### 1234"), "wrong_answer")
        for text in ("-1234", "#### -1234 0", "#### -12,34", "#### -1234/5", "#### NaN"):
            self.assertEqual(q.judge("gsm8k", item, text), "invalid_format")
        self.assertNotIn("-1234", q.prompt("gsm8k", item))

    def test_strict_checker(self):
        item = {"prompt": "test", "key": 5, "instruction_id_list": ["no_comma"],
                "kwargs": [{"missing": None}]}
        lib = Mock()
        lib.test_instruction_following_strict.return_value.follow_all_instructions = False
        pkg = SimpleNamespace(evaluation_lib=lib)
        with patch.dict(sys.modules, instruction_following_eval=pkg):
            self.assertEqual(q.judge("ifeval", item, "a,b"), "instruction_violation")
        lib.InputExample.assert_called_once_with(key=5, instruction_id_list=["no_comma"],
                                                 prompt="test", kwargs=[{}])
        lib.test_instruction_following_strict.assert_called_once_with(
            lib.InputExample.return_value, {"test": "a,b"})

    def test_greedy_generation_counts_only_answer_tokens(self):
        class Batch(dict):
            input_ids = SimpleNamespace(shape=(2, 3))
            attention_mask = Mock()

            def to(self, device):
                return self

        class Generated:
            def __getitem__(self, index):
                if index != (slice(None), slice(3, None)):
                    raise AssertionError("did not strip prompts")
                return SimpleNamespace(tolist=lambda: [[10, 1, 0], [11, 12, 2]])

        engine = q.ModelES.__new__(q.ModelES)
        engine.args = self.args("--device", "cpu")
        engine.cuda = False
        engine.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        engine.tok = Mock(pad_token_id=0)
        engine.tok.return_value = Batch()
        Batch.attention_mask.sum.return_value.item.return_value = 5
        engine.tok.decode.side_effect = ["#### 1", "#### 4"]
        engine.model = Mock()
        engine.model.generate.return_value = Generated()
        engine.model.generation_config.eos_token_id = [1, 2]
        items = [{"question": "A?", "answer": "#### 1"}, {"question": "B?", "answer": "#### 3"}]
        result = engine.evaluate("gsm8k", items)
        self.assertFalse(engine.model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(result["score"], .5)
        self.assertEqual(result["error_counts"], {"wrong_answer": 1})
        self.assertEqual(result["generated_tokens"], 5)
        self.assertEqual(result["input_tokens"], 5)

    def test_disjoint_local_data(self):
        def write(path, questions):
            path.write_text("".join(json.dumps({"question": q, "answer": "#### 1"}) + "\n"
                                    for q in questions))
        train, held = self.dest / "train.jsonl", self.dest / "heldout.jsonl"
        args = self.args("--train-file", str(train), "--heldout-file", str(held))
        write(train, ["a", "b", " c "])
        write(held, ["c", "d"])
        data = q.prepare_data(args)
        self.assertEqual({r["question"] for r in data["train"][1]}, {"a", "b"})
        args.seed += 1
        self.assertEqual(q.prepare_data(args)["heldout"], data["heldout"])
        write(train, ["a", "c"])
        with self.assertRaises(ValueError):
            q.prepare_data(args)

    def test_groups_trace_and_seeds(self):
        for i in range(6):
            kind = "self_attn" if i % 2 == 0 else "mlp"
            self.assertEqual(q.block_id(f"model.layers.{i // 2}.{kind}.proj.weight", 3), i)
        self.assertIsNone(q.block_id("model.layers.2.mlp.up_proj.bias", 3))
        self.assertIsNone(q.block_id("lm_head.weight", 3))
        sizes = [3, 8, 3, 8, 2, 6]
        for b in range(6):
            s = q.scales(sizes, b)
            self.assertAlmostEqual(sum(n * v**2 for n, v in zip(sizes, s)), sum(sizes))
            self.assertAlmostEqual(s[b]**2 / min(s)**2, 5)
        self.assertNotEqual(q.noise_seed(1, 2, 3, "a"), q.noise_seed(1, 2, 4, "a"))
        self.assertEqual(q.coefficients([.5, .25, 1, 1], .125), [1, 0])

    def test_observation_modes(self):
        row = dict(focus=None, score=.25, gain=.25, sensitivity=list(range(6)),
                   error_counts={"wrong_answer": 1}, h=[3, 4], text="private")
        for mode in q.OBSERVATIONS:
            args = self.args("--controller", "offline", "--observation", mode, "--steps", "6")
            obs = q.observe(args, [row])
            observed = obs["history"][0]
            self.assertNotIn("private", json.dumps(obs))
            self.assertNotIn("h", observed)
            self.assertEqual(obs["remaining_evaluations"], 25)
            self.assertEqual("error_counts" in obs, mode == "errors")
            self.assertEqual("sensitivity" in observed, mode != "score_only")
            if mode == "shuffled":
                self.assertNotEqual(observed["sensitivity"], row["sensitivity"])
                self.assertEqual(sorted(observed["sensitivity"]), row["sensitivity"])
                self.assertEqual(q.observe(args, [row, row])["history"][0], observed)

    def test_pause_resume_and_cost(self):
        args = self.args("--steps", "6", "--controller", "offline", "--target", ".5")
        previous = FakeES()
        for step, choice in ((1, 4), (5, 0)):
            with self.assertRaises(ControllerPaused):
                q.experiment(args, self.data, previous)
            path, = (self.dest / "requests").glob(f"*-g{step:03}.json")
            self.assertEqual(q.read_json(path)["generation"], step)
            self.assertNotIn("0.9375", path.read_text())
            response = self.dest / "responses" / path.name
            args.resume = True
            q.write_json(response, {"focus": True})
            with self.assertRaises(ValueError):
                q.experiment(args, self.data, FakeES())
            q.write_json(response, {"focus": choice})
            previous = FakeES()
        result = q.experiment(args, self.data, previous)
        state = q.read_json(self.dest / "checkpoint.json")
        self.assertEqual([r["focus"] for r in state["history"]], [None, 4, 4, 4, 4, 0])
        self.assertEqual(result["cost"]["evaluations"], 35)
        self.assertEqual(result["metrics"]["training_evaluations"], 31)
        self.assertEqual(result["metrics"]["independent_evaluations"], 4)
        self.assertEqual(result["metrics"]["capped_evaluations"], 11)
        self.assertEqual(result["metrics"]["tie_fraction"], .5)
        self.assertEqual(result["metrics"]["retention"]["delta"], 0.)
        self.assertEqual(result["metrics"]["final_score"], 1.)
        self.assertEqual(result["metrics"]["generation_tokens_per_second"], 14)
        self.assertEqual(result["cost"]["input_tokens"], 35 * 11)
        self.assertEqual(previous.calls, 7)
        self.assertEqual(q.experiment(args, self.data, FakeES(fail=1)), result)
        args.seed += 1
        with self.assertRaisesRegex(ValueError, "configuration"):
            q.experiment(args, self.data, FakeES())

    def test_preemption_during_negative_score(self):
        args = self.args()
        crashed = FakeES(fail=5)
        with self.assertRaisesRegex(RuntimeError, "preemption"):
            q.experiment(args, self.data, crashed)
        self.assertEqual(crashed.shift, 0.)
        args.resume = True
        engine = FakeES()
        result = q.experiment(args, self.data, engine)
        self.assertEqual(engine.calls, 6)
        self.assertFalse(result["metrics"]["reached"])
        self.assertEqual(result["metrics"]["capped_evaluations"], 6)
        self.assertEqual(result["cost"]["evaluations"], 10)

    def test_direct_controller_cadence(self):
        args = self.args("--steps", "24", "--controller", "opus", "--credits-disabled")
        state = {"config": {}, "history": [], "decision_ids": []}
        with patch("opus_controller.OpusController") as cls:
            cls.return_value.choose.return_value = {"focus": 3}
            for step in range(24):
                action = q.decision(args, state)
                self.assertEqual(action, {"focus": 3 if step else None})
                state["history"].append(dict(action, gain=0., score=0., sensitivity=[0.] * 6))
            calls = cls.return_value.choose.call_args_list
            self.assertEqual([c.args[1]["generation"] for c in calls], [1, 5, 9, 13, 17, 21])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU Torch test")
    def test_mirrored_streaming_update_and_replay(self):
        import torch

        engine = q.ModelES.__new__(q.ModelES)
        engine.torch = torch
        engine.args = self.args("--device", "cpu", "--sigma", ".5", "--update-rms", ".125")
        engine.parts = [(str(b), torch.ones(5), b, torch.ones(5)) for b in range(6)]
        engine.sizes = [5] * 6
        engine.dim = 30

        def weights():
            return torch.stack([p for _, p, _, _ in engine.parts])

        def direction(pair):
            engine.candidate(0, 1, pair, 1)
            plus = weights()
            engine.candidate(0, 1, pair, -1)
            minus = weights()
            torch.testing.assert_close(plus + minus, torch.full_like(plus, 2.))
            engine.restore()
            self.assertTrue(torch.equal(weights(), torch.ones_like(plus)))
            return plus - minus

        v, w = direction(0), direction(1)
        s = torch.tensor(q.scales(engine.sizes, 1))
        h = [1., -2.]
        sens, multiplier = engine.estimate(0, 1, h)
        torch.testing.assert_close(torch.tensor(sens), (-2 * v * w).sum(dim=1) / s**4)
        total = v - 2 * w
        engine.update(0, 1, h, multiplier)
        torch.testing.assert_close(weights(), 1 + total * .125 / math.sqrt(total.square().mean()))
        original = weights()
        for _, p, _, center in engine.parts:
            center.fill_(1)
            p.fill_(1)
        engine.update(0, 1, h, multiplier)
        self.assertTrue(torch.equal(weights(), original))
        self.assertEqual(engine.estimate(1, 3, [0., 0.]), ([0.] * 6, 0.))


if __name__ == "__main__":
    unittest.main()
