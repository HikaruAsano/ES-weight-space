"""Offline CLI boundary tests. No Claude installation, login or network needed."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import opus_controller as opus


class TestOpus(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.log = self.root / "journal"
        self.controller = opus.OpusController(self.log, binary=sys.executable,
                                              model=opus.MODELS[0], credits_disabled=True)
        self.obs = {"generation": 1, "target": .8, "remaining_evaluations": 759,
                    "history": [{"focus": None, "score": .2, "gain": .2, "sensitivity": [0.] * 6}],
                    "allowed_actions": [{"focus": None}, {"focus": 1}]}
        self.auth = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
                     "subscriptionType": "max"}
        self.version = "2.1.354 (Claude Code)"
        self.response = {"result": '{"focus":1}', "is_error": False, "subtype": "success",
                         "usage": {"input_tokens": 67, "output_tokens": 4},
                         "modelUsage": {opus.MODELS[0]: {}}}
        self.calls = []
        run = patch.object(opus.subprocess, "run", side_effect=self.fake_cli)
        self.run = run.start()
        self.addCleanup(run.stop)

    def fake_cli(self, cmd, **kwargs):
        if cmd[1:] == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, self.version)
        if cmd[1:] == ["auth", "status", "--json"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.auth))
        self.assertIn("-p", cmd)
        self.assertEqual(list(Path(kwargs["cwd"]).iterdir()), [])
        self.calls.append((cmd, kwargs))
        if isinstance(self.response, Exception):
            raise self.response
        status = int(self.response.get("is_error", False))
        return subprocess.CompletedProcess(cmd, status, json.dumps(self.response), "")

    def test_masked_session_and_replay(self):
        self.obs["seed"] = 147
        self.obs["history"][0]["target_vector"] = [1] * 36
        self.obs["error_counts"] = {"wrong_answer": 8, "raw_text": "private"}
        with patch.dict(os.environ, ANTHROPIC_API_KEY="private", ANTHROPIC_AUTH_TOKEN="other",
                        CLAUDE_CODE_USE_BEDROCK="1", CLAUDE_CODE_RETRY_WATCHDOG="1"):
            self.assertEqual(self.controller.choose("smoke", self.obs), {"focus": 1})
        cmd, kwargs = self.calls[0]
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        for flag in ("--safe-mode", "--no-session-persistence", "--strict-mcp-config"):
            self.assertIn(flag, cmd)
        self.assertNotIn("smoke", str(cmd))
        self.assertNotIn("private", str(kwargs))
        self.assertEqual(kwargs["env"]["CLAUDE_CODE_MAX_RETRIES"], "0")
        self.assertNotIn("CLAUDE_CODE_USE_BEDROCK", kwargs["env"])
        self.assertNotIn("CLAUDE_CODE_RETRY_WATCHDOG", kwargs["env"])
        masked = json.loads(kwargs["input"])
        self.assertEqual(masked["error_counts"], {"wrong_answer": 8})
        self.assertNotIn("seed", masked)
        self.assertNotIn("target_vector", masked["history"][0])
        self.assertNotIn("private", (self.log / "smoke.json").read_text())
        replay = opus.OpusController(self.log, binary="missing", model=opus.MODELS[0], limit=1)
        self.assertEqual(replay.choose("smoke", self.obs), {"focus": 1})
        self.assertEqual(replay.summary()["tokens"], 71)
        self.assertEqual(replay.summary()["models"], {opus.MODELS[0]: 1})
        with self.assertRaisesRegex(opus.ControllerPaused, "budget"):
            replay.choose("second", self.obs)
        with self.assertRaisesRegex(opus.ControllerPaused, "changed"):
            replay.choose("smoke", dict(self.obs, target=.9))
        self.assertEqual(len(self.calls), 1)

    def test_missing_confirmation_old_version_and_wrong_login(self):
        self.controller.credits_disabled = False
        with self.assertRaisesRegex(opus.ControllerPaused, "credits"):
            self.controller.choose("a", self.obs)
        self.run.assert_not_called()
        self.controller.credits_disabled = True
        self.version = "2.1.131 (Claude Code)"
        with self.assertRaisesRegex(opus.ControllerPaused, "2.1.354"):
            self.controller.choose("a", self.obs)
        self.version = "2.1.355"
        for auth in ({"subscriptionType": "free"}, {"loggedIn": False},
                     {"apiProvider": "bedrock"}, {"apiKeySource": "ANTHROPIC_API_KEY"}):
            with patch.dict(self.auth, auth), self.assertRaises(opus.ControllerPaused):
                self.controller.choose("a", self.obs)
        self.assertFalse(self.calls)
        self.assertFalse((self.log / "a.json").exists())

    def test_invalid_actions_use_uniform_once(self):
        answers = ['{"focus":true}', '{"focus":1,"extra":1}', '{"focus":2}', 'non JSON',
                   '{"focus":0,"focus":1}', '{"focus":1.0}']
        for i, answer in enumerate(answers):
            self.response["result"] = answer
            for _ in range(2):
                self.assertEqual(self.controller.choose(str(i), self.obs), {"focus": None})
        self.assertEqual(self.controller.summary()["invalid"], len(answers))
        self.assertEqual(len(self.calls), len(answers))

    def test_quota_pause_and_explicit_resume(self):
        valid = self.response
        self.response = {"is_error": True, "result": "You've hit your weekly limit"}
        with self.assertRaisesRegex(opus.ControllerPaused, "after reset"):
            self.controller.choose("id", self.obs)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.controller.summary()["counts"]["limited"], 1)
        self.response = valid
        self.assertEqual(self.controller.choose("id", self.obs), {"focus": 1})
        self.assertEqual(self.controller.summary()["counts"]["complete"], 1)
        self.assertEqual(len(self.calls), 2)

    def test_uncertain_or_wrong_model_never_resent(self):
        for i, response in enumerate([dict(self.response, modelUsage={opus.MODELS[1]: {}}),
                                     dict(self.response, stop_reason="refusal"),
                                     subprocess.TimeoutExpired("cli", 180),
                                     {"is_error": True, "result": "service error",
                                      "usage": {"input_tokens": 429}}]):
            self.response = response
            for _ in range(2):
                with self.assertRaises(opus.ControllerPaused):
                    self.controller.choose(str(i), self.obs)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(self.controller.summary()["counts"]["paused"], 4)

    def test_cached_result_must_agree_with_the_log(self):
        self.controller.choose("verified", self.obs)
        path = self.log / "verified.json"
        record = json.loads(path.read_text())
        record["action"] = {"focus": True}
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(opus.ControllerPaused, "validation"):
            self.controller.choose("verified", self.obs)
        self.assertEqual(len(self.calls), 1)

    def test_axis_must_be_allowed(self):
        uniform = {"focus": None, "axis": None, "share": 0}
        action = {"focus": 1, "axis": 2, "share": .25}
        self.obs["allowed_actions"] = [uniform, action]
        self.response["result"] = json.dumps(action)
        self.assertEqual(self.controller.choose("axis", self.obs), action)
        self.response["result"] = json.dumps(dict(action, axis=1))
        self.assertEqual(self.controller.choose("wrong_axis", self.obs), uniform)

    def test_no_invalid_input_reaches_cli(self):
        with self.assertRaises(ValueError):
            self.controller.choose("../escape", self.obs)
        for extra in ({"target": float("nan")}, {"error_counts": {"wrong_answer": "text"}},
                      {"allowed_actions": [{"focus": None, "seed": 0}]}):
            with self.assertRaises(ValueError):
                self.controller.choose("id", dict(self.obs, **extra))
        self.run.assert_not_called()

    def test_action_exchange_cli(self):
        import qwen_es

        qwen_args = qwen_es.parse_args(["--controller", "offline", "--output", str(self.root),
                                        "--observation", "errors"])
        errors = {"invalid_format": 1, "wrong_answer": 4, "instruction_violation": 0}
        row = dict(self.obs["history"][0], error_counts=errors, candidate_scores=[.1, .2])
        state = {"config": {"seed": 2}, "history": [row], "decision_ids": []}
        with self.assertRaises(opus.ControllerPaused):
            qwen_es.decision(qwen_args, state)
        obs, = (self.root / "requests").glob("*.json")
        action = self.root / "responses" / obs.name
        args = ["opus_controller.py", "--directory", str(self.log), "--decision-id", obs.stem,
                "--observation", str(obs), "--action", str(action), "--binary", sys.executable]
        with patch.object(sys, "argv", args), patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as stop:
                opus.main()
            self.assertEqual(stop.exception.code, 75)
            self.assertFalse(action.exists())
        with patch.object(sys, "argv", args + ["--credits-disabled"]), patch.object(sys, "stdout", io.StringIO()):
            opus.main()
            self.assertEqual(json.loads(action.read_text()), {"focus": 1})
            self.assertEqual(json.loads(sys.stdout.getvalue())["tokens"], 71)
        masked = json.loads(self.calls[0][1]["input"])
        self.assertEqual(masked["error_counts"], errors)
        self.assertNotIn("candidate_scores", masked["history"][0])
        self.assertEqual(qwen_es.decision(qwen_args, state), {"focus": 1})
        self.assertEqual(state["decision_ids"], [obs.stem])


if __name__ == "__main__":
    unittest.main()
