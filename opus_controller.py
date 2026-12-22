"""One masked ES decision via the Claude Code CLI and a resumable decision log.

Run on the subscription holder's host. Only the observation and action JSON
need to travel between that host and a compute job. A directory is one budget.
"""

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path


MODELS = ("claude-opus-5-6", "claude-opus-5-5")
PROMPT = """You control the search distribution of an evolution strategy.
Reach target as early as possible within remaining_evaluations. Choose one
allowed_actions object for the next up to four generations. A null focus is
isotropic. An integer gives that zero-based block five times the variance of
other blocks at fixed total variance. Sensitivity estimates squared gradient
strength per block from a finite sample and may be negative. If provided,
axis indexes a previous update and share allocates variance along that axis.
Use only the supplied observations. Return just the chosen JSON object."""


class ControllerPaused(RuntimeError):
    """Stop the job without applying a substitute decision."""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(_json(record) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def _numeric(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError("expected a finite number")
    return x


def _action(a):
    if type(a) is not dict or set(a) not in ({"focus"}, {"focus", "axis", "share"}):
        raise ValueError("unknown action fields")
    focus = a["focus"]
    if focus is not None and (type(focus) is not int or focus not in range(6)):
        raise ValueError("invalid focus")
    if "axis" in a:
        axis, share = a["axis"], _numeric(a["share"])
        if not ((axis is None and share == 0) or
                (type(axis) is int and axis in range(4) and share in (.25, .5, .75))):
            raise ValueError("invalid axis or share")
    return a


def _mask(obs):
    """Allowlist inputs, including nested fields. Never forward a run record."""
    allowed = [_action(a) for a in obs["allowed_actions"]]
    if not any(a["focus"] is None and a.get("axis") is None for a in allowed):
        raise ValueError("missing isotropic fallback")
    out = {k: _numeric(obs[k]) for k in ("generation", "target", "remaining_evaluations")}
    out["allowed_actions"] = allowed
    out["history"] = []
    for row in obs["history"]:
        values = _action({k: row[k] for k in ("focus", "axis", "share") if k in row})
        values.update({k: _numeric(row[k]) for k in ("score", "gain")})
        if "sensitivity" in row:
            values["sensitivity"] = [_numeric(s) for s in row["sensitivity"]]
            if len(values["sensitivity"]) != 6:
                raise ValueError("expected one sensitivity per block")
        out["history"].append(values)
    if "error_counts" in obs:
        counts = obs["error_counts"]
        keys = ("invalid_format", "wrong_answer", "instruction_violation")
        out["error_counts"] = {k: counts[k] for k in keys if k in counts}
        if any(type(n) is not int or n < 0 for n in out["error_counts"].values()):
            raise ValueError("error counts must be nonnegative integers")
    return out


def _unique(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate JSON field")
    return obj


def _parse_action(result, allowed):
    try:
        action = _action(json.loads(result, object_pairs_hook=_unique))
        if action in allowed:
            return action, False
    except (ValueError, TypeError, RecursionError, OverflowError):
        pass
    uniform = next(a for a in allowed if a["focus"] is None and a.get("axis") is None)
    return uniform, True


def _environment():
    # Do not inherit API keys, provider selectors, hooks, prompt overrides or
    # project metadata. Use Claude Code's own stored login without reading it.
    keep = ("HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "HTTPS_PROXY",
            "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(CLAUDE_CODE_SAFE_MODE="1", CLAUDE_CODE_MAX_RETRIES="0",
               CLAUDE_CODE_DISABLE_FAST_MODE="1", CLAUDE_CODE_DISABLE_ATTACHMENTS="1",
               CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    return env


def _preflight(binary, options):
    try:
        version = subprocess.run([binary, "--version"], timeout=20, check=True, **options)
        match = re.match(r"(\d+)\.(\d+)\.(\d+)\b", version.stdout.strip())
        if not match or tuple(map(int, match.groups())) < (2, 1, 354):
            raise ControllerPaused("use an experiment CLI >= 2.1.354")
        auth = subprocess.run([binary, "auth", "status", "--json"], timeout=30, check=True,
                              **options)
        status = json.loads(auth.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ControllerPaused("Claude Code version or authentication check failed") from exc
    if not (isinstance(status, dict) and status.get("loggedIn") is True and
            status.get("authMethod") == "claude.ai" and status.get("apiProvider") == "firstParty"
            and status.get("subscriptionType") == "max" and status.get("apiKeySource") is None):
        raise ControllerPaused("expected a Claude Max subscription login without API credentials")
    return match.group()


def _interpret(proc, row):
    """Only an explicit quota rejection is eligible for a later resubmission."""
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        data = None
    if not isinstance(data, dict) or proc.returncode or data.get("is_error") is not False:
        # Only use explicit errors. A token count of 429 in an ambiguous or
        # partial response must never make a potentially completed call retryable.
        error = ""
        if isinstance(data, dict) and data.get("is_error") is True:
            error = str(data.get("result", "")) + " " + str(data.get("error", ""))
        elif data is None and proc.returncode and not proc.stdout.strip():
            error = proc.stderr
        if re.search(r"(?:http|error)[: ]+429\b|rate[_ -]limit|usage[_ -]limit|hit your .*limit",
                     error.lower()):
            row["status"] = "limited"
            raise ControllerPaused("Claude Code usage limit reached; resume after reset")
        raise ControllerPaused("indeterminate CLI failure; check the decision before resuming")
    usage = data.get("usage")
    models = data.get("modelUsage")
    if not isinstance(usage, dict) or not isinstance(models, dict):
        raise ControllerPaused("Claude Code did not report usage and actual model")
    row["usage"] = {k: n for k, n in usage.items() if k.endswith("_tokens") and type(n) is int}
    row["actual_model"] = next(iter(models)) if len(models) == 1 else None
    row["result"] = data.get("result")
    if row["actual_model"] not in (row["model"], row["model"] + "[1m]"):
        raise ControllerPaused("actual model changed or was ambiguous; keep runs separate")
    if data.get("stop_reason") == "refusal" or data.get("subtype") != "success":
        raise ControllerPaused("refusal or incomplete response")
    row["action"], row["invalid"] = _parse_action(
        row["result"], row["observation"]["allowed_actions"])
    row["status"] = "complete"


class OpusController:
    """Run serially, even across processes sharing a decision directory."""

    def __init__(self, directory, *, binary, model, credits_disabled=False, limit=108):
        if model not in MODELS or type(limit) is not int or limit <= 0:
            raise ValueError("expected a pinned Opus model ID and a positive decision limit")
        self.directory = Path(directory)
        self.model = model
        self.binary = os.fspath(binary)
        self.credits_disabled = credits_disabled
        self.limit = limit

    def summary(self):
        counts = Counter(complete=0, limited=0, paused=0, pending=0)
        models = Counter()
        invalid, elapsed, tokens = 0, 0.0, 0
        for path in self.directory.glob("*.json"):
            row = json.loads(path.read_text())
            counts[row["status"]] += 1
            if row.get("actual_model"):
                models[row["actual_model"]] += 1
            invalid += int(row.get("invalid", False))
            elapsed += row.get("elapsed_seconds", 0)
            tokens += sum(row.get("usage", {}).values())
        return {"counts": dict(counts), "models": dict(models), "invalid": invalid,
                "elapsed_seconds": elapsed, "tokens": tokens}

    def choose(self, decision_id, observation):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,200}", decision_id):
            raise ValueError("invalid decision ID")
        request = {"decision_id": decision_id, "model": self.model, "prompt": PROMPT,
                   "observation": _mask(observation)}
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.directory / (decision_id + ".json")
            if path.exists():
                previous = json.loads(path.read_text())
                if any(_json(previous[k]) != _json(v) for k, v in request.items()):
                    raise ControllerPaused("observation, prompt or model changed for this ID")
                if previous["status"] == "complete":
                    action, invalid = _parse_action(
                        previous["result"], request["observation"]["allowed_actions"])
                    if _json(action) != _json(previous["action"]) or invalid != previous["invalid"]:
                        raise ControllerPaused("cached decision failed validation")
                    return action
                if previous["status"] != "limited":
                    raise ControllerPaused("unconfirmed decision; refusing duplicate submission")
                request["elapsed_seconds"] = previous["elapsed_seconds"]
            elif len(list(self.directory.glob("*.json"))) >= self.limit:
                raise ControllerPaused("decision budget exhausted")
            if self.credits_disabled is not True:
                raise ControllerPaused("confirm usage credits are disabled before live calls")
            with tempfile.TemporaryDirectory() as cwd:
                options = dict(cwd=cwd, env=_environment(), text=True, capture_output=True)
                binary = shutil.which(self.binary)
                if not binary:
                    raise ControllerPaused("Claude Code executable unavailable")
                binary = os.path.abspath(binary)
                request["cli_version"] = _preflight(binary, options)
                self._submit(path, request, binary, options)
            return request["action"]

    def _submit(self, path, row, binary, options):
        cmd = [binary, "-p", "--model", self.model, "--effort", "medium",
               "--max-turns", "1", "--output-format", "json", "--no-session-persistence",
               "--safe-mode", "--no-chrome", "--disable-slash-commands", "--tools", "",
               "--strict-mcp-config", "--disallowedTools", "mcp__*",
               "--permission-mode", "dontAsk", "--system-prompt", PROMPT]
        row["status"] = "pending"
        _write(path, row)  # a crash beyond this point must not cause an implicit resend
        started = time.monotonic()
        row["status"] = "paused"
        try:
            proc = subprocess.run(cmd, input=_json(row["observation"]), timeout=180, **options)
            _interpret(proc, row)
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            raise ControllerPaused("Claude Code outcome unknown; refusing to retry") from exc
        finally:
            row["elapsed_seconds"] = row.get("elapsed_seconds", 0) + time.monotonic() - started
            _write(path, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True, help="dedicated decision journal")
    parser.add_argument("--decision-id", required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--action", type=Path, required=True)
    parser.add_argument("--binary", default="claude")
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--credits-disabled", action="store_true",
                        help="confirm Usage credits are off in the Claude account")
    parser.add_argument("--limit", type=int, default=108)
    args = parser.parse_args()
    try:
        if (args.action.resolve().parent == args.directory.resolve()
                or args.action.resolve() == args.observation.resolve()):
            parser.error("use a separate action path outside the journal")
        controller = OpusController(args.directory, binary=args.binary, model=args.model,
                                    credits_disabled=args.credits_disabled, limit=args.limit)
        action = controller.choose(args.decision_id, json.loads(args.observation.read_text()))
        _write(args.action, action)
        print(_json(controller.summary()))
    except ControllerPaused as exc:
        parser.exit(75, f"Paused: {exc}\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
