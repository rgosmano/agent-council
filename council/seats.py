"""Council seats: a persona plus a model backend (Claude API, Codex CLI, or a stub)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

from .prompts import PERSONAS, SINGLE_AGENT_BASELINE, Persona


class SeatOutput(BaseModel):
    fair_prob: float
    confidence: float
    horizon: str
    key_evidence: list[str]
    what_would_change_my_mind: str
    action: Literal["buy_yes", "buy_no", "no_trade"]


def validate_output(out: SeatOutput) -> SeatOutput:
    if not (0.0 <= out.fair_prob <= 1.0) or not (0.0 <= out.confidence <= 1.0):
        raise ValueError(f"out of range: fair_prob={out.fair_prob} confidence={out.confidence}")
    if not out.what_would_change_my_mind.strip():
        raise ValueError("missing what_would_change_my_mind")
    return out.model_copy(
        update={"fair_prob": min(0.99, max(0.01, out.fair_prob)), "key_evidence": out.key_evidence[:5]}
    )


@dataclass
class SeatResult:
    seat: str
    model: str
    output: SeatOutput | None
    raw: str
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0


class Backend(Protocol):
    model: str

    def call(self, system: str, user: str, seed_key: str) -> SeatResult: ...


# $ per 1M tokens (input, output), Claude API first-party rates.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


class ClaudeBackend:
    def __init__(self, model: str, effort: str = "medium"):
        import anthropic  # imported lazily so stub runs need no credentials

        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=4)
        self.model = model
        self.effort = effort

    def call(self, system: str, user: str, seed_key: str) -> SeatResult:
        t0 = time.monotonic()
        # No server-side refusal fallback on purpose: a fallback would swap the model
        # silently and corrupt per-seat scoring. Refusals are logged as abstentions.
        resp = self.client.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=SeatOutput,
            output_config={"effort": self.effort},
        )
        pin, pout = PRICES.get(self.model, (0.0, 0.0))
        usage = resp.usage
        res = SeatResult(
            seat="",
            model=resp.model,
            output=None,
            raw="".join(b.text for b in resp.content if b.type == "text"),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=(usage.input_tokens * pin + usage.output_tokens * pout) / 1e6,
            latency_s=time.monotonic() - t0,
        )
        if resp.stop_reason == "refusal":
            cat = resp.stop_details.category if resp.stop_details else None
            res.error = f"refusal ({cat})"
        elif resp.stop_reason == "max_tokens":
            res.error = "max_tokens"
        else:
            res.output = resp.parsed_output
        return res


def _codex_schema() -> dict:
    schema = SeatOutput.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = list(schema["properties"].keys())
    return schema


class CodexBackend:
    """GPT seat through the local Codex CLI, sandboxed read-only in an empty folder.

    The empty working folder matters: Codex is an agent, and it must not be able to
    read the ledger or universe files, which contain outcomes.
    """

    def __init__(self, model: str | None = None, timeout_s: int = 300):
        exe = shutil.which("codex")
        if not exe:
            raise RuntimeError("codex CLI not found on PATH")
        self.exe = exe
        self.requested_model = model
        self.model = model or "codex-default"
        self.timeout_s = timeout_s

    def call(self, system: str, user: str, seed_key: str) -> SeatResult:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="council-codex-") as tmp:
            work = Path(tmp) / "empty"
            work.mkdir()
            schema = Path(tmp) / "schema.json"
            out = Path(tmp) / "out.json"
            schema.write_text(json.dumps(_codex_schema()), encoding="utf-8")
            cmd = [
                self.exe, "exec", "--ephemeral", "--skip-git-repo-check",
                "-s", "read-only", "-C", str(work),
                "-c", "web_search=disabled",
                "--output-schema", str(schema), "-o", str(out),
            ]
            if self.requested_model:
                cmd += ["-m", self.requested_model]
            cmd.append("-")
            prompt = f"{system}\n\nDo not run any shell commands. Answer from the brief only.\n\n{user}"
            proc = subprocess.run(
                cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=self.timeout_s,
            )
            log = proc.stdout + proc.stderr
            found = re.search(r"^model:\s*(\S+)", log, re.M)
            model = f"codex:{found.group(1)}" if found else self.model
            raw = out.read_text(encoding="utf-8") if out.exists() else ""
        res = SeatResult(seat="", model=model, output=None, raw=raw, latency_s=time.monotonic() - t0)
        if proc.returncode != 0 or not raw:
            res.error = f"codex exit {proc.returncode}: {log[-300:]}"
            return res
        res.output = SeatOutput.model_validate_json(raw)
        return res


class StubBackend:
    """Deterministic fake forecaster for pipeline tests. Costs nothing, knows nothing."""

    def __init__(self, name: str, bias: float = 0.0, noise: float = 0.08):
        self.model = f"stub:{name}"
        self.bias, self.noise = bias, noise

    def call(self, system: str, user: str, seed_key: str) -> SeatResult:
        mid = float(re.search(r"Market price \(mid\) now: ([0-9.]+)", user).group(1))
        h = int(hashlib.sha256((self.model + seed_key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        fair = min(0.99, max(0.01, mid + self.bias + (h - 0.5) * 2 * self.noise))
        action = "buy_yes" if fair > mid + 0.05 else "buy_no" if fair < mid - 0.05 else "no_trade"
        out = SeatOutput(
            fair_prob=fair, confidence=0.3 + 0.4 * h, horizon="24h",
            key_evidence=["stub"], what_would_change_my_mind="stub", action=action,
        )
        return SeatResult(seat="", model=self.model, output=out, raw=out.model_dump_json())


@dataclass
class Seat:
    persona: Persona
    backend: Backend
    second_round: bool = False  # sees the other seats' estimates (the Contrarian)

    @property
    def key(self) -> str:
        return self.persona.key

    def forecast(self, user: str, seed_key: str, retries: int = 1) -> SeatResult:
        last: SeatResult | None = None
        for _ in range(retries + 1):
            try:
                res = self.backend.call(self.persona.system_prompt(), user, seed_key)
            except (ValidationError, ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
                last = SeatResult(self.key, self.backend.model, None, "", error=f"{type(exc).__name__}: {exc}"[:300])
                continue
            res.seat = self.key
            if res.output is not None:
                try:
                    res.output = validate_output(res.output)
                    return res
                except ValueError as exc:
                    res.output, res.error = None, str(exc)
            last = res
            if res.error and res.error.startswith("refusal"):
                break  # a retry would refuse again
        assert last is not None
        return last


SEAT_MODELS = {
    # Different model families per seat so errors are less correlated.
    "fed_whisperer": ("claude", "claude-opus-5-5"),
    "sharp_money": ("claude", "claude-sonnet-5-5"),
    "storm_chaser": ("claude", "claude-haiku-5-5"),
    "analyst": ("claude", "claude-opus-5-5"),
    "contrarian": ("codex", None),
}
BASELINE_MODEL = "claude-opus-5-5"


@dataclass
class Roster:
    seats: list[Seat]
    baseline: Seat | None = field(default=None)


def build_roster(mode: str, effort: str = "medium", codex_timeout_s: int = 300) -> Roster:
    if mode == "stub":
        biases = {"fed_whisperer": -0.02, "sharp_money": 0.03, "storm_chaser": 0.0, "analyst": -0.01, "contrarian": 0.0}
        seats = [Seat(PERSONAS[k], StubBackend(k, b), second_round=(k == "contrarian")) for k, b in biases.items()]
        return Roster(seats, Seat(SINGLE_AGENT_BASELINE, StubBackend("single_agent")))
    if mode != "live":
        raise ValueError(mode)
    seats = []
    for key, (kind, model) in SEAT_MODELS.items():
        backend: Backend = ClaudeBackend(model, effort) if kind == "claude" else CodexBackend(model, codex_timeout_s)
        seats.append(Seat(PERSONAS[key], backend, second_round=(key == "contrarian")))
    return Roster(seats, Seat(SINGLE_AGENT_BASELINE, ClaudeBackend(BASELINE_MODEL, effort)))
