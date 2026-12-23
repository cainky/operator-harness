"""Run log verification: audit integrity checks.

Validates:
- JSONL structure (well-formed, required fields)
- event_id monotonicity
- Event schema (required fields by event type)
- Artifact hash integrity (sha256 matches logged hash)
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from operator_core import chain as _chain
from operator_core.tools._anchored_fs import anchored_path
from operator_core.tools._safe_read import FileTooLargeError
from operator_core.version import SUPPORTED_API_VERSIONS as _SUPPORTED_API_VERSIONS

MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
MAX_TOTAL_ARTIFACT_BYTES = 64 * 1024 * 1024


@dataclass
class VerifyIssue:
    """A single verification issue."""

    severity: str  # "error" or "warning"
    line: int  # 1-indexed line number in JSONL
    event_id: int | None
    message: str

    def __str__(self) -> str:
        prefix = "ERROR" if self.severity == "error" else "WARN"
        eid = f" event_id={self.event_id}" if self.event_id is not None else ""
        return f"  [{prefix}] line {self.line}{eid}: {self.message}"


@dataclass
class VerifyReport:
    """Result of run log verification."""

    run_id: str
    total_events: int = 0
    issues: list[VerifyIssue] = field(default_factory=list)
    artifacts_checked: int = 0
    artifacts_ok: int = 0
    artifacts_missing: int = 0
    artifacts_corrupted: int = 0
    has_run_start: bool = False
    has_run_end: bool = False
    core_api_version: int | None = None
    # Hash chain: "verified", "mismatch", "unanchored" or resource-limited.
    chain_head: str | None = None
    chain_status: str = "unanchored"

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    @property
    def errors(self) -> list[VerifyIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[VerifyIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "ok": self.ok,
            "total_events": self.total_events,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "artifacts_checked": self.artifacts_checked,
            "artifacts_ok": self.artifacts_ok,
            "artifacts_missing": self.artifacts_missing,
            "artifacts_corrupted": self.artifacts_corrupted,
            "has_run_start": self.has_run_start,
            "has_run_end": self.has_run_end,
            "chain_head": self.chain_head,
            "chain_status": self.chain_status,
            "issues": [str(i) for i in self.issues],
        }

    def format_text(self) -> str:
        lines = [f"Verify: {self.run_id}"]

        if self.ok and self.chain_status == "unanchored":
            lines.append(f"  Structure OK ({self.total_events} events); "
                         "integrity NOT verified (no anchor, no --expect-head)")
        elif self.ok:
            lines.append(f"  OK ({self.total_events} events, hash chain verified)")
        else:
            lines.append(f"  FAILED ({len(self.errors)} errors, {len(self.warnings)} warnings)")

        chain_text = {
            "verified": "matches the anchor (log not modified since it was written)",
            "mismatch": "DOES NOT match the anchor (log was modified)",
            "unanchored": "no anchor to compare against (pass --expect-head)",
            "unverified": "not checked (run log exceeded a verification resource limit)",
        }[self.chain_status]
        lines.append(f"  Chain head {self.chain_head}: {chain_text}")

        if self.artifacts_checked > 0:
            lines.append(
                f"  Artifacts: {self.artifacts_ok}/{self.artifacts_checked} ok"
                + (f", {self.artifacts_missing} missing" if self.artifacts_missing else "")
                + (f", {self.artifacts_corrupted} corrupted" if self.artifacts_corrupted else "")
            )

        if not self.has_run_start:
            lines.append("  Missing run_start event")
        if not self.has_run_end:
            lines.append("  Missing run_end event")

        for issue in self.issues:
            lines.append(str(issue))

        return "\n".join(lines)


# Required fields by event type
_REQUIRED_FIELDS: dict[str, list[str]] = {
    "run_start": ["run_id", "schema_version", "mode", "model"],
    "run_end": ["stop_reason", "total_steps", "total_tool_calls", "total_tokens", "wall_time_s"],
    "tool_call": ["tool_call_id", "tool", "args_summary"],
    "tool_result": ["tool_call_id", "tool", "success", "result_summary", "duration_ms"],
    "model_request": ["model", "provider", "message_count"],
    "model_response": ["finish_reason", "tool_calls", "content_length", "latency_ms"],
    "policy_decision": ["tool", "decision", "reason_codes"],
    "error": ["error_type", "error_message", "recoverable"],
    "compaction": ["level", "before_tokens", "after_tokens"],
    "user_prompt": ["prompt_kind", "default_action"],
    "user_response": ["response", "prompt_kind"],
}

_ARTIFACT_FIELDS = (
    "result_artifact", "args_artifact", "messages_artifact", "raw_response_artifact",
)


def _safe_artifact_path(artifacts_dir: Path, name: object) -> Path | None:
    """Resolve an artifact name from the log, or None unless it is a plain file name."""
    if not isinstance(name, str) or not name or name != Path(name).name or name in (".", ".."):
        return None
    candidate = artifacts_dir / name
    try:
        if candidate.resolve().parent != artifacts_dir.resolve():
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    return candidate


class _RunVerifier:
    """Single pass over a run log, collecting issues into a report."""

    def __init__(self, run_dir: Path, strict: bool) -> None:
        self.run_dir = run_dir
        self.log_path = run_dir / "run.jsonl"
        self.artifacts_dir = run_dir / "artifacts"
        self.report = VerifyReport(run_id=run_dir.name)
        # Severity of problems that only fail a strict verification.
        self.lenient = "error" if strict else "warning"
        self.last_event_id: int | None = None
        self.span_ids_seen: set[str] = set()
        self.chain_id = self.report.run_id
        self.chain_digest: bytes | None = None
        self.remaining_artifact_bytes = MAX_TOTAL_ARTIFACT_BYTES

    def verify(self, expect_head: str | None) -> VerifyReport:
        for line_num, line in self._text_lines():
            if line.strip():
                self._check_line(line_num, line.strip())
        self._check_chain(expect_head)
        if not self.report.has_run_start:
            self._issue(self.lenient, 0, None, "No run_start event found")
        if not self.report.has_run_end:
            self._issue(self.lenient, 0, None, "No run_end event found")
        return self.report

    def _issue(self, severity: str, line: int, event_id: int | None, message: str) -> None:
        self.report.issues.append(VerifyIssue(severity, line, event_id, message))

    def _text_lines(self) -> Iterator[tuple[int, str]]:
        """Yield decoded lines while hashing the same bytes into the chain."""
        try:
            for line_num, raw in _chain.iter_log_lines(self.log_path):
                if self.chain_digest is None:
                    # Seed from the first line read by this same pass. Separate
                    # opens could mix versions during a concurrent file replacement.
                    self._seed_chain(raw)
                self.chain_digest = hashlib.sha256(self.chain_digest + raw).digest()
                try:
                    yield line_num, raw.decode("utf-8")
                except UnicodeDecodeError:
                    self._issue("error", line_num, None, "Invalid UTF-8")
        except _chain.RunLogLimitError as exc:
            self.report.chain_status = "unverified"
            self._issue("error", exc.line_number, None, str(exc))
        except OSError as exc:
            self.report.chain_status = "unverified"
            detail = exc.strerror or str(exc)
            self._issue("error", 1, None, f"Run log cannot be safely read: {detail}")

    def _seed_chain(self, first_line: bytes) -> None:
        """Seed with the logged run id so a renamed or archived run still verifies."""
        try:
            _chain.check_json_complexity(first_line)
            first = json.loads(first_line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            first = None
        logged_id = first.get("run_id") if isinstance(first, dict) else None
        if isinstance(logged_id, str) and logged_id:
            self.chain_id = logged_id
        self.chain_digest = _chain.genesis(self.chain_id)

    def _check_line(self, line_num: int, line: str) -> None:
        try:
            _chain.check_json_complexity(line.encode("utf-8"))
            event = json.loads(line)
        except _chain.RunLogJsonComplexityError as exc:
            self._issue("error", line_num, None, str(exc))
            return
        except (ValueError, RecursionError) as exc:
            self._issue("error", line_num, None, f"Invalid JSON: {type(exc).__name__}")
            return

        self.report.total_events += 1
        if not isinstance(event, dict):
            self._issue("error", line_num, None, "Event is not a JSON object")
            return
        event_id = event.get("event_id")
        event_type = event.get("event")
        if event_type is None:
            self._issue("error", line_num, event_id, "Missing 'event' field")
            return

        if "timestamp" not in event:
            self._issue(self.lenient, line_num, event_id, "Missing 'timestamp' field")
        self._check_event_id(line_num, event_id)
        if event_type == "run_start":
            self.report.has_run_start = True
            self._check_api_version(line_num, event_id, event.get("core_api_version"))
        elif event_type == "run_end":
            self.report.has_run_end = True
        required = _REQUIRED_FIELDS.get(event_type, []) if isinstance(event_type, str) else []
        for name in required:
            if name not in event:
                self._issue("error", line_num, event_id,
                            f"{event_type}: missing required field '{name}'")
        self._check_spans(line_num, event_id, event.get("span_id"), event.get("parent_span_id"))
        for name in _ARTIFACT_FIELDS:
            if event.get(name) is not None:
                self._check_artifact(line_num, event_id, event[name], event.get("sha256"))

    def _check_event_id(self, line_num: int, event_id: object) -> None:
        if event_id is None:
            return
        if not isinstance(event_id, int):
            self._issue("error", line_num, event_id, "event_id is not an integer")
            return
        if self.last_event_id is not None and event_id <= self.last_event_id:
            self._issue("error", line_num, event_id,
                        f"event_id not monotonic: {event_id} <= {self.last_event_id}")
        self.last_event_id = event_id

    def _check_api_version(self, line_num: int, event_id: int | None, version: object) -> None:
        if version is None:
            return
        self.report.core_api_version = version
        if isinstance(version, int) and version not in _SUPPORTED_API_VERSIONS:
            self._issue(self.lenient, line_num, event_id,
                        f"core_api_version={version} not in "
                        f"supported set {sorted(_SUPPORTED_API_VERSIONS)}")

    def _check_spans(
        self, line_num: int, event_id: int | None, span_id: object, parent_id: object
    ) -> None:
        if not all(
            value is None or (isinstance(value, str) and len(value) <= 256)
            for value in (span_id, parent_id)
        ):
            self._issue("error", line_num, event_id,
                        "span ids must be strings of at most 256 characters")
            return
        if span_id is not None:
            self.span_ids_seen.add(span_id)
        if parent_id is not None and parent_id not in self.span_ids_seen:
            self._issue(self.lenient, line_num, event_id,
                        f"parent_span_id '{parent_id}' not seen earlier")

    def _check_artifact(
        self, line_num: int, event_id: int | None, name: object, logged_hash: object
    ) -> None:
        report = self.report
        report.artifacts_checked += 1
        path = _safe_artifact_path(self.artifacts_dir, name)
        if path is None:
            report.artifacts_corrupted += 1
            self._issue("error", line_num, event_id,
                        "Artifact path is not a plain file name inside artifacts/: "
                        f"{str(name)[:80]!r}")
            return
        if not path.is_file():
            report.artifacts_missing += 1
            self._issue(self.lenient, line_num, event_id, f"Artifact not found: {name}")
            return
        if logged_hash is None:
            report.artifacts_ok += 1
            return

        try:
            with anchored_path(self.run_dir, path) as safe_artifact:
                data = safe_artifact.read(min(MAX_ARTIFACT_BYTES, self.remaining_artifact_bytes))
        except FileTooLargeError:
            # Stop further artifact reads once any budget is exceeded.
            self.remaining_artifact_bytes = 0
            self._issue("error", line_num, event_id,
                        f"Artifact exceeds verification byte limit: {name}")
            return
        except FileNotFoundError:
            report.artifacts_missing += 1
            self._issue(self.lenient, line_num, event_id, f"Artifact not found: {name}")
            return
        except OSError as exc:
            report.artifacts_corrupted += 1
            self._issue("error", line_num, event_id,
                        f"Artifact cannot be safely read: {name} ({exc.strerror or str(exc)})")
            return
        self.remaining_artifact_bytes -= len(data)
        actual_hash = hashlib.sha256(data).hexdigest()[:12]
        if actual_hash == logged_hash:
            report.artifacts_ok += 1
        else:
            report.artifacts_corrupted += 1
            self._issue("error", line_num, event_id,
                        f"Artifact hash mismatch: {name} "
                        f"(logged={logged_hash}, actual={actual_hash})")

    def _check_chain(self, expect_head: str | None) -> None:
        report = self.report
        if report.chain_status == "unverified":
            return
        report.chain_head = (self.chain_digest or _chain.genesis(self.chain_id)).hex()
        if expect_head is None:
            try:
                anchor = _chain.read_anchor(self.chain_id)
            except ValueError:  # run id unusable as an anchor file name
                anchor = None
            expect_head = anchor["chain_head"] if anchor else None
        if expect_head is None:
            # No anchor and no --expect-head: nothing proves the log is unmodified.
            # Deleting the anchor must not turn a tampered log into a clean "OK".
            self._issue(self.lenient, 0, None,
                        "Integrity NOT checked: no saved anchor for this run and no --expect-head")
            return
        expected = expect_head.strip().lower()
        if expected == report.chain_head:
            report.chain_status = "verified"
        else:
            report.chain_status = "mismatch"
            self._issue("error", 0, None,
                        f"Hash chain mismatch: log hashes to {report.chain_head}, "
                        f"expected {expected} (the log was modified)")


def verify_run(
    run_dir: Path, strict: bool = False, expect_head: str | None = None
) -> VerifyReport:
    """Verify integrity of a run log.

    Args:
        run_dir: Path to run directory.
        strict: If True, treat warnings as errors (missing artifacts, etc.)
        expect_head: Chain head to compare against (e.g. the one printed at the end
            of the run). Defaults to the anchor saved outside the workspace.

    Returns:
        VerifyReport with issues found.

    Raises:
        FileNotFoundError: If run.jsonl doesn't exist.
    """
    run_dir = Path(os.path.abspath(run_dir))
    log_path = run_dir / "run.jsonl"
    if not log_path.exists():
        raise FileNotFoundError(f"Run log not found: {log_path}")
    return _RunVerifier(run_dir, strict).verify(expect_head)
