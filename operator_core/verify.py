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
    "spend": [
        "tool_call_id", "url", "verdict", "policy_decision",
        "quoted_usd", "network", "pay_to", "settlement_status", "cumulative_usd",
    ],
    "error": ["error_type", "error_message", "recoverable"],
    "compaction": ["level", "before_tokens", "after_tokens"],
    "user_prompt": ["prompt_kind", "default_action"],
    "user_response": ["response", "prompt_kind"],
}


def _hash_artifact(data: bytes) -> tuple[str, int]:
    """Hash bytes already read through the anchored file boundary."""
    return hashlib.sha256(data).hexdigest()[:12], len(data)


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

    artifacts_dir = run_dir / "artifacts"

    report = VerifyReport(run_id=run_dir.name)
    last_event_id: int | None = None
    span_ids_seen: set[str] = set()
    chain_id = report.run_id
    chain_digest: bytes | None = None
    remaining_artifact_bytes = MAX_TOTAL_ARTIFACT_BYTES

    def bounded_text_lines():
        nonlocal chain_id, chain_digest
        try:
            for line_num, raw_bytes in _chain.iter_log_lines(log_path):
                if chain_digest is None:
                    # Seed from the first line read by this same pass. Separate
                    # opens could mix versions during a concurrent file replacement.
                    try:
                        _chain.check_json_complexity(raw_bytes)
                        first = json.loads(raw_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError, RecursionError):
                        first = None
                    logged_id = first.get("run_id") if isinstance(first, dict) else None
                    if isinstance(logged_id, str) and logged_id:
                        chain_id = logged_id
                    chain_digest = _chain.genesis(chain_id)
                chain_digest = hashlib.sha256(chain_digest + raw_bytes).digest()
                try:
                    yield line_num, raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    report.issues.append(
                        VerifyIssue("error", line_num, None, "Invalid UTF-8")
                    )
        except _chain.RunLogLimitError as exc:
            report.chain_status = "unverified"
            report.issues.append(
                VerifyIssue("error", exc.line_number, None, str(exc))
            )
        except OSError as exc:
            report.chain_status = "unverified"
            detail = exc.strerror or str(exc)
            report.issues.append(
                VerifyIssue("error", 1, None, f"Run log cannot be safely read: {detail}")
            )

    for line_num, raw_line in bounded_text_lines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        # Parse JSON
        try:
            _chain.check_json_complexity(stripped.encode("utf-8"))
            ev = json.loads(stripped)
        except _chain.RunLogJsonComplexityError as exc:
            report.issues.append(
                VerifyIssue("error", line_num, None, str(exc))
            )
            continue
        except (ValueError, RecursionError) as exc:
            report.issues.append(
                VerifyIssue(
                    "error", line_num, None,
                    f"Invalid JSON: {type(exc).__name__}",
                )
            )
            continue

        report.total_events += 1

        # Must be a dict
        if not isinstance(ev, dict):
            report.issues.append(
                VerifyIssue("error", line_num, None, "Event is not a JSON object")
            )
            continue

        # Required base fields
        event_id = ev.get("event_id")
        event_type = ev.get("event")

        if event_type is None:
            report.issues.append(
                VerifyIssue("error", line_num, event_id, "Missing 'event' field")
            )
            continue

        if "timestamp" not in ev:
            sev = "error" if strict else "warning"
            report.issues.append(
                VerifyIssue(sev, line_num, event_id, "Missing 'timestamp' field")
            )

        # event_id monotonicity
        if event_id is not None:
            if not isinstance(event_id, int):
                report.issues.append(
                    VerifyIssue("error", line_num, event_id, "event_id is not an integer")
                )
            elif last_event_id is not None and event_id <= last_event_id:
                report.issues.append(
                    VerifyIssue(
                        "error", line_num, event_id,
                        f"event_id not monotonic: {event_id} <= {last_event_id}",
                    )
                )
            if isinstance(event_id, int):
                last_event_id = event_id

        # Track special events
        if event_type == "run_start":
            report.has_run_start = True
            # Check core API version compatibility
            api_ver = ev.get("core_api_version")
            if api_ver is not None:
                report.core_api_version = api_ver
                if isinstance(api_ver, int) and api_ver not in _SUPPORTED_API_VERSIONS:
                    sev = "error" if strict else "warning"
                    report.issues.append(
                        VerifyIssue(
                            sev, line_num, event_id,
                            f"core_api_version={api_ver} not in "
                            f"supported set {sorted(_SUPPORTED_API_VERSIONS)}",
                        )
                    )
        elif event_type == "run_end":
            report.has_run_end = True

        # Schema validation: check required fields
        required = _REQUIRED_FIELDS.get(event_type, []) if isinstance(event_type, str) else []
        for req_field in required:
            if req_field not in ev:
                report.issues.append(
                    VerifyIssue(
                        "error", line_num, event_id,
                        f"{event_type}: missing required field '{req_field}'",
                    )
                )

        # Span validation
        span_id = ev.get("span_id")
        parent_span_id = ev.get("parent_span_id")
        if not isinstance(span_id, (str, type(None))) or not isinstance(
            parent_span_id, (str, type(None))
        ) or any(
            isinstance(value, str) and len(value) > 256
            for value in (span_id, parent_span_id)
        ):
            report.issues.append(
                VerifyIssue(
                    "error", line_num, event_id,
                    "span ids must be strings of at most 256 characters",
                )
            )
            span_id = parent_span_id = None
        if span_id is not None:
            span_ids_seen.add(span_id)
        if parent_span_id is not None and parent_span_id not in span_ids_seen:
            sev = "error" if strict else "warning"
            report.issues.append(
                VerifyIssue(
                    sev, line_num, event_id,
                    f"parent_span_id '{parent_span_id}' not seen earlier",
                )
            )

        # Artifact validation
        for artifact_field in ("result_artifact", "args_artifact",
                               "messages_artifact", "raw_response_artifact"):
            artifact_name = ev.get(artifact_field)
            if artifact_name is None:
                continue

            report.artifacts_checked += 1
            artifact_path = _safe_artifact_path(artifacts_dir, artifact_name)
            if artifact_path is None:
                report.artifacts_corrupted += 1
                report.issues.append(
                    VerifyIssue(
                        "error", line_num, event_id,
                        f"Artifact path is not a plain file name inside artifacts/: "
                        f"{str(artifact_name)[:80]!r}",
                    )
                )
                continue

            if not artifact_path.is_file():
                report.artifacts_missing += 1
                sev = "error" if strict else "warning"
                report.issues.append(
                    VerifyIssue(
                        sev, line_num, event_id,
                        f"Artifact not found: {artifact_name}",
                    )
                )
                continue

            # If event has a sha256 field, verify it
            logged_hash = ev.get("sha256")
            if logged_hash is not None:
                try:
                    with anchored_path(run_dir, artifact_path) as safe_artifact:
                        artifact_data = safe_artifact.read(
                            min(MAX_ARTIFACT_BYTES, remaining_artifact_bytes)
                        )
                    actual_hash, bytes_read = _hash_artifact(artifact_data)
                    remaining_artifact_bytes -= bytes_read
                except FileTooLargeError:
                    # Stop further artifact reads once any budget is exceeded.
                    remaining_artifact_bytes = 0
                    report.issues.append(
                        VerifyIssue(
                            "error", line_num, event_id,
                            f"Artifact exceeds verification byte limit: {artifact_name}",
                        )
                    )
                    continue
                except FileNotFoundError:
                    report.artifacts_missing += 1
                    sev = "error" if strict else "warning"
                    report.issues.append(
                        VerifyIssue(sev, line_num, event_id, f"Artifact not found: {artifact_name}")
                    )
                    continue
                except OSError as exc:
                    report.artifacts_corrupted += 1
                    detail = exc.strerror or str(exc)
                    report.issues.append(
                        VerifyIssue(
                            "error", line_num, event_id,
                            f"Artifact cannot be safely read: {artifact_name} ({detail})",
                        )
                    )
                    continue
                if actual_hash != logged_hash:
                    report.artifacts_corrupted += 1
                    report.issues.append(
                        VerifyIssue(
                            "error", line_num, event_id,
                            f"Artifact hash mismatch: {artifact_name} "
                            f"(logged={logged_hash}, actual={actual_hash})",
                        )
                    )
                else:
                    report.artifacts_ok += 1
            else:
                report.artifacts_ok += 1

    # Hash and validate the same byte stream. The chain is seeded with the run id from
    # the first event so a renamed or archived run directory still verifies.
    if chain_digest is None:
        chain_digest = _chain.genesis(chain_id)
    if report.chain_status != "unverified":
        report.chain_head = chain_digest.hex()
        if expect_head is None:
            try:
                anchor = _chain.read_anchor(chain_id)
            except ValueError:  # run id unusable as an anchor file name
                anchor = None
            expect_head = anchor["chain_head"] if anchor else None
        if expect_head is not None:
            if expect_head.strip().lower() == report.chain_head:
                report.chain_status = "verified"
            else:
                report.chain_status = "mismatch"
                report.issues.append(VerifyIssue(
                    "error", 0, None,
                    f"Hash chain mismatch: log hashes to {report.chain_head}, "
                    f"expected {expect_head.strip().lower()} (the log was modified)",
                ))
        else:
            # No anchor and no --expect-head: nothing proves the log is unmodified.
            # Deleting the anchor must not turn a tampered log into a clean "OK".
            report.issues.append(VerifyIssue(
                "error" if strict else "warning", 0, None,
                "Integrity NOT checked: no saved anchor for this run and no --expect-head",
            ))

    # Structural checks
    if not report.has_run_start:
        report.issues.append(
            VerifyIssue("error" if strict else "warning", 0, None, "No run_start event found")
        )
    if not report.has_run_end:
        report.issues.append(
            VerifyIssue("error" if strict else "warning", 0, None, "No run_end event found")
        )

    return report
