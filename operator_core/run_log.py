"""Run log and artifact management."""

from __future__ import annotations

import json
import os
from pathlib import Path, PureWindowsPath
from typing import Any, TextIO

from operator_core import chain as _chain
from operator_core.events import BaseEvent
from operator_core.tools._anchored_fs import anchored_path


def validate_run_id(run_id: object) -> str:
    """Require a run ID to be a plain directory name on POSIX and Windows."""
    if (
        not isinstance(run_id, str)
        or not run_id
        or run_id in {".", ".."}
        or "/" in run_id
        or "\\" in run_id
        or ":" in run_id
        or "\x00" in run_id
        or Path(run_id).name != run_id
        or PureWindowsPath(run_id).name != run_id
    ):
        raise ValueError("Run ID must be a plain directory name")
    return run_id


class RunLog:
    """Manages run directory, event log, and artifacts."""

    def __init__(
        self,
        runs_dir: Path,
        run_id: str,
        config: dict[str, Any] | None = None,
        echo: TextIO | None = None,
    ) -> None:
        # echo: also write every event line here (``--json`` streams events to stdout).
        self._echo = echo
        run_id = validate_run_id(run_id)
        self.runs_dir = Path(os.path.abspath(runs_dir))
        self.run_id = run_id
        self.run_dir = self.runs_dir / run_id
        self.artifacts_dir = self.run_dir / "artifacts"

        # Create each directory relative to an already-anchored parent. The run
        # directory itself must be new; accepting an existing path could let a
        # preplanted symlink or junction redirect initialization outside .runs.
        with anchored_path(Path(self.run_dir.anchor), self.run_dir, create_parents=True) as safe_run_dir:
            safe_run_dir.mkdir()
        with anchored_path(self.runs_dir, self.artifacts_dir) as safe_artifacts_dir:
            safe_artifacts_dir.mkdir()

        # Create the initial log through the same anchored atomic write boundary used
        # for later artifacts. The chain covers only events written by this object.
        self._log_path = self.run_dir / "run.jsonl"
        with anchored_path(self.runs_dir, self._log_path) as safe_log:
            safe_log.write(b"")
        self._chain = _chain.genesis(run_id)
        self._chained = 0

        # Write config if provided
        if config is not None:
            self._write_config(config)

    def _write_config(self, config: dict[str, Any]) -> None:
        """Write frozen config to run directory."""
        config_path = self.run_dir / "config.json"
        with anchored_path(self.runs_dir, config_path) as safe_config:
            safe_config.write(json.dumps(config, indent=2).encode("utf-8"))

    def write(self, event: BaseEvent) -> None:
        """Append event to log file."""
        line = event.to_jsonl()
        # Commands run inside the workspace can replace run.jsonl between event
        # writes. Open it relative to anchored directory handles and refuse leaf
        # symlinks/reparse points or hard links, so log output cannot be redirected
        # to an arbitrary path outside the run directory.
        with anchored_path(self.runs_dir, self._log_path) as safe_log:
            safe_log.append((line + "\n").encode("utf-8"))
        # Extend the chain only once the line is on disk, so a failed write can't
        # make an honest log look tampered with.
        self._chain = _chain.extend(self._chain, line)
        self._chained += 1
        if self._echo is not None:
            self._echo.write(line + "\n")
            self._echo.flush()

    @property
    def chain_head(self) -> str:
        """Hex head of the hash chain over every event written so far."""
        return self._chain.hex()

    def seal(self) -> Path:
        """Save the chain head as an anchor outside the workspace. Returns its path."""
        return _chain.write_anchor(self.run_id, self.chain_head, self._chained, self._log_path)

    def write_artifact(self, name: str, content: bytes) -> Path:
        """Write artifact file and return path."""
        path = self._artifact_target(name)
        # Artifact names may originate in tool output and the workspace can be
        # modified by commands between events. Anchor every parent component
        # and atomically replace the leaf so traversal, symlinks, and hard links
        # cannot redirect this host-side write.
        workspace = Path(os.path.abspath(self.runs_dir))
        with anchored_path(workspace, Path(os.path.abspath(path))) as safe_path:
            safe_path.write(content)
        return path

    def artifact_path(self, name: str) -> Path:
        """Get path for artifact (may not exist yet)."""
        return self._artifact_target(name)

    def _artifact_target(self, name: str) -> Path:
        """Return a safe artifact leaf path; artifact names cannot contain paths."""
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or ":" in name
            or "\x00" in name
            or Path(name).name != name
            or PureWindowsPath(name).name != name
        ):
            raise ValueError("Artifact name must be a plain file name")
        return self.artifacts_dir / name

    def read_events(self) -> list[dict[str, Any]]:
        """Read bounded events from the anchored run log."""
        with anchored_path(self.runs_dir, self._log_path) as safe_log:
            raw = safe_log.read(_chain.MAX_RUN_LOG_BYTES)
        lines = raw.splitlines()
        if len(lines) > _chain.MAX_RUN_LOG_LINES:
            raise _chain.RunLogLimitError(
                f"Run log exceeds {_chain.MAX_RUN_LOG_LINES} lines",
                _chain.MAX_RUN_LOG_LINES + 1,
            )
        events = []
        total_structural = 0
        for line_number, line in enumerate(lines, 1):
            if len(line) > _chain.MAX_RUN_LOG_LINE_BYTES:
                raise _chain.RunLogLimitError(
                    f"Run log line exceeds {_chain.MAX_RUN_LOG_LINE_BYTES} bytes",
                    line_number,
                )
            if not line.strip():
                continue
            total_structural += _chain.check_json_complexity(line)
            if total_structural > _chain.MAX_RUN_LOG_TOTAL_JSON_STRUCTURAL_CHARS:
                raise _chain.RunLogJsonComplexityError(
                    "Run log JSON structure exceeds total read limit"
                )
            events.append(json.loads(line.decode("utf-8")))
        return events
