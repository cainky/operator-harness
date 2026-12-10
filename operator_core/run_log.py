"""Run log and artifact management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TextIO

from operator_core import chain as _chain
from operator_core.events import BaseEvent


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
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id
        self.run_dir = self.runs_dir / run_id
        self.artifacts_dir = self.run_dir / "artifacts"

        # Create directories
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(exist_ok=True)

        # Create empty log file. The hash chain is kept in memory: it covers what the
        # harness wrote, whatever later happens to the file (see operator_core.chain).
        self._log_path = self.run_dir / "run.jsonl"
        self._log_path.touch()
        self._chain = _chain.genesis(run_id)
        self._chained = 0

        # Write config if provided
        if config is not None:
            self._write_config(config)

    def _write_config(self, config: dict[str, Any]) -> None:
        """Write frozen config to run directory."""
        config_path = self.run_dir / "config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    def write(self, event: BaseEvent) -> None:
        """Append event to log file."""
        line = event.to_jsonl()
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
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
        path = self.artifacts_dir / name
        path.write_bytes(content)
        return path

    def artifact_path(self, name: str) -> Path:
        """Get path for artifact (may not exist yet)."""
        return self.artifacts_dir / name

    def read_events(self) -> list[dict[str, Any]]:
        """Read all events from log file."""
        events = []
        with open(self._log_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    events.append(json.loads(line))
        return events
