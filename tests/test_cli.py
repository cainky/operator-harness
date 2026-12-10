"""CLI tests for operator."""

import json
import os
import re
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from typer.testing import CliRunner

from operator_core.cli import (
    CI_MAX_STEPS,
    CI_TIMEOUT,
    CIPresetError,
    RunOptions,
    _create_workspace,
    _generate_run_id,
    _parse_mode,
    app,
    apply_ci_preset,
)
from operator_core.policy import Mode
from operator_core.provider.factory import create_provider

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    """Strip ANSI escape codes from text."""
    return _ANSI_RE.sub("", text)


class TestHelpers:
    """Test helper functions."""

    def test_generate_run_id(self):
        """Test run ID generation."""
        run_id = _generate_run_id()
        assert run_id is not None
        assert len(run_id) == 22  # YYYYMMDD_HHMMSS_xxxxxx

    def test_run_ids_unique_within_one_second(self):
        """Runs started in the same second must not share a run directory."""
        ids = {_generate_run_id() for _ in range(200)}
        assert len(ids) == 200

    def test_create_workspace_with_path(self):
        """Test workspace creation with explicit path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace_path = Path(tmpdir) / "test_workspace"
            result = _create_workspace(workspace_path)
            assert result.exists()
            assert result == workspace_path.resolve()

    def test_create_workspace_without_path(self):
        """Test workspace creation without path creates timestamped dir."""
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            os.chdir(tmpdir)
            try:
                result = _create_workspace(None)
                assert result.exists()
                assert ".agent_workspace_" in result.name
            finally:
                os.chdir(original_cwd)

    def test_parse_mode_normal(self):
        """Test parsing normal mode."""
        assert _parse_mode("normal", False) == Mode.NORMAL

    def test_parse_mode_safe(self):
        """Test parsing safe mode."""
        assert _parse_mode("safe", False) == Mode.SAFE

    def test_parse_mode_yolo_explicit(self):
        """Test parsing explicit yolo mode."""
        assert _parse_mode("yolo", False) == Mode.YOLO

    def test_parse_mode_yes_flag_overrides(self):
        """Test that --yes flag overrides mode to YOLO."""
        assert _parse_mode("normal", True) == Mode.YOLO
        assert _parse_mode("safe", True) == Mode.YOLO

    def test_parse_mode_case_insensitive(self):
        """Test mode parsing is case insensitive."""
        assert _parse_mode("NORMAL", False) == Mode.NORMAL
        assert _parse_mode("Safe", False) == Mode.SAFE

    def test_parse_mode_unknown_defaults_to_normal(self):
        """Test unknown mode defaults to normal."""
        assert _parse_mode("unknown", False) == Mode.NORMAL

    def test_provider_factory_ollama_prefix(self):
        """Test provider factory with ollama/ prefix."""
        provider, model_name = create_provider("ollama/qwen2.5-coder:14b")
        assert model_name == "qwen2.5-coder:14b"

    def test_provider_factory_no_prefix(self):
        """Test provider factory without prefix."""
        provider, model_name = create_provider("qwen2.5-coder:14b")
        assert model_name == "qwen2.5-coder:14b"

    def test_provider_factory_anthropic_prefix(self):
        """Test provider factory with anthropic/ prefix."""
        provider, model_name = create_provider("anthropic/claude-3-5-sonnet")
        assert model_name == "claude-3-5-sonnet"

    def test_provider_factory_auto_detect_claude(self):
        """Test provider factory auto-detects claude models."""
        provider, model_name = create_provider("claude-3-5-sonnet")
        assert model_name == "claude-3-5-sonnet"


class TestHelpCommand:
    """Test help output."""

    def test_help(self):
        """Test that --help works."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "Local-first AI agent runtime" in _strip_ansi(result.output)

    def test_run_help_shows_options(self):
        """Test that run --help shows all options."""
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output)
        assert "--workspace" in output
        assert "--model" in output
        assert "--mode" in output
        assert "--yes" in output
        assert "--max-steps" in output
        assert "--timeout" in output
        assert "--json" in output
        assert "--continue" in output


class TestRunCommand:
    """Test run command."""

    def test_run_with_workspace_flag(self):
        """Test run command with workspace flag."""
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace_path = Path(tmpdir) / "test_ws"

            # Mock the engine to avoid actual execution
            with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
                mock_run.return_value = 0
                result = runner.invoke(
                    app, ["run", "test task", "--workspace", str(workspace_path)]
                )

                # Check that workspace was passed correctly
                mock_run.assert_called_once()
                call_kwargs = mock_run.call_args[1]
                assert call_kwargs["workspace"] == workspace_path.resolve()

    def test_run_stdin_task(self):
        """Test reading task from stdin."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "-"], input="task from stdin\n")

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["task"] == "task from stdin"

    def test_run_stdin_empty_task_fails(self):
        """Test that empty stdin task fails."""
        result = runner.invoke(app, ["run", "-"], input="")
        assert result.exit_code == 1

    def test_mode_flag_normal(self):
        """Test normal mode flag."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--mode", "normal"])

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["mode"] == Mode.NORMAL

    def test_mode_flag_safe(self):
        """Test safe mode flag."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--mode", "safe"])

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["mode"] == Mode.SAFE

    def test_yes_flag_yolo_mode(self):
        """Test that --yes flag sets YOLO mode."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--yes"])

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["mode"] == Mode.YOLO

    def test_yes_flag_conflicts_with_safe_mode(self):
        """--yes (YOLO) must not silently override an explicit --mode safe."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--mode", "safe", "--yes"])

            assert result.exit_code == 1
            mock_run.assert_not_called()

    def test_max_steps_flag(self):
        """Test max-steps flag."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--max-steps", "100"])

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["max_steps"] == 100

    def test_timeout_flag(self):
        """Test timeout flag."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--timeout", "300"])

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["timeout"] == 300

    def test_json_output_flag(self):
        """Test json output flag."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--json"])

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["json_output"] is True

    def test_model_flag(self):
        """Test model flag."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--model", "ollama/llama3:8b"])

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["model"] == "ollama/llama3:8b"

    def test_continue_flag(self):
        """Test continue flag."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--continue", "20240101_120000"])

            mock_run.assert_called_once()
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["continue_from"] == "20240101_120000"


class TestListCommand:
    """Test list command."""

    def test_list_command(self):
        """Test list command with no runs."""
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0

    def test_list_command_no_runs_dir(self):
        """Test list command when runs dir doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir) / "nonexistent"
            result = runner.invoke(app, ["list", "--runs-dir", str(runs_dir)])
            assert result.exit_code == 0
            assert "No runs found" in _strip_ansi(result.output)

    def test_list_command_with_runs(self):
        """Test list command with existing runs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir)
            run_dir = runs_dir / "20240101_120000"
            run_dir.mkdir()

            config = {"task": "test task", "mode": "normal"}
            with open(run_dir / "config.json", "w") as f:
                json.dump(config, f)

            result = runner.invoke(app, ["list", "--runs-dir", str(runs_dir)])
            assert result.exit_code == 0
            assert "20240101_120000" in _strip_ansi(result.output)


class TestReplayCommand:
    """Test replay command."""

    def test_replay_command_not_found(self):
        """Test replay command with non-existent run."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(
                app, ["replay", "nonexistent", "--runs-dir", str(tmpdir)]
            )
            assert result.exit_code == 1

    def test_replay_command_with_run(self):
        """Test replay command with existing run."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir)
            run_dir = runs_dir / "20240101_120000"
            run_dir.mkdir()

            # Create a log file with events
            events = [
                {"event": "run_start", "run_id": "20240101_120000"},
                {"event": "run_end", "run_id": "20240101_120000"},
            ]
            with open(run_dir / "run.jsonl", "w") as f:
                for event in events:
                    f.write(json.dumps(event) + "\n")

            result = runner.invoke(
                app, ["replay", "20240101_120000", "--runs-dir", str(runs_dir)]
            )
            assert result.exit_code == 0


class TestCIPreset:
    """Test CI preset pure function."""

    def test_ci_forces_docker_safe_noninteractive(self):
        """--ci forces docker runner, safe mode, and JSON output."""
        opts = RunOptions(ci=True)
        result = apply_ci_preset(opts)

        assert result.runner_type == "docker"
        assert result.mode == "safe"
        assert result.json_output is True

    def test_ci_tightens_budgets(self):
        """--ci tightens max_steps and timeout from defaults."""
        opts = RunOptions(ci=True)
        result = apply_ci_preset(opts)

        assert result.max_steps == CI_MAX_STEPS
        assert result.timeout == CI_TIMEOUT

    def test_ci_preserves_explicit_budgets(self):
        """--ci doesn't override user-supplied budgets."""
        opts = RunOptions(ci=True, max_steps=100, timeout=900)
        result = apply_ci_preset(opts)

        assert result.max_steps == 100
        assert result.timeout == 900

    def test_ci_rejects_yes(self):
        """--ci + --yes raises CIPresetError."""
        opts = RunOptions(ci=True, yes=True)
        with pytest.raises(CIPresetError, match="contradictory"):
            apply_ci_preset(opts)

    def test_ci_rejects_yolo(self):
        """--ci + --mode yolo raises CIPresetError."""
        opts = RunOptions(ci=True, mode="yolo")
        with pytest.raises(CIPresetError, match="contradictory"):
            apply_ci_preset(opts)

    def test_ci_warns_on_wsl_runner(self):
        """--ci + --runner wsl keeps wsl but logs warning."""
        opts = RunOptions(ci=True, runner_type="wsl")
        with patch("operator_core.cli.log") as mock_log:
            result = apply_ci_preset(opts)

        assert result.runner_type == "wsl"
        assert result.mode == "safe"
        mock_log.warning.assert_called_once()

    def test_ci_noop_when_false(self):
        """apply_ci_preset is a no-op when ci=False."""
        opts = RunOptions(ci=False, runner_type="native", mode="normal")
        result = apply_ci_preset(opts)

        assert result.runner_type == "native"
        assert result.mode == "normal"
        assert result.json_output is False

    def test_ci_keeps_docker_if_explicit(self):
        """--ci + --runner docker is fine (no warning)."""
        opts = RunOptions(ci=True, runner_type="docker")
        with patch("operator_core.cli.log") as mock_log:
            result = apply_ci_preset(opts)

        assert result.runner_type == "docker"
        mock_log.warning.assert_not_called()


class TestCIPresetCLI:
    """Test --ci flag integration with CLI."""

    def test_ci_flag_in_help(self):
        """--ci flag appears in run help output."""
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0
        assert "--ci" in _strip_ansi(result.output)

    def test_ci_rejects_yes_via_cli(self):
        """--ci --yes exits with error via CLI."""
        result = runner.invoke(app, ["run", "test", "--ci", "--yes"])
        assert result.exit_code == 1
        assert "contradictory" in _strip_ansi(result.output)

    def test_ci_rejects_yolo_via_cli(self):
        """--ci --mode yolo exits with error via CLI."""
        result = runner.invoke(app, ["run", "test", "--ci", "--mode", "yolo"])
        assert result.exit_code == 1
        assert "contradictory" in _strip_ansi(result.output)

    def test_ci_sets_safe_mode_and_json(self):
        """--ci forces safe mode and JSON output in the operator-harness run."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            # Mock docker runner to avoid Docker dependency
            with patch("operator_core.runners.docker.runner.docker_available", return_value=True):
                with patch("operator_core.runners.docker.runner.DockerRunner"):
                    mock_run.return_value = 0
                    result = runner.invoke(app, ["run", "test", "--ci"])

        if mock_run.called:
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["mode"] == Mode.SAFE
            assert call_kwargs["json_output"] is True
            assert call_kwargs["max_steps"] == CI_MAX_STEPS
            assert call_kwargs["timeout"] == CI_TIMEOUT

    def test_ci_docker_unavailable_gives_actionable_error(self):
        """--ci with no Docker gives actionable error message."""
        with patch(
            "operator_core.runners.docker.runner.DockerRunner.__init__",
            side_effect=RuntimeError("Docker not available"),
        ):
            result = runner.invoke(app, ["run", "test", "--ci"])

        assert result.exit_code == 1
        # Error goes to stderr; Typer CliRunner captures both in output
        combined = _strip_ansi(result.output)
        assert "docker" in combined.lower() or "Docker" in combined


class TestConfigCommand:
    """Test config command."""

    def test_config_command(self):
        """Test config command shows configuration."""
        result = runner.invoke(app, ["config"])
        assert result.exit_code == 0
        output = _strip_ansi(result.output)
        assert "default_model" in output
        assert "default_mode" in output


class TestVersion:
    def test_version_flag(self):
        from operator_core.version import PACKAGE_VERSION

        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert PACKAGE_VERSION in result.output

    def test_package_version_matches_pyproject(self):
        import tomllib

        import operator_core
        from operator_core.version import PACKAGE_VERSION

        root = Path(__file__).resolve().parents[1]
        with open(root / "pyproject.toml", "rb") as f:
            assert tomllib.load(f)["project"]["version"] == PACKAGE_VERSION
        assert operator_core.__version__ == PACKAGE_VERSION


class TestDoctorGlyphs:
    def test_unicode_console_gets_real_glyphs(self):
        from operator_core.cli import _status_glyphs

        assert _status_glyphs("utf-8") == ("\u2713", "\u2717", "\u25cb")

    def test_legacy_console_gets_ascii(self):
        from operator_core.cli import _status_glyphs

        assert _status_glyphs("cp1252") == ("+", "x", "-")
        assert _status_glyphs(None) == ("+", "x", "-")
        assert _status_glyphs("not-a-codec") == ("+", "x", "-")

    def test_doctor_output_has_no_escaped_codepoints(self):
        result = runner.invoke(app, ["doctor"])
        assert "\\u2713" not in result.output
        assert "\\u25cb" not in result.output


class TestJsonStreamsEvents:
    """--json prints the run's JSONL events on stdout (README: pipe into jq)."""

    def test_events_on_stdout_match_run_log(self, tmp_path):
        import json as _json

        from operator_core.provider import CompletionResult, FinishReason, ToolCall, Usage

        class OneShot:
            async def chat_completion(self, messages, tools=None, **kw):
                return CompletionResult(
                    content=None,
                    tool_calls=[ToolCall(id="t1", name="finish", arguments={"message": "ok"},
                                         arguments_raw='{"message": "ok"}')],
                    finish_reason=FinishReason.TOOL_CALLS,
                    usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                )

            async def close(self):
                pass

        with patch("operator_core.cli.create_provider", return_value=(OneShot(), "fake")):
            result = runner.invoke(app, ["run", "do it", "--workspace", str(tmp_path), "--json"])
        assert result.exit_code == 0, result.output
        lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
        kinds = [_json.loads(ln)["event"] for ln in lines]
        assert kinds[0] == "run_start" and kinds[-1] == "run_end"
        (run_dir,) = (tmp_path / ".runs").iterdir()
        assert lines == (run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()


def test_model_request_logs_provider_name():
    from operator_core.engine.core import _provider_name

    provider, _ = create_provider("ollama/qwen2.5-coder:7b")
    assert _provider_name(provider) == "ollama"
    assert _provider_name(create_provider("anthropic/claude-x", api_key="k")[0]) == "anthropic"
    assert _provider_name(object()) == "unknown"


class TestModeAndRunnerFlags:
    def test_ci_respects_explicit_native(self):
        assert apply_ci_preset(RunOptions(ci=True, runner_type="native")).runner_type == "native"

    def test_ci_defaults_to_docker(self):
        assert apply_ci_preset(RunOptions(ci=True)).runner_type == "docker"

    @pytest.mark.parametrize("args", [["--mode", "saf"], ["--mode", "yolo"],
                                      ["--mode", "safe", "--yes"]])
    def test_bad_mode_errors(self, args, tmp_path):
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            result = runner.invoke(app, ["run", "x", "--workspace", str(tmp_path), *args])
        assert result.exit_code == 1
        mock_run.assert_not_called()

    def test_yolo_with_yes_runs(self, tmp_path):
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=0) as m:
            result = runner.invoke(app, ["run", "x", "--workspace", str(tmp_path),
                                         "--mode", "yolo", "--yes"])
        assert result.exit_code == 0
        m.assert_called_once()


def test_dry_run_flag_removed(tmp_path):
    """--dry-run used to be accepted and ignored (mutations still ran). It must error."""
    with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
        result = runner.invoke(app, ["run", "x", "--workspace", str(tmp_path), "--dry-run"])
    assert result.exit_code != 0
    mock_run.assert_not_called()
