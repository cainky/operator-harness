"""Tests for the doctor diagnostic module."""

import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from typer.testing import CliRunner

from operator_core.cli import app
from operator_core.doctor import (
    DEFAULT_OLLAMA_MODEL,
    CheckResult,
    CheckStatus,
    check_docker,
    check_environment,
    check_kill_tree,
    check_ollama,
    check_run_cmd,
    check_workspace,
    run_all_checks,
)

runner = CliRunner()


class TestCheckStatus:
    """Test CheckStatus enum."""

    def test_status_values(self):
        """Test status enum values."""
        assert CheckStatus.OK == "ok"
        assert CheckStatus.WARN == "warn"
        assert CheckStatus.FAIL == "fail"
        assert CheckStatus.SKIP == "skip"


class TestDockerDiagnostics:
    @pytest.mark.parametrize("binary,expected", [
        (None, "install"),
        ("/path/to/docker", "start"),
    ])
    def test_unavailable_docker_suggests_the_right_next_step(self, binary, expected):
        with patch("operator_core.runners.docker.detect.docker_available", return_value=False), \
             patch("shutil.which", return_value=binary):
            result = check_docker()

        assert result.status == CheckStatus.SKIP
        assert expected in result.details.lower()

    def test_available_docker_reports_version(self):
        with patch("operator_core.runners.docker.detect.docker_available", return_value=True), \
             patch("operator_core.runners.docker.detect.docker_version", return_value="1.2.3"):
            result = check_docker()

        assert result.status == CheckStatus.OK
        assert "1.2.3" in result.message

    @pytest.mark.parametrize("inspect_result", [0, 1, "exception"])
    def test_runner_diagnostic_reports_only_checked_prerequisites(self, inspect_result):
        from operator_core.doctor import check_docker_runner

        with patch("operator_core.runners.docker.detect.docker_available", return_value=True), \
             patch("operator_core._subproc.run") as inspect:
            if inspect_result == "exception":
                inspect.side_effect = OSError("inspection failed")
            else:
                inspect.return_value.returncode = inspect_result
            result = check_docker_runner()
        assert "not tested" in result.details.lower()
        assert "active" not in result.message.lower()
        if inspect_result == 0:
            assert result.status == CheckStatus.OK
            assert "image available" in result.message.lower()
        else:
            assert result.status == CheckStatus.WARN
            assert "not confirmed" in result.message.lower()
            assert "not cached" not in result.details.lower()

    def test_wsl_runner_diagnostic_does_not_claim_execution_was_tested(self):
        from operator_core.doctor import check_wsl_runner

        with patch("operator_core.doctor.sys.platform", "win32"), \
             patch("operator_core.doctor.wsl_available", return_value=True), \
             patch("operator_core.doctor.default_distro", return_value="Ubuntu"), \
             patch("operator_core.doctor.check_wsl_python", return_value=True):
            result = check_wsl_runner()
        assert result.status == CheckStatus.OK
        assert "prerequisites" in result.message.lower()
        assert "not tested" in result.details.lower()


class TestCheckResult:
    """Test CheckResult dataclass."""

    def test_create_result(self):
        """Test creating a check result."""
        result = CheckResult(
            name="Test",
            status=CheckStatus.OK,
            message="All good",
            details="Extra info",
        )
        assert result.name == "Test"
        assert result.status == CheckStatus.OK
        assert result.message == "All good"
        assert result.details == "Extra info"

    def test_result_without_details(self):
        """Test creating result without details."""
        result = CheckResult(
            name="Test",
            status=CheckStatus.OK,
            message="All good",
        )
        assert result.details is None


class TestCheckOllama:
    """Test Ollama connectivity check."""

    @pytest.mark.parametrize("installed, status", [
        ([DEFAULT_OLLAMA_MODEL], CheckStatus.OK),
        (["llama3.2:3b"], CheckStatus.WARN),
    ])
    async def test_ollama_connected(self, installed, status):
        """A reachable server without the default model cannot run the quick start."""
        replies = {
            "/api/version": {"version": "0.5.4"},
            "/api/tags": {"models": [{"name": name} for name in installed]},
        }
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=replies[request.url.path]))
        client = httpx.AsyncClient(transport=transport)
        with patch("operator_core.doctor.httpx.AsyncClient", return_value=client):
            result = await check_ollama()
        assert result.status == status
        assert "0.5.4" in result.message
        if status == CheckStatus.WARN:
            assert f"ollama pull {DEFAULT_OLLAMA_MODEL}" in result.details

    async def test_ollama_is_optional_with_an_api_key(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
        result = await check_ollama("http://127.0.0.1:9")
        assert result.status == CheckStatus.SKIP

    @pytest.mark.asyncio
    async def test_ollama_connection_error(self, monkeypatch):
        """Test Ollama connection failure."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with patch("operator_core.doctor.httpx.AsyncClient") as mock_client:
            mock_instance = AsyncMock()
            mock_instance.get.side_effect = httpx.ConnectError("Connection refused")
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client.return_value = mock_instance

            result = await check_ollama()

            assert result.status == CheckStatus.FAIL
            assert "Cannot connect" in result.message
            assert result.details is not None

    @pytest.mark.asyncio
    async def test_ollama_timeout(self):
        """Test Ollama timeout."""
        with patch("operator_core.doctor.httpx.AsyncClient") as mock_client:
            mock_instance = AsyncMock()
            mock_instance.get.side_effect = httpx.TimeoutException("Timeout")
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client.return_value = mock_instance

            result = await check_ollama()

            assert result.status == CheckStatus.FAIL
            assert "timed out" in result.message

    @pytest.mark.asyncio
    async def test_ollama_bad_status_code(self):
        """Test Ollama returns bad status code."""
        mock_response = MagicMock()
        mock_response.status_code = 500

        with patch("operator_core.doctor.httpx.AsyncClient") as mock_client:
            mock_instance = AsyncMock()
            mock_instance.get.return_value = mock_response
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client.return_value = mock_instance

            result = await check_ollama()

            assert result.status == CheckStatus.FAIL
            assert "HTTP 500" in result.message


class TestCheckWorkspace:
    """Test workspace check."""

    def test_workspace_probe_preserves_existing_files(self, tmp_path):
        existing = tmp_path / "test.txt"
        existing.write_text("important project data", encoding="utf-8")

        result = check_workspace(tmp_path)

        assert result.status == CheckStatus.OK
        assert existing.read_text(encoding="utf-8") == "important project data"
        assert list(tmp_path.iterdir()) == [existing]

    def test_workspace_writable(self):
        """Test workspace is writable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = check_workspace(Path(tmpdir))
            assert result.status == CheckStatus.OK
            assert "Writable" in result.message

    def test_workspace_default_temp(self):
        """Test workspace defaults to temp directory."""
        result = check_workspace(None)
        assert result.status == CheckStatus.OK
        assert "Writable" in result.message

    def test_workspace_permission_denied(self):
        """Test workspace permission denied."""
        with patch("pathlib.Path.mkdir") as mock_mkdir:
            mock_mkdir.side_effect = PermissionError("Access denied")
            result = check_workspace(Path("/nonexistent/path"))
            assert result.status == CheckStatus.FAIL
            assert "Permission denied" in result.message


class TestCheckRunCmd:
    """Test subprocess execution check."""

    def test_run_cmd_success(self):
        """Test successful command execution."""
        result = check_run_cmd()
        assert result.status == CheckStatus.OK
        assert "Commands execute correctly" in result.message

    def test_run_cmd_failure(self):
        """Test command execution failure."""
        with patch("operator_core.doctor.NativeRunner") as mock_runner_cls:
            mock_runner_cls.return_value.close.return_value = True
            mock_result = MagicMock()
            mock_result.success = False
            mock_result.stdout = "error output"
            mock_result.error_message = "Command failed"
            mock_runner_cls.return_value.run_cmd.return_value = mock_result

            result = check_run_cmd()

            assert result.status == CheckStatus.FAIL

    def test_run_cmd_exception(self):
        """Test command execution exception."""
        with patch("operator_core.doctor.NativeRunner") as mock_runner_cls:
            mock_runner_cls.return_value.close.return_value = True
            mock_runner_cls.return_value.run_cmd.side_effect = Exception("Unexpected error")

            result = check_run_cmd()

            assert result.status == CheckStatus.FAIL
            assert "Unexpected error" in result.message

    def test_unconfirmed_runner_cleanup_is_a_failure(self):
        with patch("operator_core.doctor.NativeRunner") as runner:
            runner.return_value.run_cmd.return_value = MagicMock(success=True, stdout="test")
            runner.return_value.close.return_value = False
            result = check_run_cmd()
        assert result.status == CheckStatus.FAIL
        assert "cleanup" in result.message.lower()


class TestCheckKillTree:
    """Test process termination check."""

    def test_kill_tree_observes_a_real_background_process_exit(self):
        result = check_kill_tree()
        assert result.status == CheckStatus.OK
        assert "terminated" in result.message.lower()

    def test_missing_child_evidence_does_not_pass(self):
        with patch("operator_core.doctor._run_native_probe", return_value=MagicMock(success=True)):
            result = check_kill_tree()
        assert result.status == CheckStatus.FAIL

    def test_surviving_child_does_not_pass(self):
        import subprocess
        import sys

        from operator_core import _subproc

        child = _subproc.Popen([sys.executable, "-c", "import time; time.sleep(15)"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            def unclean_probe(_cmd, workspace, timeout_s):
                (workspace / "child.pid").write_text(str(child.pid), encoding="ascii")
                return MagicMock(success=True)

            with patch("operator_core.doctor._run_native_probe", side_effect=unclean_probe):
                result = check_kill_tree()
        finally:
            child.kill()
            child.wait(timeout=5)
        assert result.status == CheckStatus.FAIL
        assert "survived" in result.message.lower()


class TestCheckEnvironment:
    """Test environment check."""

    def test_environment_ok(self):
        """Test environment with required vars."""
        result = check_environment()
        assert result.status == CheckStatus.OK
        assert "Required vars present" in result.message

    def test_environment_missing_path(self):
        """Test environment with missing PATH."""
        with patch.dict(os.environ, {}, clear=True):
            result = check_environment()
            assert result.status == CheckStatus.FAIL
            assert "PATH" in result.message


class TestRunAllChecks:
    """Test running all checks."""

    @pytest.mark.asyncio
    async def test_run_all_checks(self):
        """Test running all diagnostic checks."""
        with patch("operator_core.doctor.check_ollama") as mock_ollama:
            mock_ollama.return_value = CheckResult(
                "Ollama", CheckStatus.OK, "Connected"
            )

            results = await run_all_checks()

            assert len(results) == 12
            assert results[0].name == "Version"
            assert results[1].name == "Ollama"


class TestDoctorCommand:
    """Test doctor CLI command."""

    @pytest.mark.parametrize("statuses,summary,exit_code", [
        ([CheckStatus.OK, CheckStatus.WARN, CheckStatus.FAIL, CheckStatus.SKIP],
         "1 passed, 1 warning, 1 failed, 1 skipped", 1),
        ([CheckStatus.SKIP, CheckStatus.SKIP],
         "0 passed, 0 warnings, 0 failed, 2 skipped", 0),
        ([CheckStatus.OK, CheckStatus.OK],
         "2 passed, 0 warnings, 0 failed, 0 skipped", 0),
    ])
    def test_summary_distinguishes_skipped_and_warning_checks(self, statuses, summary, exit_code):
        with patch("operator_core.doctor.run_all_checks") as checks:
            checks.return_value = [CheckResult(str(index), status, "result")
                                   for index, status in enumerate(statuses)]
            result = runner.invoke(app, ["doctor"])

        assert result.exit_code == exit_code
        assert summary in result.output

    def test_doctor_help(self):
        """Test doctor command help."""
        result = runner.invoke(app, ["doctor", "--help"])
        assert result.exit_code == 0
        assert "diagnostic checks" in result.output

    def test_doctor_command_basic(self):
        """Test basic doctor command execution."""
        with patch("operator_core.doctor.run_all_checks") as mock_checks:
            mock_checks.return_value = [
                CheckResult("Ollama", CheckStatus.OK, "Connected"),
                CheckResult("Workspace", CheckStatus.OK, "Writable"),
                CheckResult("Subprocess", CheckStatus.OK, "OK"),
                CheckResult("Kill-tree", CheckStatus.OK, "OK"),
                CheckResult("Environment", CheckStatus.OK, "OK"),
                CheckResult("Telegram", CheckStatus.SKIP, "Not configured"),
            ]

            result = runner.invoke(app, ["doctor"])

            assert result.exit_code == 0
            assert "Operator Doctor" in result.output

    def test_doctor_command_with_failure(self):
        """Test doctor command with failing check."""
        with patch("operator_core.doctor.run_all_checks") as mock_checks:
            mock_checks.return_value = [
                CheckResult("Ollama", CheckStatus.FAIL, "Cannot connect"),
                CheckResult("Workspace", CheckStatus.OK, "Writable"),
                CheckResult("Subprocess", CheckStatus.OK, "OK"),
                CheckResult("Kill-tree", CheckStatus.OK, "OK"),
                CheckResult("Environment", CheckStatus.OK, "OK"),
                CheckResult("Telegram", CheckStatus.SKIP, "Not configured"),
            ]

            result = runner.invoke(app, ["doctor"])

            assert result.exit_code == 1

    def test_doctor_command_verbose(self):
        """Test doctor command with verbose flag."""
        with patch("operator_core.doctor.run_all_checks") as mock_checks:
            mock_checks.return_value = [
                CheckResult(
                    "Ollama", CheckStatus.FAIL, "Cannot connect", "Try: ollama serve"
                ),
                CheckResult("Workspace", CheckStatus.OK, "Writable"),
                CheckResult("Subprocess", CheckStatus.OK, "OK"),
                CheckResult("Kill-tree", CheckStatus.OK, "OK"),
                CheckResult("Environment", CheckStatus.OK, "OK"),
                CheckResult("Telegram", CheckStatus.SKIP, "Not configured"),
            ]

            result = runner.invoke(app, ["doctor", "--verbose"])

            assert "ollama serve" in result.output

    def test_doctor_command_with_workspace(self):
        """Test doctor command with workspace option."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("operator_core.doctor.run_all_checks") as mock_checks:
                mock_checks.return_value = [
                    CheckResult("Ollama", CheckStatus.OK, "Connected"),
                    CheckResult("Workspace", CheckStatus.OK, f"Writable ({tmpdir})"),
                    CheckResult("Subprocess", CheckStatus.OK, "OK"),
                    CheckResult("Kill-tree", CheckStatus.OK, "OK"),
                    CheckResult("Environment", CheckStatus.OK, "OK"),
                    CheckResult("Telegram", CheckStatus.SKIP, "Not configured"),
                ]

                result = runner.invoke(app, ["doctor", "--workspace", tmpdir])

                assert result.exit_code == 0
                # Verify workspace was passed
                mock_checks.assert_called_once()
                call_args = mock_checks.call_args
                assert call_args[0][0] == Path(tmpdir)


def test_doctor_report_escapes_terminal_control_text_from_servers():
    """A model server chooses parts of these messages; they must not redraw the terminal."""
    from operator_core.cli_support.formatting import format_doctor_report
    from operator_core.doctor import CheckResult, CheckStatus

    hostile = "ok\x1b[2J\x1b]0;owned\x07 [red]x[/red]"
    body, _ = format_doctor_report(
        [CheckResult("Ollama", CheckStatus.WARN, hostile, details=hostile)], verbose=True, encoding="utf-8",
    )
    assert "\x1b" not in body and "\x07" not in body
    assert "\\x1b[2J" in body
