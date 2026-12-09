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
    CheckResult,
    CheckStatus,
    check_environment,
    check_kill_tree,
    check_ollama,
    check_run_cmd,
    check_telegram,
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

    @pytest.mark.asyncio
    async def test_ollama_connected(self):
        """Test successful Ollama connection."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"version": "0.5.4"}

        with patch("operator_core.doctor.httpx.AsyncClient") as mock_client:
            mock_instance = AsyncMock()
            mock_instance.get.return_value = mock_response
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client.return_value = mock_instance

            result = await check_ollama()

            assert result.status == CheckStatus.OK
            assert "Connected" in result.message
            assert "0.5.4" in result.message

    @pytest.mark.asyncio
    async def test_ollama_connection_error(self):
        """Test Ollama connection failure."""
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
            mock_runner_cls.return_value.run_cmd.side_effect = Exception("Unexpected error")

            result = check_run_cmd()

            assert result.status == CheckStatus.FAIL
            assert "Unexpected error" in result.message


class TestCheckKillTree:
    """Test process termination check."""

    def test_kill_tree_success(self):
        """Test successful process termination."""
        result = check_kill_tree()
        assert result.status == CheckStatus.OK
        assert "termination works" in result.message

    def test_kill_tree_with_exit_code(self):
        """Test kill tree when command has exit code."""
        with patch("operator_core.doctor.NativeRunner") as mock_runner_cls:
            mock_result = MagicMock()
            mock_result.success = False
            mock_result.exit_code = 1  # Has exit code, so subprocess handling works
            mock_runner_cls.return_value.run_cmd.return_value = mock_result

            result = check_kill_tree()

            assert result.status == CheckStatus.OK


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


class TestCheckTelegram:
    """Test Telegram configuration check."""

    def test_telegram_not_configured(self):
        """Test Telegram not configured."""
        with patch.dict(os.environ, {}, clear=True):
            result = check_telegram()
            assert result.status == CheckStatus.SKIP
            assert "Not configured" in result.message

    def test_telegram_configured(self):
        """Test Telegram configured."""
        with patch.dict(
            os.environ,
            {"TELEGRAM_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "456"},
            clear=True,
        ):
            result = check_telegram()
            assert result.status == CheckStatus.OK
            assert "Configured" in result.message

    def test_telegram_partial_config(self):
        """Test Telegram with only token."""
        with patch.dict(os.environ, {"TELEGRAM_TOKEN": "123:abc"}, clear=True):
            result = check_telegram()
            assert result.status == CheckStatus.SKIP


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

            assert len(results) == 13  # Version + 8 original + 2 Docker + 2 MCP
            assert results[0].name == "Version"
            assert results[1].name == "Ollama"


class TestDoctorCommand:
    """Test doctor CLI command."""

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
