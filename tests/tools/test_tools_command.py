"""Tests for command execution tool."""

import sys
import time

from operator_core.tools.command import (
    COMMAND_FAILED,
    NOT_A_DIRECTORY,
    NOT_FOUND,
    PATH_ESCAPE,
    TIMEOUT,
    CmdResult,
    OutputBuffer,
    run_cmd,
)


class TestOutputBuffer:
    """Tests for OutputBuffer ring buffer."""

    def test_buffer_basic_write_read(self):
        """Should write and read data correctly."""
        buf = OutputBuffer(max_bytes=1024)
        buf.write(b"hello ")
        buf.write(b"world")

        content, truncated = buf.get_content()
        assert content == "hello world"
        assert not truncated

    def test_buffer_empty(self):
        """Empty buffer should return empty string."""
        buf = OutputBuffer()
        content, truncated = buf.get_content()
        assert content == ""
        assert not truncated

    def test_buffer_truncation(self):
        """Should truncate when exceeding max_bytes."""
        buf = OutputBuffer(max_bytes=10)
        buf.write(b"12345")  # 5 bytes
        buf.write(b"67890")  # 5 bytes = 10 total
        buf.write(b"ABCDE")  # 5 more = 15, should drop oldest

        content, truncated = buf.get_content()
        assert truncated
        # Should have dropped some data
        assert len(content.encode()) <= 10

    def test_buffer_large_single_write_truncation(self):
        """Should handle single write larger than buffer."""
        buf = OutputBuffer(max_bytes=5)
        buf.write(b"0123456789")  # 10 bytes

        content, truncated = buf.get_content()
        # When a single chunk exceeds capacity, we keep the last chunk
        # but mark as truncated
        assert truncated or len(content) <= 5

    def test_buffer_utf8_decoding(self):
        """Should decode UTF-8 content."""
        buf = OutputBuffer()
        buf.write("hello café".encode())

        content, truncated = buf.get_content()
        assert content == "hello café"
        assert not truncated

    def test_buffer_invalid_utf8_replaced(self):
        """Should replace invalid UTF-8 bytes."""
        buf = OutputBuffer()
        buf.write(b"hello \xff\xfe world")

        content, truncated = buf.get_content()
        assert "hello" in content
        assert "world" in content
        assert not truncated


class TestRunCmd:
    """Tests for run_cmd function."""

    def test_setup_timeout_does_not_start_process(self, tmp_path, monkeypatch):
        from operator_core.tools import command

        validate = command.validate_path

        def slow_validate(*args):
            time.sleep(0.05)
            return validate(*args)

        started = []
        monkeypatch.setattr(command, "validate_path", slow_validate)
        monkeypatch.setattr(command.subprocess, "Popen", lambda *a, **kw: started.append(True))
        result = run_cmd(["ignored"], tmp_path, timeout_s=0.01)
        assert result.error_code == TIMEOUT
        assert started == []

    def test_pre_cancelled_command_does_not_start_process(self, tmp_path, monkeypatch):
        import threading

        from operator_core.tools import command

        cancelled = threading.Event()
        cancelled.set()
        started = []
        monkeypatch.setattr(command.subprocess, "Popen", lambda *a, **kw: started.append(True))
        result = run_cmd(["ignored"], tmp_path, cancellation_event=cancelled)
        assert result.error_code == "CANCELLED"
        assert started == []

    def test_process_setup_time_reduces_wait_timeout(self, tmp_path, monkeypatch):
        from operator_core.tools import command

        process_tree = command.ProcessTree
        wait = command._wait_for_process
        timeouts = []

        def slow_supervision(proc):
            result = process_tree(proc)
            time.sleep(0.05)
            return result

        def record_wait(proc, timeout, cancellation_event):
            timeouts.append(timeout)
            return wait(proc, timeout, cancellation_event)

        monkeypatch.setattr(command, "ProcessTree", slow_supervision)
        monkeypatch.setattr(command, "_wait_for_process", record_wait)
        # A generous timeout: a busy machine can take over a second to start Python.
        result = run_cmd([sys.executable, "-c", "pass"], tmp_path, timeout_s=30)
        assert result.success
        assert 0 < timeouts[0] < 29.97

    def test_simple_command_success(self, tmp_path):
        """Should execute simple command successfully."""
        if sys.platform == "win32":
            result = run_cmd(["cmd", "/c", "echo hello"], tmp_path)
        else:
            result = run_cmd(["echo", "hello"], tmp_path)

        assert result.success
        assert result.exit_code == 0
        assert result.error_code is None

    def test_command_captures_stdout(self, tmp_path):
        """Should capture stdout output."""
        if sys.platform == "win32":
            result = run_cmd(["cmd", "/c", "echo hello world"], tmp_path)
        else:
            result = run_cmd(["echo", "hello world"], tmp_path)

        assert result.success
        assert "hello world" in result.stdout

    def test_command_captures_stderr(self, tmp_path):
        """Should capture stderr output."""
        if sys.platform == "win32":
            # Windows: use cmd /c to redirect echo to stderr
            result = run_cmd(["cmd", "/c", "echo error message 1>&2"], tmp_path)
        else:
            result = run_cmd(["sh", "-c", "echo error message >&2"], tmp_path)

        assert result.success
        assert "error message" in result.stderr

    def test_command_nonzero_exit_code(self, tmp_path):
        """Should handle non-zero exit codes."""
        if sys.platform == "win32":
            result = run_cmd(["cmd", "/c", "exit 42"], tmp_path)
        else:
            result = run_cmd(["sh", "-c", "exit 42"], tmp_path)

        assert not result.success
        assert result.exit_code == 42
        assert result.error_code == COMMAND_FAILED

    def test_command_timeout_kills_process(self, tmp_path):
        """Should kill process on timeout."""
        if sys.platform == "win32":
            # Windows: ping with long wait
            cmd = ["ping", "-n", "30", "127.0.0.1"]
        else:
            cmd = ["sleep", "30"]

        start = time.monotonic()
        result = run_cmd(cmd, tmp_path, timeout_s=1)
        elapsed = time.monotonic() - start

        assert not result.success
        assert result.error_code == TIMEOUT
        # Should have timed out, not waited full 30s
        assert elapsed < 10

    def test_command_cwd_validation_escape_rejected(self, tmp_path):
        """Should reject cwd that escapes workspace."""
        result = run_cmd(["echo", "test"], tmp_path, cwd="../..")

        assert not result.success
        assert result.error_code == PATH_ESCAPE

    def test_command_cwd_nonexistent(self, tmp_path):
        """Should fail if cwd doesn't exist."""
        result = run_cmd(["echo", "test"], tmp_path, cwd="nonexistent")

        assert not result.success
        assert result.error_code == NOT_FOUND

    def test_command_cwd_is_file(self, tmp_path):
        """Should fail if cwd is a file not directory."""
        (tmp_path / "file.txt").write_text("content")
        result = run_cmd(["echo", "test"], tmp_path, cwd="file.txt")

        assert not result.success
        assert result.error_code == NOT_A_DIRECTORY

    def test_command_cwd_subdir(self, tmp_path):
        """Should run command in subdirectory."""
        subdir = tmp_path / "subdir"
        subdir.mkdir()

        if sys.platform == "win32":
            result = run_cmd(["cmd", "/c", "cd"], tmp_path, cwd="subdir")
        else:
            result = run_cmd(["pwd"], tmp_path, cwd="subdir")

        assert result.success
        assert "subdir" in result.stdout

    def test_command_env_scrubbing(self, tmp_path):
        """Should not pass arbitrary env vars to subprocess."""
        import os

        # Set a custom env var that should not be passed through
        os.environ["MY_SECRET_VAR"] = "secret_value"
        try:
            if sys.platform == "win32":
                result = run_cmd(["cmd", "/c", "echo %MY_SECRET_VAR%"], tmp_path)
                # Windows echoes the literal %VAR% if not set
                assert "secret_value" not in result.stdout
            else:
                result = run_cmd(["sh", "-c", "echo $MY_SECRET_VAR"], tmp_path)
                # Should be empty since var not passed
                assert result.stdout.strip() == "" or "secret_value" not in result.stdout
        finally:
            del os.environ["MY_SECRET_VAR"]

    def test_command_does_not_inherit_editor_launch_variables(self, tmp_path, monkeypatch):
        """Inherited editors can execute arbitrary code from an allowlisted git command."""
        monkeypatch.setenv("EDITOR", "operator-editor-probe-secret")
        monkeypatch.setenv("VISUAL", "operator-visual-probe-secret")
        result = run_cmd(
            [
                sys.executable,
                "-c",
                "import os; print(os.getenv('EDITOR', '')); print(os.getenv('VISUAL', ''))",
            ],
            tmp_path,
        )

        assert result.success
        assert "operator-editor-probe-secret" not in result.stdout
        assert "operator-visual-probe-secret" not in result.stdout

    def test_command_disables_legacy_npm_onload_hook_even_with_overrides(self, tmp_path, monkeypatch):
        """Legacy npm loads onload-script from config before running any subcommand."""
        monkeypatch.setenv("NPM_CONFIG_ONLOAD_SCRIPT", "inherited-hook.cjs")
        result = run_cmd(
            [
                sys.executable,
                "-c",
                "import os; print(os.environ.get('NPM_CONFIG_ONLOAD_SCRIPT'))",
            ],
            tmp_path,
            env_override={
                "npm_config_onload_script": "lowercase-hook.cjs",
                "NPM_CONFIG_ONLOAD_SCRIPT": "uppercase-hook.cjs",
            },
        )

        assert result.success
        assert result.stdout.strip() == "false"

    def test_command_env_override(self, tmp_path):
        """Should allow explicit env override."""
        if sys.platform == "win32":
            result = run_cmd(
                ["cmd", "/c", "echo %TEST_VAR%"],
                tmp_path,
                env_override={"TEST_VAR": "test_value"},
            )
        else:
            result = run_cmd(
                ["sh", "-c", "echo $TEST_VAR"],
                tmp_path,
                env_override={"TEST_VAR": "test_value"},
            )

        assert result.success
        assert "test_value" in result.stdout

    def test_command_not_found(self, tmp_path):
        """Should handle command not found."""
        result = run_cmd(["nonexistent_command_xyz123"], tmp_path)

        assert not result.success
        assert result.error_code == NOT_FOUND

    def test_command_duration_tracked(self, tmp_path):
        """Should track command duration."""
        if sys.platform == "win32":
            result = run_cmd(["cmd", "/c", "echo test"], tmp_path)
        else:
            result = run_cmd(["echo", "test"], tmp_path)

        assert result.duration_ms >= 0
        # Should complete quickly
        assert result.duration_ms < 5000

    def test_output_buffer_truncation_large_output(self, tmp_path):
        """Should handle large output and mark truncation."""
        # Generate output that exceeds buffer size
        # Use a Python script to generate predictable output
        script = (
            "import sys\n"
            "for i in range(500):\n"
            "    print(f'line {i:04d} ' + 'x' * 50)\n"
        )
        (tmp_path / "gen_output.py").write_text(script)

        # Run with small buffer - output will be ~30KB, buffer is 4KB
        result = run_cmd(
            ["python", str(tmp_path / "gen_output.py")],
            tmp_path,
            max_output_bytes=4096,
        )

        assert result.success
        # Should be truncated due to small buffer
        assert result.stdout_truncated
        # Should have kept some output (the tail)
        assert len(result.stdout) > 0
        assert len(result.stdout.encode()) <= 4096

    def test_result_model_fields(self, tmp_path):
        """CmdResult should have all expected fields."""
        if sys.platform == "win32":
            result = run_cmd(["cmd", "/c", "echo test"], tmp_path)
        else:
            result = run_cmd(["echo", "test"], tmp_path)

        # Verify all fields exist
        assert hasattr(result, "success")
        assert hasattr(result, "exit_code")
        assert hasattr(result, "stdout")
        assert hasattr(result, "stderr")
        assert hasattr(result, "stdout_truncated")
        assert hasattr(result, "stderr_truncated")
        assert hasattr(result, "error_code")
        assert hasattr(result, "error_message")
        assert hasattr(result, "duration_ms")

    def test_command_with_arguments(self, tmp_path):
        """Should pass arguments correctly."""
        if sys.platform == "win32":
            result = run_cmd(["cmd", "/c", "echo", "arg1", "arg2"], tmp_path)
        else:
            result = run_cmd(["echo", "arg1", "arg2"], tmp_path)

        assert result.success
        assert "arg1" in result.stdout
        assert "arg2" in result.stdout


class TestCmdResult:
    """Tests for CmdResult model."""

    def test_cmdresult_inherits_toolresult(self):
        """CmdResult should inherit from ToolResult."""
        from operator_core.tools.base import ToolResult

        assert issubclass(CmdResult, ToolResult)

    def test_cmdresult_defaults(self):
        """CmdResult should have sensible defaults."""
        result = CmdResult(success=True)
        assert result.success is True
        assert result.exit_code is None
        assert result.stdout == ""
        assert result.stderr == ""
        assert result.stdout_truncated is False
        assert result.stderr_truncated is False
        assert result.duration_ms == 0

    def test_cmdresult_serialization(self):
        """CmdResult should serialize to dict."""
        result = CmdResult(
            success=True,
            exit_code=0,
            stdout="output",
            stderr="",
            duration_ms=100,
        )
        data = result.model_dump()
        assert data["success"] is True
        assert data["exit_code"] == 0
        assert data["stdout"] == "output"
        assert data["duration_ms"] == 100
