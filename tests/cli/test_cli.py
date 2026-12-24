"""CLI tests for operator."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from click import unstyle
from typer.testing import CliRunner

from operator_core.cli import (
    _create_workspace,
    _generate_run_id,
    app,
)
from operator_core.cli_support.ci_preset import (
    CI_MAX_STEPS,
    CI_TIMEOUT,
    CIPresetError,
    RunOptions,
    apply_ci_preset,
)
from operator_core.cli_support.run_options import _parse_mode
from operator_core.policy import Mode
from operator_core.provider.factory import create_provider
from operator_core.tools.command import CmdResult

runner = CliRunner()


@pytest.mark.parametrize("extra", [[], ["--ci", "--runner", "native"]])
def test_cli_forwards_context_and_output_limits(tmp_path, extra):
    with patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=0) as run:
        result = runner.invoke(app, [
            "run", "task", "--workspace", str(tmp_path),
            "--context-tokens", "32000", "--output-tokens", "6000", *extra,
        ])

    assert result.exit_code == 0, result.output
    assert run.call_args.kwargs["max_context_tokens"] == 32000
    assert run.call_args.kwargs["max_output_tokens"] == 6000


@pytest.mark.parametrize("option", ["--context-tokens", "--output-tokens"])
def test_cli_rejects_nonpositive_context_limits_before_startup(tmp_path, option):
    workspace = tmp_path / "new"
    with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as run:
        result = runner.invoke(app, ["run", "task", "--workspace", str(workspace), option, "0"])

    assert result.exit_code != 0
    assert option in unstyle(result.output)
    assert "range" in unstyle(result.output)
    assert not workspace.exists()
    run.assert_not_called()


@pytest.mark.parametrize("value", ["automatic", "ON", ""])
def test_cli_rejects_unknown_text_tool_fallback_before_startup(tmp_path, value):
    workspace = tmp_path / "new"
    with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as run:
        result = runner.invoke(app, ["run", "task", "--workspace", str(workspace),
                                     "--text-tool-fallback", value])
    assert result.exit_code != 0
    assert "--text-tool-fallback" in unstyle(result.output)
    assert "off, on, or auto" in unstyle(result.output)
    assert not workspace.exists()
    run.assert_not_called()


@pytest.mark.asyncio
async def test_run_agent_records_limits_and_passes_output_cap_to_provider(tmp_path):
    from operator_core.cli import _run_agent
    from operator_core.provider import CompletionResult, FinishReason, ToolCall

    provider = AsyncMock()
    provider.chat_completion.return_value = CompletionResult(
        content=None, finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=[ToolCall(id="finish", name="finish", arguments={"message": "done"},
                             arguments_raw='{"message":"done"}')],
    )
    with patch("operator_core.cli.create_provider", return_value=(provider, "model")):
        code = await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                                tmp_path / "runs", max_context_tokens=32000, max_output_tokens=6000)

    assert code == 0
    assert provider.chat_completion.await_args.kwargs["max_tokens"] == 6000
    config_path = next((tmp_path / "runs").glob("*/config.json"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["max_context_tokens"] == 32000
    assert config["max_output_tokens"] == 6000


def test_cli_run_records_effective_scrutiny_settings_without_check_arguments(tmp_path):
    from operator_core.provider import CompletionResult, FinishReason, ToolCall

    class Provider:
        async def chat_completion(self, **kwargs):
            return CompletionResult(
                content=None, finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=[ToolCall(id="finish", name="finish", arguments={"message": "done"},
                                     arguments_raw='{"message":"done"}')],
            )

        async def close(self):
            pass

    workspace = tmp_path / "project"
    secret = "private-check-argument-7392"
    with patch("operator_core.cli.create_provider", return_value=(Provider(), "model")):
        result = runner.invoke(app, [
            "run", "task", "--workspace", str(workspace), "--tier", "standard",
            "--runner", "native", "--json", "--redact-artifacts", "--allow-sensitive",
            "--text-tool-fallback", "off", "--check-rounds", "2",
            "--check", f'python -c "pass" {secret}',
        ])
    assert result.exit_code == 0, result.output
    config_path = next((workspace / ".runs").glob("*/config.json"))
    config_text = config_path.read_text(encoding="utf-8")
    config = json.loads(config_text)
    assert config["tier"] == "standard" and config["mode"] == "safe"
    assert config["runner"] == "native"
    assert config["done_check_count"] == 1 and config["max_check_rounds"] == 2
    assert config["check_timeout_s"] == 300
    assert config["redact_artifacts"] is True and config["allow_sensitive"] is True
    assert config["text_tool_fallback"] == "off"
    assert secret not in config_text
    assert secret not in (config_path.parent / "run.jsonl").read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows command-line parsing")
def test_check_command_windows_quoted_arguments():
    from operator_core.cli_support.run_options import _split_check_command

    assert _split_check_command('python -c "print(1 + 2)"') == [
        "python", "-c", "print(1 + 2)"
    ]


@pytest.mark.parametrize("check", ['""', "python \x00bad", "python \ud800"])
def test_cli_rejects_invalid_checks_before_startup(tmp_path, check):
    workspace = tmp_path / "new"
    with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as run:
        result = runner.invoke(app, ["run", "task", "--workspace", str(workspace), "--check", check])

    assert result.exit_code != 0
    assert "--check" in unstyle(result.output)
    assert not workspace.exists()
    run.assert_not_called()


def test_check_command_accepts_empty_non_executable_argument():
    from operator_core.cli_support.run_options import _split_check_command

    assert _split_check_command('python ""') == ["python", ""]


@pytest.mark.parametrize("extra", [
    ["--runner", "docker"],
    ["--tier", "contained"],
    ["--ci"],
])
def test_linux_runner_check_uses_posix_quoting_after_runner_resolution(tmp_path, extra):
    with patch("operator_core.runners.docker.DockerRunner"), \
            patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=0) as run:
        result = runner.invoke(app, [
            "run", "task", "--workspace", str(tmp_path), "--check", "python -c 'exit(1)'", *extra,
        ])

    assert result.exit_code == 0, result.output
    argv = run.call_args.kwargs["done_checks"][0]
    assert argv == ["python", "-c", "exit(1)"]
    command = subprocess.run([sys.executable, *argv[1:]], capture_output=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert command.returncode == 1


def test_wsl_check_uses_posix_quoting():
    from operator_core.cli_support.run_options import _split_check_command

    assert _split_check_command("python -c 'exit(1)'", runner_type="wsl") == ["python", "-c", "exit(1)"]


def test_unknown_runner_with_tier_is_rejected_before_startup(tmp_path):
    workspace = tmp_path / "new"
    with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as run:
        result = runner.invoke(app, ["run", "task", "--workspace", str(workspace),
                                     "--tier", "standard", "--check", "python -V",
                                     "--runner", "unknown"])
    assert result.exit_code != 0
    assert "runner" in unstyle(result.output).lower()
    assert not workspace.exists()
    run.assert_not_called()


def test_isolated_cli_exports_only_after_success(tmp_path):
    source = tmp_path / "project"
    source.mkdir()
    (source / "file.txt").write_text("before\n")
    patch_path = tmp_path / "result.patch"

    async def simulate_run(**kwargs):
        assert kwargs["mode"] == Mode.YOLO
        assert kwargs["max_context_tokens"] == 16000
        assert kwargs["max_output_tokens"] == 4096
        assert kwargs["runner"] is not kwargs["check_runner"]
        (kwargs["workspace"] / "file.txt").write_text("after\n")
        checked = kwargs["prepare_check_workspace"]()
        assert (checked / "file.txt").read_text() == "after\n"
        (kwargs["copy_check_workspace"]() / "file.txt").write_text("written by a check\n")
        (kwargs["workspace"] / "file.txt").write_text("unverified\n")
        kwargs["finalize_success"]()
        return 0

    class FakeDocker:
        def run_cmd(self, cmd, workspace_root):
            return CmdResult(success=True, exit_code=0)

        def __init__(self, **kwargs):
            self.user = kwargs.get("user")
            self.readonly_workspace = kwargs.get("readonly_workspace", False)

    with patch("operator_core.runners.docker.DockerRunner", FakeDocker), \
            patch("operator_core.cli._run_agent", side_effect=simulate_run):
        result = runner.invoke(app, ["run", "task", "--tier", "isolated", "--yes",
                                    "--workspace", str(source), "--check", "python -V",
                                    "--patch-out", str(patch_path)])
    assert result.exit_code == 0, result.output
    assert (source / "file.txt").read_text() == "before\n"
    assert b"after" in patch_path.read_bytes()
    assert b"unverified" not in patch_path.read_bytes()
    assert b"written by a check" not in patch_path.read_bytes()


def test_isolated_cli_does_not_export_failed_run(tmp_path):
    source = tmp_path / "project"
    source.mkdir()
    patch_path = tmp_path / "result.patch"

    class FakeDocker:
        def run_cmd(self, cmd, workspace_root):
            return CmdResult(success=True, exit_code=0)

        def __init__(self, **kwargs):
            self.user = kwargs.get("user")

    with patch("operator_core.runners.docker.DockerRunner", FakeDocker), \
            patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=8):
        result = runner.invoke(app, ["run", "task", "--tier", "isolated",
                                    "--workspace", str(source), "--check", "python -V",
                                    "--patch-out", str(patch_path)])
    assert result.exit_code == 8
    assert not patch_path.exists()


@pytest.fixture
def isolated_run(tmp_path, monkeypatch):
    """Invoke `run` from inside a project with a fake Docker and an agent that edits one file."""
    project = tmp_path / "shop"
    project.mkdir()
    (project / "file.txt").write_text("before\n")
    monkeypatch.chdir(project)

    class FakeDocker:
        def __init__(self, **kwargs):
            self.user = kwargs.get("user")

        def run_cmd(self, cmd, workspace_root):
            if "test -d /node_modules" in cmd:
                return CmdResult(success=False, exit_code=1, error_code="COMMAND_FAILED")
            return CmdResult(success=True, exit_code=0)

    async def edit(**kwargs):
        (kwargs["workspace"] / "file.txt").write_text("after\n")
        kwargs["prepare_check_workspace"]()
        kwargs["finalize_success"]()
        return 0

    def invoke(*args):
        with patch("operator_core.runners.docker.DockerRunner", FakeDocker), \
                patch("operator_core.cli._run_agent", side_effect=edit) as agent:
            result = runner.invoke(app, ["run", "task", "--check", "python -V", *args])
        return result, agent.call_args.kwargs if agent.called else None
    return invoke


def test_isolated_run_needs_only_a_check(isolated_run, tmp_path):
    result, kwargs = isolated_run("--tier", "isolated")
    assert result.exit_code == 0, result.output
    assert kwargs["mode"] == Mode.YOLO and kwargs["source_workspace"] == (tmp_path / "shop").resolve()
    (patch_path,) = tmp_path.glob("shop-*.patch")
    assert (tmp_path / "shop" / "file.txt").read_text() == "before\n"
    assert str(patch_path) in result.output
    assert "file.txt | 2 +-" in result.output


def test_isolated_node_project_says_when_the_image_has_no_dependencies(isolated_run, tmp_path):
    assert "/node_modules" not in isolated_run("--tier", "isolated")[0].output
    (tmp_path / "shop" / "node_modules").mkdir()
    result, _ = isolated_run("--tier", "isolated", "--patch-out", "../second.patch")
    assert result.exit_code == 0, result.output
    assert "python:3.11-slim has no /node_modules" in " ".join(result.output.split())


def test_patch_out_selects_an_isolated_run(isolated_run, tmp_path):
    result, kwargs = isolated_run("--patch-out", "../fix.patch")
    assert result.exit_code == 0, result.output
    assert kwargs["tier"] == "isolated" and (tmp_path / "fix.patch").is_file()


@pytest.mark.parametrize(("args", "mode"), [
    (["--ci"], Mode.YOLO), (["--yes"], Mode.YOLO),
    (["--mode", "safe"], Mode.SAFE), (["--mode", "normal"], Mode.SAFE),
])
def test_isolated_run_asks_only_when_a_mode_is_chosen(isolated_run, args, mode):
    result, kwargs = isolated_run("--tier", "isolated", *args)
    assert result.exit_code == 0, result.output
    assert kwargs["mode"] == mode


@pytest.mark.parametrize("args", [["--tier", "standard", "--patch-out", "../fix.patch"],
                                  ["--patch-out", "inside.patch"],
                                  ["--tier", "isolated", "--workspace", "missing"]])
def test_isolated_paths_that_cannot_work_are_refused(isolated_run, args):
    result, kwargs = isolated_run(*args)
    assert result.exit_code == 1 and kwargs is None


def test_isolated_startup_failure_closes_created_runner(tmp_path):
    from operator_core.isolated_workspace import IsolationError

    source = tmp_path / "project"
    source.mkdir()
    created = []

    class FakeDocker:
        def run_cmd(self, cmd, workspace_root):
            return CmdResult(success=True, exit_code=0)

        def __init__(self, **kwargs):
            self.closed = 0
            created.append(self)

        def close(self):
            self.closed += 1
            return True

    with patch("operator_core.runners.docker.DockerRunner", FakeDocker), \
            patch("operator_core.cli.IsolatedWorkspace", side_effect=IsolationError("setup failed")):
        result = runner.invoke(app, ["run", "task", "--tier", "isolated", "--workspace",
                                    str(source), "--check", "python -V", "--patch-out",
                                    str(tmp_path / "result.patch")])
    assert result.exit_code == 1
    assert len(created) == 1 and created[0].closed == 1


def test_check_runner_startup_failure_closes_work_runner(tmp_path):
    from operator_core.runners.docker.runner import DockerRunnerError

    source = tmp_path / "project"
    source.mkdir()
    created = []

    class FakeDocker:
        def run_cmd(self, cmd, workspace_root):
            return CmdResult(success=True, exit_code=0)

        def __init__(self, **kwargs):
            if created:
                raise DockerRunnerError("check runner failed")
            self.closed = 0
            created.append(self)

        def close(self):
            self.closed += 1
            return True

    with patch("operator_core.runners.docker.DockerRunner", FakeDocker):
        result = runner.invoke(app, ["run", "task", "--tier", "isolated", "--workspace",
                                    str(source), "--check", "python -V", "--patch-out",
                                    str(tmp_path / "result.patch")])
    assert result.exit_code == 1
    assert len(created) == 1 and created[0].closed == 1


def test_event_loop_startup_failure_closes_runner(tmp_path):
    created = []

    class FakeRunner:
        def __init__(self):
            self.closed = 0
            created.append(self)

        def close(self):
            self.closed += 1
            return True

    def fail_start(coroutine):
        coroutine.close()
        raise RuntimeError("loop startup failed")

    with patch("operator_core.cli.NativeRunner", FakeRunner), \
            patch("operator_core.cli.asyncio.run", side_effect=fail_start):
        result = runner.invoke(app, ["run", "task", "--runner", "native", "--workspace", str(tmp_path)])
    assert isinstance(result.exception, RuntimeError)
    assert len(created) == 1 and created[0].closed == 1


def test_standard_tier_uses_safe_mode(tmp_path):
    with patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=0) as run:
        result = runner.invoke(app, ["run", "task", "--tier", "standard", "--mode", "normal",
                                    "--workspace", str(tmp_path), "--check", "python -V"])
    assert result.exit_code == 0
    assert run.call_args.kwargs["mode"] == Mode.SAFE


@pytest.mark.asyncio
async def test_run_log_is_sealed_even_if_provider_close_fails(tmp_path):
    from operator_core.cli import _run_agent
    from operator_core.engine import ExitCode

    class Provider:
        async def close(self):
            raise RuntimeError("close failed")

    class Engine:
        def __init__(self, **kwargs):
            pass

        async def run(self, task):
            return ExitCode.SUCCESS

    with patch("operator_core.cli.create_provider", return_value=(Provider(), "model")), \
            patch("operator_core.cli.AgentEngine", Engine), \
            patch("operator_core.cli._seal_run_log") as seal:
        with pytest.raises(RuntimeError, match="close failed"):
            await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                             tmp_path / "runs")
    seal.assert_called_once()
    config_path = next((tmp_path / "runs").glob("*/config.json"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["max_tool_calls"] == 100
    assert config["timeout"] == 60


@pytest.mark.asyncio
async def test_engine_startup_failure_closes_all_resources_and_preserves_error(tmp_path):
    from operator_core.cli import _run_agent

    class Resource:
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1
            return True

    class Provider:
        closed = 0

        async def close(self):
            self.closed += 1
            raise RuntimeError("provider close failed")

    provider, runner_resource, check_resource = Provider(), Resource(), Resource()
    with patch("operator_core.cli.create_provider", return_value=(provider, "model")), \
            patch("operator_core.cli.AgentEngine", side_effect=ValueError("startup failed")), \
            patch("operator_core.cli._seal_run_log") as seal:
        with pytest.raises(ValueError, match="startup failed"):
            await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                             tmp_path / "runs", runner=runner_resource, check_runner=check_resource)
    assert (runner_resource.closed, check_resource.closed, provider.closed) == (1, 1, 1)
    seal.assert_called_once()


@pytest.mark.parametrize("failed_resource", ["work", "check"])
@pytest.mark.parametrize("failure", ["false", "exception"])
@pytest.mark.asyncio
async def test_startup_retries_unconfirmed_cleanup_without_masking_error(
    tmp_path, failed_resource, failure,
):
    from operator_core.cli import _run_agent

    calls = []

    class Resource:
        close_requires_confirmation = True

        def __init__(self, name):
            self.name = name
            self.closed = 0

        def close(self):
            self.closed += 1
            calls.append(self.name)
            if self.name == failed_resource and self.closed == 1:
                if failure == "exception":
                    raise RuntimeError("private cleanup detail")
                return False
            return True

    work, check = (Resource(name) for name in ("work", "check"))
    provider = AsyncMock()
    with patch("operator_core.cli.create_provider", return_value=(provider, "model")), \
            patch("operator_core.cli.AgentEngine", side_effect=ValueError("startup failed")), \
            patch("operator_core.cli._seal_run_log"):
        with pytest.raises(ValueError, match="startup failed"):
            await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                             tmp_path / "runs", runner=work, check_runner=check)
    assert calls == ["check", "work", failed_resource]
    provider.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_provider_factory_failure_closes_shared_runner_once(tmp_path):
    from operator_core.cli import _run_agent

    class Resource:
        closed = 0

        def close(self):
            self.closed += 1
            return True

    runner_resource = Resource()
    with patch("operator_core.cli.create_provider", side_effect=ValueError("provider setup failed")), \
            patch("operator_core.cli._seal_run_log") as seal:
        with pytest.raises(ValueError, match="provider setup failed"):
            await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                             tmp_path / "runs", runner=runner_resource, check_runner=runner_resource)
    assert runner_resource.closed == 1
    seal.assert_not_called()


@pytest.mark.parametrize("cleanup_result", [False, None, 0, 1, "yes"])
@pytest.mark.asyncio
async def test_startup_reports_unconfirmed_runner_cleanup_without_masking_error(
    tmp_path, caplog, cleanup_result
):
    from operator_core.cli import _run_agent

    class Resource:
        closed = 0

        def close(self):
            self.closed += 1
            return cleanup_result

    runner_resource = Resource()
    with patch("operator_core.cli.create_provider", side_effect=ValueError("provider setup failed")):
        with pytest.raises(ValueError, match="provider setup failed"):
            await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                             tmp_path / "runs", runner=runner_resource, check_runner=runner_resource)
    assert runner_resource.closed == 2
    assert "Startup resource cleanup could not be confirmed" in caplog.text


def test_startup_cleanup_continues_if_close_attribute_raises(caplog):
    from operator_core.cli import _close_unstarted_resources

    class Broken:
        @property
        def close(self):
            raise RuntimeError("private cleanup detail")

    class Clean:
        closed = 0

        def close(self):
            self.closed += 1
            return True

    clean = Clean()
    _close_unstarted_resources(Broken(), clean)
    assert clean.closed == 1
    assert "Startup resource cleanup failed: RuntimeError" in caplog.text
    assert "private cleanup detail" not in caplog.text


@pytest.mark.asyncio
async def test_provider_cleanup_failure_does_not_mask_failed_run(tmp_path):
    from operator_core.cli import _run_agent
    from operator_core.engine import ExitCode

    class Provider:
        async def close(self):
            raise RuntimeError("close failed")

    class Engine:
        def __init__(self, **kwargs):
            pass

        async def run(self, task):
            return ExitCode.BUDGET_EXCEEDED

    with patch("operator_core.cli.create_provider", return_value=(Provider(), "model")), \
            patch("operator_core.cli.AgentEngine", Engine), \
            patch("operator_core.cli._seal_run_log") as seal:
        code = await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                                tmp_path / "runs")
    assert code == ExitCode.BUDGET_EXCEEDED.value
    seal.assert_called_once()


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.asyncio
async def test_cancelled_startup_waits_for_resource_cleanup(tmp_path, retry):
    import asyncio
    import threading

    from operator_core.cli import _run_agent

    entered = threading.Event()
    release = threading.Event()

    class Resource:
        closes = 0

        def close(self):
            self.closes += 1
            if retry and self.closes == 1:
                return False
            entered.set()
            assert release.wait(timeout=3)
            return True

    provider = AsyncMock()
    resource = Resource()
    with patch("operator_core.cli.create_provider", return_value=(provider, "model")), \
            patch("operator_core.cli.AgentEngine", side_effect=ValueError("startup failed")), \
            patch("operator_core.cli._seal_run_log") as seal:
        task = asyncio.create_task(_run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                                             tmp_path / "runs", runner=resource))
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    provider.close.assert_awaited_once()
    assert resource.closes == (2 if retry else 1)
    seal.assert_called_once()


@pytest.mark.parametrize("self_cancel", [False, True])
@pytest.mark.asyncio
async def test_provider_close_failure_prevents_success_and_publication(tmp_path, self_cancel):
    import asyncio

    from operator_core.cli import _run_agent
    from operator_core.engine import ExitCode
    from operator_core.provider import CompletionResult, FinishReason, ToolCall

    class Provider:
        close_calls = 0

        async def chat_completion(self, **kwargs):
            return CompletionResult(content=None, finish_reason=FinishReason.TOOL_CALLS, tool_calls=[
                ToolCall(id="finish", name="finish", arguments={"message": "done"},
                         arguments_raw='{"message":"done"}')])

        async def close(self):
            self.close_calls += 1
            if self_cancel:
                raise asyncio.CancelledError
            raise RuntimeError("close failed")

    provider = Provider()
    published = []
    with patch("operator_core.cli.create_provider", return_value=(provider, "model")), \
            patch("operator_core.cli._seal_run_log") as seal:
        code = await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                                tmp_path / "runs", finalize_success=lambda: published.append(True))
    assert code == ExitCode.ERROR.value
    assert published == []
    assert provider.close_calls == 1
    seal.assert_called_once()
    events = [json.loads(line) for line in next((tmp_path / "runs").glob("*/run.jsonl"))
              .read_text(encoding="utf-8").splitlines()]
    end = next(event for event in events if event["event"] == "run_end")
    assert end["stop_reason"] == "error"
    assert "Provider cleanup failed" in end["final_message"]


@pytest.mark.asyncio
async def test_provider_closes_before_success_publication(tmp_path):
    from operator_core.cli import _run_agent
    from operator_core.engine import ExitCode
    from operator_core.provider import CompletionResult, FinishReason, ToolCall

    operations = []

    class Provider:
        async def chat_completion(self, **kwargs):
            return CompletionResult(content=None, finish_reason=FinishReason.TOOL_CALLS, tool_calls=[
                ToolCall(id="finish", name="finish", arguments={"message": "done"},
                         arguments_raw='{"message":"done"}')])

        async def close(self):
            operations.append("close")

    with patch("operator_core.cli.create_provider", return_value=(Provider(), "model")), \
            patch("operator_core.cli._seal_run_log"):
        code = await _run_agent("task", tmp_path, "model", Mode.NORMAL, 10, 60, True,
                                tmp_path / "runs", finalize_success=lambda: operations.append("publish"))
    assert code == ExitCode.SUCCESS.value
    assert operations == ["close", "publish"]


@pytest.mark.asyncio
async def test_cancellation_waits_for_provider_close_before_returning(tmp_path):
    import asyncio

    from operator_core.cli import _run_agent
    from operator_core.provider import CompletionResult, FinishReason, ToolCall

    entered = asyncio.Event()
    release = asyncio.Event()
    published = []

    class Provider:
        close_calls = 0

        async def chat_completion(self, **kwargs):
            return CompletionResult(content=None, finish_reason=FinishReason.TOOL_CALLS, tool_calls=[
                ToolCall(id="finish", name="finish", arguments={"message": "done"},
                         arguments_raw='{"message":"done"}')])

        async def close(self):
            self.close_calls += 1
            entered.set()
            await release.wait()

    provider = Provider()
    with patch("operator_core.cli.create_provider", return_value=(provider, "model")), \
            patch("operator_core.cli._seal_run_log") as seal:
        task = asyncio.create_task(_run_agent(
            "task", tmp_path, "model", Mode.NORMAL, 10, 60, True, tmp_path / "runs",
            finalize_success=lambda: published.append(True)))
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert provider.close_calls == 1
    assert published == []
    seal.assert_called_once()


@pytest.mark.parametrize("extra", [
    ["--docker-allow-root"],
    ["--no-docker-readonly"],
])
def test_contained_rejects_weakened_boundaries(extra):
    result = runner.invoke(app, ["run", "task", "--tier", "contained", "--check", "python -V", *extra])
    assert result.exit_code != 0
    assert "Error:" in result.output


class TestHelpers:
    """Test helper functions."""

    def test_generate_run_id(self):
        """Test run ID generation."""
        run_id = _generate_run_id()
        assert run_id is not None
        assert len(run_id) == 24  # YYYYMMDD_HHMMSS_xxxxxxxx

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

    @pytest.mark.parametrize("yes", [False, True])
    def test_parse_mode_rejects_unknown_values(self, yes):
        with pytest.raises(ValueError):
            _parse_mode("saf", yes)

    def test_parse_mode_case_insensitive(self):
        """Test mode parsing is case insensitive."""
        assert _parse_mode("NORMAL", False) == Mode.NORMAL
        assert _parse_mode("Safe", False) == Mode.SAFE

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
        assert "Run an untrusted coding agent on your project" in unstyle(result.output)

    def test_run_help_shows_options(self):
        """Test that run --help shows all options."""
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0
        output = unstyle(result.output)
        assert "--workspace" in output
        assert "--model" in output
        assert "--mode" in output
        assert "--yes" in output
        assert "--max-steps" in output
        assert "--timeout" in output
        assert "--json" in output
        assert "--continue" not in output  # accepted only to explain that it is unsupported

    def test_yes_help_explains_remaining_approvals(self):
        result = runner.invoke(app, ["run", "--help"], env={"COLUMNS": "140"})
        output = unstyle(result.output)
        assert result.exit_code == 0
        assert "dangerous commands still prompt" in output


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
        """YOLO cannot run without the isolated tier."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = 0
            result = runner.invoke(app, ["run", "test", "--yes"])

            assert result.exit_code == 1
            assert "requires --tier isolated" in result.output
            mock_run.assert_not_called()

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
        """A run cannot pretend to restore a conversation it does not have."""
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            result = runner.invoke(app, ["run", "test", "--continue", "20240101_120000"])
            assert result.exit_code != 0
            assert "--continue is not supported" in result.output
            mock_run.assert_not_called()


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
            assert "No runs found" in unstyle(result.output)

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
            assert "20240101_120000" in unstyle(result.output)

    def test_list_command_does_not_read_hard_linked_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            runs_dir = root / "runs"
            run_dir = runs_dir / "run-id"
            run_dir.mkdir(parents=True)
            outside = root / "outside.json"
            outside.write_text('{"mode":"normal","task":"outside-secret"}', encoding="utf-8")
            try:
                os.link(outside, run_dir / "config.json")
            except OSError as exc:
                pytest.skip(f"Cannot create hard link: {exc}")

            result = runner.invoke(app, ["list", "--runs-dir", str(runs_dir)])

            assert result.exit_code == 0
            assert "outside-secret" not in result.output
            assert "invalid config" in result.output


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

    def test_replay_escapes_model_chosen_control_and_bidi_characters(self, tmp_path):
        run_dir = tmp_path / "20240101_120000"
        run_dir.mkdir()
        hostile = "a\x9b31mred \u202etxt.exe \u2028 \x85"
        (run_dir / "run.jsonl").write_text(
            json.dumps({"event": "tool_call", "path": hostile}, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        result = runner.invoke(app, ["replay", "20240101_120000", "--runs-dir", str(tmp_path)])
        assert result.exit_code == 0
        assert not any(ch in result.output for ch in "\x9b\u202e\u2028\x85")
        assert "\\u202e" in result.output

    def test_replay_rejects_run_id_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            outside = root / "outside"
            outside.mkdir()
            (outside / "run.jsonl").write_text(
                '{"event":"run_start","secret":"outside-secret"}\n', encoding="utf-8"
            )

            result = runner.invoke(app, ["replay", "../outside", "--runs-dir", str(runs_dir)])

            assert result.exit_code == 1
            assert "outside-secret" not in result.output

    def test_replay_refuses_a_hard_linked_log(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            runs_dir = root / "runs"
            run_dir = runs_dir / "run-id"
            run_dir.mkdir(parents=True)
            outside = root / "outside.jsonl"
            outside.write_text(
                '{"event":"run_start","secret":"outside-secret"}\n', encoding="utf-8"
            )
            try:
                os.link(outside, run_dir / "run.jsonl")
            except OSError as exc:
                pytest.skip(f"Cannot create hard link: {exc}")

            result = runner.invoke(app, ["replay", "run-id", "--runs-dir", str(runs_dir)])

            assert result.exit_code == 1
            assert "outside-secret" not in result.output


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
        with patch("operator_core.cli_support.ci_preset.log") as mock_log:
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
        with patch("operator_core.cli_support.ci_preset.log") as mock_log:
            result = apply_ci_preset(opts)

        assert result.runner_type == "docker"
        mock_log.warning.assert_not_called()

    @pytest.mark.parametrize("name", ["Docker", "DOCKER"])
    def test_ci_does_not_warn_for_case_insensitive_docker(self, name):
        opts = RunOptions(ci=True, runner_type=name)
        with patch("operator_core.cli_support.ci_preset.log") as mock_log:
            result = apply_ci_preset(opts)

        assert result.runner_type.lower() == "docker"
        mock_log.warning.assert_not_called()


class TestCIPresetCLI:
    """Test --ci flag integration with CLI."""

    def test_ci_mixed_case_docker_selects_docker_without_warning(self, tmp_path):
        with patch("operator_core.cli_support.ci_preset.log") as mock_log, \
             patch("operator_core.runners.docker.DockerRunner") as docker, \
             patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=0) as run:
            result = runner.invoke(app, ["run", "task", "--ci", "--runner", "Docker",
                                         "--workspace", str(tmp_path)])

        assert result.exit_code == 0, result.output
        docker.assert_called_once()
        assert run.call_args.kwargs["runner"] is docker.return_value
        mock_log.warning.assert_not_called()

    def test_ci_rejects_unknown_mode_before_startup(self, tmp_path):
        with patch("operator_core.cli.NativeRunner") as mock_runner, \
                patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            result = runner.invoke(app, [
                "run", "test", "--ci", "--runner", "native", "--workspace", str(tmp_path),
                "--mode", "sfae",
            ])

        assert result.exit_code == 1
        assert "unknown --mode" in unstyle(result.output)
        mock_runner.assert_not_called()
        mock_run.assert_not_called()

    @pytest.mark.parametrize("args,expected_steps,expected_timeout", [
        (["--max-steps", "50"], 50, CI_TIMEOUT),
        (["--timeout", "600"], CI_MAX_STEPS, 600),
        (["--max-steps", "50", "--timeout", "600"], 50, 600),
    ])
    def test_ci_preserves_explicit_values_equal_to_regular_defaults(
        self, tmp_path, args, expected_steps, expected_timeout
    ):
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=0) as mock_run:
            result = runner.invoke(app, [
                "run", "test", "--ci", "--runner", "native", "--workspace", str(tmp_path), *args,
            ])

        assert result.exit_code == 0, result.output
        assert mock_run.call_args.kwargs["max_steps"] == expected_steps
        assert mock_run.call_args.kwargs["timeout"] == expected_timeout

    @pytest.mark.parametrize("option,value", [
        ("--max-steps", "0"), ("--max-steps", "-1"),
        ("--timeout", "0"), ("--timeout", "-1"),
        ("--timeout", "2147483648"),
    ])
    def test_invalid_run_limits_do_not_start_or_create_workspace(self, tmp_path, option, value):
        workspace = tmp_path / "new-workspace"
        with patch("operator_core.cli.NativeRunner") as mock_runner, \
                patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
            result = runner.invoke(app, [
                "run", "test", "--runner", "native", "--workspace", str(workspace), option, value,
            ])

        assert result.exit_code != 0
        assert option in unstyle(result.output)
        assert not workspace.exists()
        mock_runner.assert_not_called()
        mock_run.assert_not_called()

    @pytest.mark.parametrize("timeout", ["1", "2147483647"])
    def test_timeout_accepts_boundary_values(self, tmp_path, timeout):
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=0) as mock_run:
            result = runner.invoke(app, [
                "run", "test", "--runner", "native", "--workspace", str(tmp_path),
                "--max-steps", "1", "--timeout", timeout,
            ])

        assert result.exit_code == 0, result.output
        assert mock_run.call_args.kwargs["max_steps"] == 1
        assert mock_run.call_args.kwargs["timeout"] == int(timeout)

    def test_ci_flag_in_help(self):
        """--ci flag appears in run help output."""
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0
        assert "--ci" in unstyle(result.output)

    def test_ci_rejects_yes_via_cli(self):
        """--ci --yes exits with error via CLI."""
        result = runner.invoke(app, ["run", "test", "--ci", "--yes"])
        assert result.exit_code == 1
        assert "contradictory" in unstyle(result.output)

    def test_ci_rejects_yolo_via_cli(self):
        """--ci --mode yolo exits with error via CLI."""
        result = runner.invoke(app, ["run", "test", "--ci", "--mode", "yolo"])
        assert result.exit_code == 1
        assert "contradictory" in unstyle(result.output)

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
        combined = unstyle(result.output)
        assert "docker" in combined.lower() or "Docker" in combined


class TestConfigCommand:
    """Test config command."""

    def test_config_command(self):
        """Test config command shows configuration."""
        result = runner.invoke(app, ["config"])
        assert result.exit_code == 0
        output = unstyle(result.output)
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

        root = Path(__file__).resolve().parents[2]
        with open(root / "pyproject.toml", "rb") as f:
            assert tomllib.load(f)["project"]["version"] == PACKAGE_VERSION
        assert operator_core.__version__ == PACKAGE_VERSION


class TestDoctorGlyphs:
    def test_unicode_console_gets_real_glyphs(self):
        from operator_core.cli_support.formatting import _status_glyphs

        assert _status_glyphs("utf-8") == ("\u2713", "\u2717", "\u25cb")

    def test_legacy_console_gets_ascii(self):
        from operator_core.cli_support.formatting import _status_glyphs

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
        (run_dir,) = (path for path in (tmp_path / ".runs").iterdir() if path.is_dir())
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

    def test_yolo_with_yes_requires_isolated(self, tmp_path):
        with patch("operator_core.cli._run_agent", new_callable=AsyncMock, return_value=0) as m:
            result = runner.invoke(app, ["run", "x", "--workspace", str(tmp_path),
                                         "--mode", "yolo", "--yes"])
        assert result.exit_code == 1
        m.assert_not_called()


def test_dry_run_flag_removed(tmp_path):
    """--dry-run used to be accepted and ignored (mutations still ran). It must error."""
    with patch("operator_core.cli._run_agent", new_callable=AsyncMock) as mock_run:
        result = runner.invoke(app, ["run", "x", "--workspace", str(tmp_path), "--dry-run"])
    assert result.exit_code != 0
    mock_run.assert_not_called()
