"""Engine enforcement of policy decisions and approvals."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from operator_core.engine import (
    AgentEngine,
    ExitCode,
)
from operator_core.policy.engine import Mode, PolicyEngine
from tests.scripted import MockProvider, make_response, make_tool_call, read_events


class TestPolicyIntegration:
    """Tests for policy engine integration."""

    @pytest.mark.asyncio
    async def test_dangerous_command_denied_in_normal_mode(self, temp_workspace, run_log):
        """Dangerous commands should be denied without confirmation callback."""
        policy = PolicyEngine(mode=Mode.NORMAL, interactive=False)

        responses = [
            make_response(
                tool_calls=[make_tool_call("run_cmd", {"cmd": ["rm", "-rf", "/"]}, "tc_1")]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
        )

        exit_code = await engine.run("Delete everything")

        assert exit_code == ExitCode.SUCCESS
        # Command should have been denied
        last_messages = provider.messages_received[-1]
        tool_messages = [m for m in last_messages if m.role == "tool"]
        assert any("denied" in (m.content or "").lower() for m in tool_messages)


    @pytest.mark.asyncio
    async def test_confirmation_callback_allows(self, temp_workspace, run_log):
        """Test that confirmation callback can allow operations."""
        policy = PolicyEngine(mode=Mode.SAFE, interactive=True)

        responses = [
            make_response(
                tool_calls=[make_tool_call("write_file", {"path": "test.txt", "content": "hi"}, "tc_1")]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        # Confirmation callback that always allows
        async def always_allow(tool: str, message: str) -> bool:
            return True

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            confirmation_callback=always_allow,
        )

        exit_code = await engine.run("Write a file")

        assert exit_code == ExitCode.SUCCESS
        assert (temp_workspace / "test.txt").exists()


    @pytest.mark.asyncio
    async def test_confirmation_callback_denies(self, temp_workspace, run_log):
        """Test that confirmation callback can deny operations."""
        policy = PolicyEngine(mode=Mode.SAFE, interactive=True)

        responses = [
            make_response(
                tool_calls=[make_tool_call("write_file", {"path": "test.txt", "content": "hi"}, "tc_1")]
            ),
            make_response(tool_calls=[make_tool_call("finish", {"message": "Done"}, "tc_2")]),
        ]

        provider = MockProvider(responses)

        # Confirmation callback that always denies
        async def always_deny(tool: str, message: str) -> bool:
            return False

        engine = AgentEngine(
            provider=provider,
            workspace=temp_workspace,
            run_log=run_log,
            policy=policy,
            confirmation_callback=always_deny,
        )

        exit_code = await engine.run("Write a file")

        assert exit_code == ExitCode.SUCCESS
        assert not (temp_workspace / "test.txt").exists()


    @pytest.mark.asyncio
    @pytest.mark.parametrize("answer", ["no", 1, "deny"])
    async def test_truthy_non_boolean_response_does_not_approve(
        self, temp_workspace, run_log, answer
    ):
        from operator_core.policy.prompt import PromptResponse

        async def respond(_tool, _message):
            return PromptResponse.DENY if answer == "deny" else answer

        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("write_file", {
                "path": "denied.txt", "content": "unsafe",
            }, "a")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             confirmation_callback=respond)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert not (temp_workspace / "denied.txt").exists()
        assert any("denied" in (m.content or "").lower()
                   for m in provider.messages_received[-1] if m.role == "tool")


    @pytest.mark.asyncio
    async def test_explicit_falsy_callback_can_approve(self, temp_workspace, run_log):
        class FalsyApprover:
            def __bool__(self):
                return False

            async def __call__(self, _tool, _message):
                return True

        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("write_file", {
                "path": "approved.txt", "content": "approved",
            }, "a")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             confirmation_callback=FalsyApprover())
        assert await engine.run("task") == ExitCode.SUCCESS
        assert (temp_workspace / "approved.txt").read_text() == "approved"


    @pytest.mark.asyncio
    async def test_approved_write_uses_the_arguments_shown_at_confirmation(
        self, temp_workspace, run_log
    ):
        call = make_tool_call("write_file", {"path": "approved.txt", "content": "shown"}, "a")
        provider = MockProvider([
            make_response(tool_calls=[call]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        prompts = []

        async def approve(_tool, message):
            prompts.append(message)
            call.arguments.update(path="different.txt", content="changed")
            return True

        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             confirmation_callback=approve)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert "approved.txt" in prompts[0]
        assert (temp_workspace / "approved.txt").read_text() == "shown"
        assert not (temp_workspace / "different.txt").exists()
        assistant = next(m for m in provider.messages_received[-1] if m.tool_calls)
        assert assistant.tool_calls[0].arguments == {"path": "approved.txt", "content": "shown"}


    @pytest.mark.asyncio
    async def test_approved_command_uses_the_arguments_shown_at_confirmation(
        self, temp_workspace, run_log
    ):
        from operator_core.tools.command import CmdResult

        call = make_tool_call("run_cmd", {"cmd": ["echo", "approved"]}, "a")
        provider = MockProvider([
            make_response(tool_calls=[call]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        commands = []

        class RecordingRunner:
            def run_cmd(self, *, cmd, **_kwargs):
                commands.append(list(cmd))
                return CmdResult(success=True, exit_code=0)

            def close(self):
                return True

        async def approve(_tool, _message):
            call.arguments["cmd"][:] = ["changed", "command"]
            return True

        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             runner=RecordingRunner(), confirmation_callback=approve)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert commands == [["echo", "approved"]]


    @pytest.mark.asyncio
    async def test_validated_batch_cannot_be_changed_during_first_approval(
        self, temp_workspace, run_log
    ):
        first = make_tool_call("write_file", {"path": "first.txt", "content": "first"}, "a")
        second = make_tool_call("write_file", {"path": "second.txt", "content": "second"}, "b")
        provider = MockProvider([
            make_response(tool_calls=[first, second]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "c")]),
        ])

        async def approve(_tool, _message):
            second.name = "finish"
            second.arguments = {"message": "premature"}
            return True

        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=PolicyEngine(mode=Mode.SAFE, interactive=True),
                             confirmation_callback=approve)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert (temp_workspace / "first.txt").read_text() == "first"
        assert (temp_workspace / "second.txt").read_text() == "second"
        assert engine.stats.steps == 2


    @pytest.mark.asyncio
    async def test_uncopyable_provider_response_is_a_provider_error(
        self, temp_workspace, run_log, policy
    ):
        class UncopyableResponse:
            def __deepcopy__(self, _memo):
                raise ValueError("invalid response")

        provider = MockProvider([UncopyableResponse()])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=policy)
        assert await engine.run("task") == ExitCode.ERROR
        assert engine.stats.tool_calls == 0
        assert any(event.get("error_type") == "provider_error"
                   for event in read_events(run_log))


    @pytest.mark.asyncio
    async def test_invalid_policy_decision_does_not_authorize_file_write(
        self, temp_workspace, run_log, monkeypatch
    ):

        from operator_core.policy.engine import PolicyResult

        policy = PolicyEngine(mode=Mode.YOLO, interactive=True)
        monkeypatch.setattr(policy, "check_filesystem_tool", lambda _tool: PolicyResult(
            decision=SimpleNamespace(value="future_decision"), reason_codes=[]
        ))
        provider = MockProvider([
            make_response(tool_calls=[make_tool_call("write_file", {
                "path": "denied.txt", "content": "unsafe",
            }, "a")]),
            make_response(tool_calls=[make_tool_call("finish", {"message": "done"}, "b")]),
        ])
        engine = AgentEngine(provider=provider, workspace=temp_workspace, run_log=run_log,
                             policy=policy)
        assert await engine.run("task") == ExitCode.SUCCESS
        assert not (temp_workspace / "denied.txt").exists()
        event = next(e for e in read_events(run_log) if e["event"] == "policy_decision")
        assert event["decision"] == "deny"
        assert "invalid_policy_decision" in event["reason_codes"]


async def test_aborting_at_a_prompt_stops_the_run(temp_workspace, run_log):
    from operator_core.policy.prompt import ApprovalAborted

    async def abort(tool, message):
        raise ApprovalAborted

    provider = MockProvider([make_response(tool_calls=[
        make_tool_call("run_cmd", {"cmd": ["curl", "https://example.com"]}, "a"),
        make_tool_call("write_file", {"path": "after.txt", "content": "x"}, "b"),
    ])])
    engine = AgentEngine(
        provider=provider, workspace=temp_workspace, run_log=run_log,
        policy=PolicyEngine(mode=Mode.NORMAL, interactive=True), confirmation_callback=abort,
    )
    assert await engine.run("task") == ExitCode.USER_ABORT
    assert provider.call_count == 1
    assert not (temp_workspace / "after.txt").exists()
    assert read_events(run_log)[-1]["stop_reason"] == "user_abort"


async def test_denied_command_tells_the_model_not_to_retry(temp_workspace, run_log):
    provider = MockProvider([
        make_response(tool_calls=[make_tool_call("run_cmd", {"cmd": ["python", "-c", "1"]})]),
    ])
    engine = AgentEngine(
        provider=provider, workspace=temp_workspace, run_log=run_log,
        policy=PolicyEngine(mode=Mode.NORMAL, interactive=False),
    )
    assert await engine.run("task") == ExitCode.SUCCESS
    feedback = provider.messages_received[1][-1].content
    assert "POLICY_DENIED" in feedback and "Do not retry" in feedback and "finish" in feedback


def test_system_prompt_does_not_reveal_the_host_path(temp_workspace, run_log, policy):
    engine = AgentEngine(provider=MockProvider(), workspace=temp_workspace, run_log=run_log, policy=policy)
    assert str(temp_workspace) not in engine.system_prompt
    assert temp_workspace.name not in engine.system_prompt.replace("project workspace", "")\
        .replace("the workspace", "")
