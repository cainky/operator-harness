"""Tests for policy engine with mode matrix."""

import pytest

from operator_core.policy import (
    USER_NOT_AVAILABLE,
    Mode,
    PolicyDecision,
    PolicyEngine,
    PolicyResult,
)


class TestFilesystemReadOperations:
    """Tests for read-only filesystem operations (always allowed)."""

    def test_read_file_always_allowed_in_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_filesystem_tool("read_file")
        assert result.decision == PolicyDecision.ALLOW
        assert "filesystem_read_only:read_file" in result.reason_codes

    def test_read_file_always_allowed_in_safe(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_filesystem_tool("read_file")
        assert result.decision == PolicyDecision.ALLOW

    def test_read_file_always_allowed_in_yolo(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_filesystem_tool("read_file")
        assert result.decision == PolicyDecision.ALLOW

    def test_list_dir_always_allowed(self):
        for mode in Mode:
            engine = PolicyEngine(mode)
            result = engine.check_filesystem_tool("list_dir")
            assert result.decision == PolicyDecision.ALLOW


class TestFilesystemWriteOperations:
    """Tests for write operations (write_file, apply_patch)."""

    def test_write_file_allowed_in_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_filesystem_tool("write_file")
        assert result.decision == PolicyDecision.ALLOW

    def test_write_file_allowed_in_yolo(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_filesystem_tool("write_file")
        assert result.decision == PolicyDecision.ALLOW

    def test_write_file_prompts_in_safe_mode(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_filesystem_tool("write_file")
        assert result.decision == PolicyDecision.PROMPT
        assert "safe_mode_mutation:write_file" in result.reason_codes
        assert result.prompt_message is not None

    def test_apply_patch_prompts_in_safe_mode(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_filesystem_tool("apply_patch")
        assert result.decision == PolicyDecision.PROMPT

    def test_apply_patch_allowed_in_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_filesystem_tool("apply_patch")
        assert result.decision == PolicyDecision.ALLOW


class TestFilesystemDeleteOperations:
    """Tests for delete operations."""

    def test_delete_file_prompts_in_normal_mode(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_filesystem_tool("delete_file")
        assert result.decision == PolicyDecision.PROMPT
        assert "delete_requires_confirmation:delete_file" in result.reason_codes

    def test_delete_file_prompts_in_safe_mode(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_filesystem_tool("delete_file")
        assert result.decision == PolicyDecision.PROMPT

    def test_delete_file_allowed_in_yolo_mode(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_filesystem_tool("delete_file")
        assert result.decision == PolicyDecision.ALLOW
        assert "yolo_mode_delete_allowed" in result.reason_codes


class TestAllowlistedCommands:
    """Tests for allowlisted commands through the mode matrix."""

    def test_allowlisted_command_allowed_in_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["python", "script.py"])
        assert result.decision == PolicyDecision.ALLOW

    def test_allowlisted_command_allowed_in_yolo(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_command(["pytest", "tests/"])
        assert result.decision == PolicyDecision.ALLOW

    def test_allowlisted_command_prompts_in_safe_mode(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_command(["python", "script.py"])
        assert result.decision == PolicyDecision.PROMPT
        assert result.prompt_message is not None

    def test_git_status_allowed_in_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["git", "status"])
        assert result.decision == PolicyDecision.ALLOW


class TestUnknownCommands:
    """Tests for unknown commands through the mode matrix."""

    def test_unknown_command_prompts_in_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["someunknowncommand", "--flag"])
        assert result.decision == PolicyDecision.PROMPT
        assert result.prompt_message is not None

    def test_unknown_command_prompts_in_safe(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_command(["customtool"])
        assert result.decision == PolicyDecision.PROMPT

    def test_unknown_command_allowed_in_yolo(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_command(["anycommand", "arg1"])
        assert result.decision == PolicyDecision.ALLOW

    def test_ls_prompts_in_normal_mode(self):
        """ls is not allowlisted, so it prompts in normal mode."""
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["ls", "-la"])
        assert result.decision == PolicyDecision.PROMPT


class TestDangerousCommands:
    """Tests for dangerous commands (always prompt, even YOLO)."""

    def test_dangerous_command_prompts_even_in_yolo(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_command(["rm", "-rf", "/"])
        assert result.decision == PolicyDecision.PROMPT
        assert "rm_recursive" in " ".join(result.reason_codes)

    def test_dangerous_command_prompts_in_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["git", "push", "--force"])
        assert result.decision == PolicyDecision.PROMPT

    def test_dangerous_command_prompts_in_safe(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_command(["curl", "https://example.com"])
        assert result.decision == PolicyDecision.PROMPT

    def test_git_reset_hard_prompts_in_all_modes(self):
        for mode in Mode:
            engine = PolicyEngine(mode)
            result = engine.check_command(["git", "reset", "--hard", "HEAD~1"])
            assert result.decision == PolicyDecision.PROMPT, f"Failed for mode {mode}"


class TestHardDenyCommands:
    """Tests for hard-deny commands (always blocked)."""

    def test_hard_deny_always_blocked(self):
        for mode in Mode:
            engine = PolicyEngine(mode)
            result = engine.check_command(["sudo", "apt", "install"])
            assert result.decision == PolicyDecision.HARD_DENY, f"Failed for mode {mode}"

    def test_format_command_hard_denied(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_command(["format", "C:"])
        assert result.decision == PolicyDecision.HARD_DENY

    def test_diskpart_hard_denied(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["diskpart"])
        assert result.decision == PolicyDecision.HARD_DENY

    def test_dd_hard_denied_even_in_yolo(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_command(["dd", "if=/dev/zero", "of=/dev/sda"])
        assert result.decision == PolicyDecision.HARD_DENY

    def test_hard_deny_has_no_prompt_message(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["sudo", "rm", "-rf", "/"])
        assert result.decision == PolicyDecision.HARD_DENY
        assert result.prompt_message is None


class TestNonInteractiveBehavior:
    """Tests for non-interactive session behavior."""

    def test_non_interactive_returns_user_not_available(self):
        engine = PolicyEngine(Mode.NORMAL, interactive=False)
        result = engine.check_command(["someunknowncommand"])
        assert result.decision == PolicyDecision.DENY
        assert USER_NOT_AVAILABLE in result.reason_codes

    def test_non_interactive_denies_dangerous_commands(self):
        engine = PolicyEngine(Mode.YOLO, interactive=False)
        result = engine.check_command(["rm", "-rf", "directory/"])
        assert result.decision == PolicyDecision.DENY
        assert USER_NOT_AVAILABLE in result.reason_codes

    def test_non_interactive_still_allows_safe_commands(self):
        engine = PolicyEngine(Mode.NORMAL, interactive=False)
        result = engine.check_command(["python", "script.py"])
        assert result.decision == PolicyDecision.ALLOW

    def test_non_interactive_hard_deny_still_blocks(self):
        engine = PolicyEngine(Mode.YOLO, interactive=False)
        result = engine.check_command(["sudo", "command"])
        assert result.decision == PolicyDecision.HARD_DENY
        # USER_NOT_AVAILABLE should NOT be in reason_codes for hard deny
        assert USER_NOT_AVAILABLE not in result.reason_codes

    def test_non_interactive_safe_mode_denies_writes(self):
        engine = PolicyEngine(Mode.SAFE, interactive=False)
        result = engine.check_filesystem_tool("write_file")
        assert result.decision == PolicyDecision.DENY
        assert USER_NOT_AVAILABLE in result.reason_codes

    def test_non_interactive_safe_mode_allows_reads(self):
        engine = PolicyEngine(Mode.SAFE, interactive=False)
        result = engine.check_filesystem_tool("read_file")
        assert result.decision == PolicyDecision.ALLOW

    def test_non_interactive_normal_mode_denies_delete(self):
        engine = PolicyEngine(Mode.NORMAL, interactive=False)
        result = engine.check_filesystem_tool("delete_file")
        assert result.decision == PolicyDecision.DENY
        assert USER_NOT_AVAILABLE in result.reason_codes


class TestModeInReasonCodes:
    """Tests that mode is included in reason codes for commands."""

    def test_mode_in_reason_codes_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["python", "test.py"])
        assert "mode:normal" in result.reason_codes

    def test_mode_in_reason_codes_safe(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_command(["python", "test.py"])
        assert "mode:safe" in result.reason_codes

    def test_mode_in_reason_codes_yolo(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_command(["python", "test.py"])
        assert "mode:yolo" in result.reason_codes


class TestEmptyCommand:
    """Tests for empty command handling."""

    def test_empty_command_denied(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command([])
        assert result.decision == PolicyDecision.DENY
        assert "empty_command" in result.reason_codes


class TestPolicyResultStructure:
    """Tests for PolicyResult data structure."""

    def test_policy_result_has_decision(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["python", "test.py"])
        assert isinstance(result, PolicyResult)
        assert isinstance(result.decision, PolicyDecision)

    def test_policy_result_has_reason_codes(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["python", "test.py"])
        assert isinstance(result.reason_codes, list)
        assert len(result.reason_codes) > 0

    def test_prompt_decision_has_message(self):
        engine = PolicyEngine(Mode.SAFE)
        result = engine.check_command(["python", "test.py"])
        assert result.decision == PolicyDecision.PROMPT
        assert result.prompt_message is not None
        assert isinstance(result.prompt_message, str)

    def test_allow_decision_has_no_message(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["python", "test.py"])
        assert result.decision == PolicyDecision.ALLOW
        assert result.prompt_message is None


class TestModeMatrixComprehensive:
    """Comprehensive tests verifying the full mode matrix."""

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.ALLOW),
            (Mode.NORMAL, PolicyDecision.ALLOW),
            (Mode.SAFE, PolicyDecision.ALLOW),
        ],
    )
    def test_list_dir_matrix(self, mode, expected):
        engine = PolicyEngine(mode)
        result = engine.check_filesystem_tool("list_dir")
        assert result.decision == expected

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.ALLOW),
            (Mode.NORMAL, PolicyDecision.ALLOW),
            (Mode.SAFE, PolicyDecision.ALLOW),
        ],
    )
    def test_read_file_matrix(self, mode, expected):
        engine = PolicyEngine(mode)
        result = engine.check_filesystem_tool("read_file")
        assert result.decision == expected

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.ALLOW),
            (Mode.NORMAL, PolicyDecision.ALLOW),
            (Mode.SAFE, PolicyDecision.PROMPT),
        ],
    )
    def test_write_file_matrix(self, mode, expected):
        engine = PolicyEngine(mode)
        result = engine.check_filesystem_tool("write_file")
        assert result.decision == expected

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.ALLOW),
            (Mode.NORMAL, PolicyDecision.ALLOW),
            (Mode.SAFE, PolicyDecision.PROMPT),
        ],
    )
    def test_apply_patch_matrix(self, mode, expected):
        engine = PolicyEngine(mode)
        result = engine.check_filesystem_tool("apply_patch")
        assert result.decision == expected

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.ALLOW),
            (Mode.NORMAL, PolicyDecision.PROMPT),
            (Mode.SAFE, PolicyDecision.PROMPT),
        ],
    )
    def test_delete_file_matrix(self, mode, expected):
        engine = PolicyEngine(mode)
        result = engine.check_filesystem_tool("delete_file")
        assert result.decision == expected

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.ALLOW),
            (Mode.NORMAL, PolicyDecision.ALLOW),
            (Mode.SAFE, PolicyDecision.PROMPT),
        ],
    )
    def test_run_cmd_allowlisted_matrix(self, mode, expected):
        """Test allowlisted command (python) across modes."""
        engine = PolicyEngine(mode)
        result = engine.check_command(["python", "test.py"])
        assert result.decision == expected

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.ALLOW),
            (Mode.NORMAL, PolicyDecision.PROMPT),
            (Mode.SAFE, PolicyDecision.PROMPT),
        ],
    )
    def test_run_cmd_unknown_matrix(self, mode, expected):
        """Test unknown command across modes."""
        engine = PolicyEngine(mode)
        result = engine.check_command(["unknowncmd", "arg"])
        assert result.decision == expected

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.PROMPT),
            (Mode.NORMAL, PolicyDecision.PROMPT),
            (Mode.SAFE, PolicyDecision.PROMPT),
        ],
    )
    def test_run_cmd_dangerous_matrix(self, mode, expected):
        """Test dangerous command (curl) across modes."""
        engine = PolicyEngine(mode)
        result = engine.check_command(["curl", "https://example.com"])
        assert result.decision == expected

    @pytest.mark.parametrize(
        "mode,expected",
        [
            (Mode.YOLO, PolicyDecision.HARD_DENY),
            (Mode.NORMAL, PolicyDecision.HARD_DENY),
            (Mode.SAFE, PolicyDecision.HARD_DENY),
        ],
    )
    def test_run_cmd_hard_deny_matrix(self, mode, expected):
        """Test hard-deny command (sudo) across modes."""
        engine = PolicyEngine(mode)
        result = engine.check_command(["sudo", "command"])
        assert result.decision == expected
