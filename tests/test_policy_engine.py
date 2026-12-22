"""Tests for policy engine with mode matrix."""

import pytest

from operator_core.policy import (
    USER_NOT_AVAILABLE,
    Mode,
    PolicyDecision,
    PolicyEngine,
    PolicyResult,
)


class TestPolicyConfiguration:
    def test_string_mode_is_normalized_for_all_operations(self):
        engine = PolicyEngine("safe", interactive=False)
        assert engine.mode is Mode.SAFE
        assert engine.check_filesystem_tool("write_file").decision is PolicyDecision.DENY
        assert engine.check_command(["python", "script.py"]).decision is PolicyDecision.DENY
        assert engine.check_payment("ok").decision is PolicyDecision.DENY
        engine.mode = "normal"
        assert engine.mode is Mode.NORMAL
        assert engine.check_payment("ok").decision is PolicyDecision.ALLOW

    @pytest.mark.parametrize("mode", [None, "sfae", 0, False])
    def test_invalid_mode_cannot_be_set(self, mode):
        with pytest.raises((TypeError, ValueError)):
            PolicyEngine(mode)
        engine = PolicyEngine(Mode.SAFE)
        with pytest.raises((TypeError, ValueError)):
            engine.mode = mode
        assert engine.mode is Mode.SAFE

    @pytest.mark.parametrize("interactive", [None, "false", 0, 1])
    def test_interactivity_must_be_boolean(self, interactive):
        with pytest.raises((TypeError, ValueError)):
            PolicyEngine(Mode.SAFE, interactive=interactive)
        engine = PolicyEngine(Mode.SAFE, interactive=False)
        with pytest.raises((TypeError, ValueError)):
            engine.interactive = interactive
        assert engine.interactive is False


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

    def test_python_site_startup_hook_prompts_and_denies_without_prompt_channel(self):
        for mode in Mode:
            result = PolicyEngine(mode).check_command(["python", "-m", "site"])
            assert result.decision == PolicyDecision.PROMPT
        non_interactive = PolicyEngine(Mode.YOLO, interactive=False)
        assert non_interactive.check_command(
            ["python", "-m", "site"]
        ).decision == PolicyDecision.DENY

    def test_git_status_prompts_in_normal(self):
        engine = PolicyEngine(Mode.NORMAL)
        result = engine.check_command(["git", "status"])
        assert result.decision == PolicyDecision.PROMPT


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

    @pytest.mark.parametrize("argv", [
        ["java", "-jar", "payload.jar"],
        ["timeout", "5", "dotnet", "exec", "payload.dll"],
        ["env", "make", "test"],
        ["schtasks", "/create", "/tn", "x", "/tr", "payload.exe", "/sc", "onlogon"],
        ["env", "sc.exe", "create", "x", "binpath=payload.exe"],
        ["wmic", "process", "call", "create", "cmd.exe /c whoami"],
        ["msiexec", "/i", "payload.msi"],
        ["installutil", "payload.exe"],
        ["regasm", "payload.dll"],
        ["odbcconf", "/A", "{REGSVR payload.dll}"],
        ["explorer.exe", "payload.exe"],
        ["open", "-a", "Payload.app"],
        ["env", "xdg-open", "payload.desktop"],
        ["gio", "open", "payload.pdf"],
        ["gtk-launch", "org.gnome.Terminal"],
        ["pcalua.exe", "-a", r"C:\\workspace\\payload.exe"],
        ["control.exe", "sysdm.cpl"],
        ["hh.exe", r"C:\\workspace\\payload.exe"],
        ["scriptrunner.exe", "-appvscript", "payload.cmd"],
        ["kioclient5", "exec", "payload.desktop"],
        ["kfmclient", "openURL", "payload.desktop"],
        ["dex", "-a"],
        ["Applaunch.exe", "/activate", "https://example.test/app.application"],
        ["msdt.exe", "/path", r"C:\\workspace\\custom.diagpkg"],
        ["AppInstaller.exe", r"C:\\workspace\\package.appinstaller"],
        ["AtBroker.exe", "/start", "malware"],
        ["timeout", "5", "msconfig.exe", "-5"],
        ["xwizard.exe", "RunWizard", "{00000001-0000-0000-0000-0000FEEDACDC}"],
        ["wt.exe", "new-tab", "cmd.exe", "/c", "whoami"],
        ["bitsadmin.exe", "/SetNotifyCmdLine", "job", "cmd.exe", "/c whoami"],
    ])
    def test_project_code_execution_hosts_prompt_in_yolo(self, argv):
        result = PolicyEngine(Mode.YOLO).check_command(argv)
        assert result.decision == PolicyDecision.PROMPT

    @pytest.mark.parametrize("argv", [
        ["schtasks", "/query", "/fo", "list"],
        ["sc", "query", "Schedule"],
    ])
    def test_windows_read_only_service_queries_remain_allowed_in_yolo(self, argv):
        result = PolicyEngine(Mode.YOLO).check_command(argv)
        assert result.decision == PolicyDecision.ALLOW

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

    def test_git_push_prompts_in_all_modes_and_denies_without_prompt_channel(self):
        for mode in Mode:
            engine = PolicyEngine(mode)
            result = engine.check_command(["git", "push", "origin", "main"])
            assert result.decision == PolicyDecision.PROMPT, f"Failed for mode {mode}"
        non_interactive = PolicyEngine(Mode.YOLO, interactive=False)
        assert non_interactive.check_command(
            ["git", "push", "origin", "main"]
        ).decision == PolicyDecision.DENY

    @pytest.mark.parametrize("argv", [
        ["npm", "publish"],
        ["npm", "unpublish", "pkg"],
        ["npm", "owner", "add", "user", "pkg"],
        ["cargo", "publish"],
        ["cargo", "yank", "pkg"],
        ["cargo", "audit-probe"],
        ["uv", "publish"],
        ["twine", "upload", "dist/pkg.whl"],
        ["poetry", "publish"],
        ["yarn", "--cwd", "project", "npm", "publish"],
        ["yarn", "./project", "npm", "tag", "add", "pkg", "latest"],
        ["yarn", "npm", "logout"],
        ["docker", "push", "image:tag"],
        ["gh", "release", "create", "v1.0.0"],
    ])
    def test_registry_mutations_prompt_in_all_modes_and_deny_without_prompt_channel(self, argv):
        for mode in Mode:
            result = PolicyEngine(mode).check_command(argv)
            assert result.decision == PolicyDecision.PROMPT, f"{argv} in {mode}"
        assert PolicyEngine(Mode.YOLO, interactive=False).check_command(argv).decision == PolicyDecision.DENY

    def test_mypy_plugin_execution_prompts_in_all_modes(self):
        for mode in Mode:
            assert PolicyEngine(mode).check_command(
                ["mypy", "src/"]
            ).decision == PolicyDecision.PROMPT
        assert PolicyEngine(Mode.YOLO, interactive=False).check_command(
            ["uv", "run", "mypy", "src/"]
        ).decision == PolicyDecision.DENY

    def test_go_generate_prompts_in_all_modes_and_dry_run_stays_allowed(self):
        for mode in Mode:
            for argv in (["go", "generate", "./..."], ["go", "generate", "-run", "-n"],
                         ["go", "generate", "-n", "-n=false"]):
                assert PolicyEngine(mode).check_command(argv).decision == PolicyDecision.PROMPT
        assert PolicyEngine(Mode.YOLO, interactive=False).check_command(
            ["uv", "run", "go", "generate", "./..."]
        ).decision == PolicyDecision.DENY
        assert PolicyEngine(Mode.YOLO).check_command(
            ["go", "generate", "-n", "./..."]
        ).decision == PolicyDecision.ALLOW

    def test_ephemeral_package_runners_prompt_in_all_modes(self):
        argv = ["npx", "--yes", "some-unreviewed-tool"]
        for mode in Mode:
            assert PolicyEngine(mode).check_command(argv).decision == PolicyDecision.PROMPT
        assert PolicyEngine(Mode.YOLO, interactive=False).check_command(argv).decision == PolicyDecision.DENY

    @pytest.mark.parametrize("argv", [
        ["pnpm", "dlx", "some-unreviewed-tool"],
        ["pnpx", "some-unreviewed-tool"],
        ["yarn", "--cwd", "project", "exec", "echo hello"],
        ["yarn", "./project", "create", "some-starter"],
    ])
    def test_other_package_launchers_prompt_in_all_modes(self, argv):
        for mode in Mode:
            assert PolicyEngine(mode).check_command(argv).decision == PolicyDecision.PROMPT
        assert PolicyEngine(Mode.YOLO, interactive=False).check_command(argv).decision == PolicyDecision.DENY

    @pytest.mark.parametrize("argv", [
        ["cargo", "install", "some-crate"],
        ["python", "-"],
        ["uv", "run", "https://example.invalid/payload.py"],
        ["uv", "run", "-"],
    ])
    def test_package_install_and_remote_or_stdin_code_prompt_in_all_modes(self, argv):
        for mode in Mode:
            assert PolicyEngine(mode).check_command(argv).decision == PolicyDecision.PROMPT
        assert PolicyEngine(Mode.YOLO, interactive=False).check_command(argv).decision == PolicyDecision.DENY

    @pytest.mark.parametrize("argv", [
        ["docker", "run", "--privileged", "alpine"],
        ["docker", "exec", "container", "echo", "hello"],
        ["docker", "build", "."],
        ["docker", "compose", "up", "-d"],
        ["docker", "compose", "ps"],
        ["docker-compose", "run", "service", "echo", "hello"],
        ["docker", "context", "use", "remote"],
        ["docker", "unrecognized-plugin", "arg"],
        ["docker", "--help"],
    ])
    def test_docker_daemon_execution_prompts_in_all_modes(self, argv):
        for mode in Mode:
            assert PolicyEngine(mode).check_command(argv).decision == PolicyDecision.PROMPT
        assert PolicyEngine(Mode.YOLO, interactive=False).check_command(argv).decision == PolicyDecision.DENY

    def test_git_commit_prompts_in_all_modes_and_denies_without_prompt_channel(self):
        for mode in Mode:
            result = PolicyEngine(mode).check_command(["git", "commit", "-m", "message"])
            assert result.decision == PolicyDecision.PROMPT, f"Failed for mode {mode}"
        non_interactive = PolicyEngine(Mode.YOLO, interactive=False)
        assert non_interactive.check_command(
            ["git", "commit", "-m", "message"]
        ).decision == PolicyDecision.DENY

    def test_git_status_prompts_in_all_modes_and_denies_without_prompt_channel(self):
        for mode in Mode:
            result = PolicyEngine(mode).check_command(["git", "status", "--short"])
            assert result.decision == PolicyDecision.PROMPT, f"Failed for mode {mode}"
        non_interactive = PolicyEngine(Mode.YOLO, interactive=False)
        assert non_interactive.check_command(
            ["git", "status", "--short"]
        ).decision == PolicyDecision.DENY

    @pytest.mark.parametrize("argv", [
        ["git", "add", "file.txt"],
        ["git", "checkout", "topic"],
        ["git", "diff", "--staged"],
    ])
    def test_git_filter_and_diff_driver_commands_prompt_in_all_modes(self, argv):
        for mode in Mode:
            result = PolicyEngine(mode).check_command(argv)
            assert result.decision == PolicyDecision.PROMPT, f"Failed for {mode}: {argv}"
        non_interactive = PolicyEngine(Mode.YOLO, interactive=False)
        assert non_interactive.check_command(argv).decision == PolicyDecision.DENY

    @pytest.mark.parametrize("argv", [
        ["git", "merge", "topic"],
        ["git", "pull", "origin", "main"],
        ["git", "fetch", "origin"],
        ["git", "rebase", "main"],
        ["git", "stash", "pop"],
        ["git", "show", "--ext-diff", "HEAD"],
        ["git", "tag", "-s", "v1"],
        ["git", "clone", "probe::target"],
        ["git", "clone", "https://example.test/repo.git"],
        ["git", "audit-probe"],
        ["git", "log", "--oneline", "-1"],
        ["git", "show", "HEAD"],
        ["git", "tag", "v1"],
        ["git", "tag", "--sort=refname", "v1"],
        ["git", "branch", "--format=%(refname)", "new-topic"],
        ["git", "branch", "--unset-upstream"],
        ["git", "tag", "-v", "v1"],
        ["git", "branch", "new-topic"],
        ["git", "reflog", "expire", "--all"],
        ["git", "remote", "show", "origin"],
        ["git", "remote", "update"],
        ["git", "remote", "prune", "origin"],
    ])
    def test_git_integration_commands_prompt_in_all_modes(self, argv):
        for mode in Mode:
            result = PolicyEngine(mode).check_command(argv)
            assert result.decision == PolicyDecision.PROMPT, f"Failed for {mode}: {argv}"
        non_interactive = PolicyEngine(Mode.YOLO, interactive=False)
        assert non_interactive.check_command(argv).decision == PolicyDecision.DENY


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

    def test_classifier_limit_is_non_overridable_in_yolo(self):
        engine = PolicyEngine(Mode.YOLO)
        result = engine.check_command(["env"] * 40 + ["echo"])

        assert result.decision == PolicyDecision.HARD_DENY
        assert any(code.startswith("classification_") for code in result.reason_codes)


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
