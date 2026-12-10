"""Tests for command classification system."""

import pytest

from operator_core.policy import (
    ClassificationResult,
    CommandCategory,
    classify_command,
)


class TestAllowlistedCommands:
    """Tests for commands that should be allowlisted."""

    def test_python_is_allowlisted(self):
        result = classify_command(["python", "script.py"])
        assert result.category == CommandCategory.ALLOWLISTED
        assert any("python" in code for code in result.reason_codes)

    def test_python3_is_allowlisted(self):
        # Note: python3 -m is now correctly flagged as dangerous (payload carrier)
        # This test uses a safe invocation (running a script directly)
        result = classify_command(["python3", "script.py"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_uv_is_allowlisted(self):
        result = classify_command(["uv", "run", "pytest"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_pytest_is_allowlisted(self):
        result = classify_command(["pytest", "tests/"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_ruff_is_allowlisted(self):
        result = classify_command(["ruff", "check", "."])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_mypy_is_allowlisted(self):
        result = classify_command(["mypy", "src/"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_black_is_allowlisted(self):
        result = classify_command(["black", "--check", "."])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_git_status_is_allowlisted(self):
        result = classify_command(["git", "status"])
        assert result.category == CommandCategory.ALLOWLISTED
        assert any("status" in code for code in result.reason_codes)

    def test_git_diff_is_allowlisted(self):
        result = classify_command(["git", "diff", "--staged"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_git_log_is_allowlisted(self):
        result = classify_command(["git", "log", "--oneline", "-10"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_git_add_is_allowlisted(self):
        result = classify_command(["git", "add", "file.py"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_git_commit_is_allowlisted(self):
        result = classify_command(["git", "commit", "-m", "fix bug"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_node_is_allowlisted(self):
        result = classify_command(["node", "app.js"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_npm_test_is_allowlisted(self):
        result = classify_command(["npm", "test"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_npm_install_is_allowlisted(self):
        result = classify_command(["npm", "install"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_cargo_check_is_allowlisted(self):
        result = classify_command(["cargo", "check"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_cargo_test_is_allowlisted(self):
        result = classify_command(["cargo", "test"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_cargo_build_is_allowlisted(self):
        result = classify_command(["cargo", "build", "--release"])
        assert result.category == CommandCategory.ALLOWLISTED


class TestDangerousCommands:
    """Tests for commands that should be classified as dangerous."""

    def test_rm_rf_is_dangerous(self):
        result = classify_command(["rm", "-rf", "/"])
        assert result.category == CommandCategory.DANGEROUS
        assert any("rm_recursive" in code for code in result.reason_codes)

    def test_rm_recursive_force_separate_flags_is_dangerous(self):
        result = classify_command(["rm", "-r", "-f", "dir/"])
        assert result.category == CommandCategory.DANGEROUS

    def test_del_s_is_dangerous(self):
        result = classify_command(["del", "/s", "folder"])
        assert result.category == CommandCategory.DANGEROUS
        assert any("del_recursive" in code for code in result.reason_codes)

    def test_remove_item_recurse_force_is_dangerous(self):
        result = classify_command(["powershell", "-Command", "Remove-Item -Recurse -Force"])
        assert result.category == CommandCategory.DANGEROUS

    def test_git_push_force_is_dangerous(self):
        result = classify_command(["git", "push", "--force"])
        assert result.category == CommandCategory.DANGEROUS
        assert any("git_push_force" in code for code in result.reason_codes)

    def test_git_push_f_is_dangerous(self):
        result = classify_command(["git", "push", "-f", "origin", "main"])
        assert result.category == CommandCategory.DANGEROUS

    def test_git_push_force_with_lease_is_dangerous(self):
        result = classify_command(["git", "push", "--force-with-lease"])
        assert result.category == CommandCategory.DANGEROUS

    def test_git_reset_hard_is_dangerous(self):
        result = classify_command(["git", "reset", "--hard", "HEAD~1"])
        assert result.category == CommandCategory.DANGEROUS
        assert any("git_reset_hard" in code for code in result.reason_codes)

    def test_git_clean_force_is_dangerous(self):
        result = classify_command(["git", "clean", "-f"])
        assert result.category == CommandCategory.DANGEROUS

    def test_cmd_c_is_dangerous(self):
        result = classify_command(["cmd", "/c", "dir"])
        assert result.category == CommandCategory.DANGEROUS
        assert any("shell_command" in code for code in result.reason_codes)

    def test_powershell_command_is_dangerous(self):
        result = classify_command(["powershell", "-Command", "Get-Process"])
        assert result.category == CommandCategory.DANGEROUS

    def test_bash_c_is_dangerous(self):
        result = classify_command(["bash", "-c", "echo hello"])
        assert result.category == CommandCategory.DANGEROUS

    def test_curl_is_dangerous(self):
        result = classify_command(["curl", "https://example.com"])
        assert result.category == CommandCategory.DANGEROUS
        assert any("network_tool" in code for code in result.reason_codes)

    def test_wget_is_dangerous(self):
        result = classify_command(["wget", "https://example.com/file"])
        assert result.category == CommandCategory.DANGEROUS

    def test_ssh_is_dangerous(self):
        result = classify_command(["ssh", "user@host"])
        assert result.category == CommandCategory.DANGEROUS


class TestHardDenyCommands:
    """Tests for commands that should be hard-denied."""

    def test_format_is_hard_deny(self):
        result = classify_command(["format", "C:"])
        assert result.category == CommandCategory.HARD_DENY
        assert any("format" in code for code in result.reason_codes)

    def test_diskpart_is_hard_deny(self):
        result = classify_command(["diskpart"])
        assert result.category == CommandCategory.HARD_DENY

    def test_bcdedit_is_hard_deny(self):
        result = classify_command(["bcdedit", "/set"])
        assert result.category == CommandCategory.HARD_DENY

    def test_sudo_is_hard_deny(self):
        result = classify_command(["sudo", "rm", "-rf", "/"])
        assert result.category == CommandCategory.HARD_DENY
        assert any("privilege_escalation" in code for code in result.reason_codes)

    def test_sudo_in_middle_is_hard_deny(self):
        # Even if sudo appears later in args, it should be caught
        result = classify_command(["env", "sudo", "command"])
        assert result.category == CommandCategory.HARD_DENY

    def test_runas_is_hard_deny(self):
        result = classify_command(["runas", "/user:Admin", "cmd"])
        assert result.category == CommandCategory.HARD_DENY

    def test_dd_is_hard_deny(self):
        result = classify_command(["dd", "if=/dev/zero", "of=/dev/sda"])
        assert result.category == CommandCategory.HARD_DENY

    def test_fdisk_is_hard_deny(self):
        result = classify_command(["fdisk", "/dev/sda"])
        assert result.category == CommandCategory.HARD_DENY


class TestUnknownCommands:
    """Tests for commands that should be classified as unknown."""

    def test_unknown_command_is_unknown(self):
        result = classify_command(["someunknowncommand", "--flag"])
        assert result.category == CommandCategory.UNKNOWN
        assert any("not_in_allowlist" in code for code in result.reason_codes)

    def test_empty_argv_is_unknown(self):
        result = classify_command([])
        assert result.category == CommandCategory.UNKNOWN
        assert any("empty_command" in code for code in result.reason_codes)

    def test_custom_binary_is_unknown(self):
        result = classify_command(["./my-binary", "arg1"])
        assert result.category == CommandCategory.UNKNOWN

    def test_ls_is_unknown(self):
        # ls is not in allowlist (could be used maliciously to enumerate)
        result = classify_command(["ls", "-la"])
        assert result.category == CommandCategory.UNKNOWN

    def test_cat_is_unknown(self):
        result = classify_command(["cat", "file.txt"])
        assert result.category == CommandCategory.UNKNOWN


class TestClassificationResult:
    """Tests for ClassificationResult structure."""

    def test_result_has_resolved_executable(self):
        # python should be resolvable on most systems
        result = classify_command(["python", "--version"])
        # resolved_executable may be None if python isn't in PATH
        assert isinstance(result, ClassificationResult)
        assert result.category == CommandCategory.ALLOWLISTED

    def test_result_has_reason_codes(self):
        result = classify_command(["git", "status"])
        assert isinstance(result.reason_codes, list)
        assert len(result.reason_codes) > 0


class TestEdgeCases:
    """Tests for edge cases and tricky scenarios."""

    def test_path_with_executable(self):
        # Full path should still extract executable name
        result = classify_command(["/usr/bin/python", "script.py"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_windows_path_with_executable(self):
        result = classify_command(["C:\\Python\\python.exe", "script.py"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_git_without_subcommand_is_unknown(self):
        # Just "git" with no subcommand
        result = classify_command(["git"])
        assert result.category == CommandCategory.UNKNOWN

    def test_npm_without_subcommand_is_allowlisted(self):
        # npm alone is in allowlist
        result = classify_command(["npm"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_hard_deny_takes_precedence_over_dangerous(self):
        # sudo rm -rf should be hard_deny, not dangerous
        result = classify_command(["sudo", "rm", "-rf", "/"])
        assert result.category == CommandCategory.HARD_DENY

    def test_case_insensitive_executable(self):
        result = classify_command(["PYTHON", "script.py"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_exe_extension_handling(self):
        result = classify_command(["python.exe", "script.py"])
        assert result.category == CommandCategory.ALLOWLISTED

    def test_git_push_without_force_is_safe(self):
        result = classify_command(["git", "push", "origin", "main"])
        # git push without --force should be allowlisted (it's in safe subcommands)
        # push without --force flags is generally safe and allowed
        assert result.category == CommandCategory.ALLOWLISTED
        assert any("push" in code for code in result.reason_codes)


class TestHardDenyNormalizationAndWrappers:
    """Hard-deny can't be dodged by Windows name normalization or a wrapper command."""

    @pytest.mark.parametrize("argv", [
        ["shutdown ", "/?"], ["shutdown.exe.", "/?"], ["bcdedit.exe."], ["diskpart.EXE "],
        ["format.com."], ["shutdown.exe::$DATA"],
        ["env", "shutdown", "-h", "now"], ["nohup", "dd", "if=/dev/zero", "of=/dev/sda"],
        ["timeout", "5", "mkfs.ext4", "/dev/sda1"], ["xargs", "shutdown"],
        ["nice", "-n", "10", "reboot"], ["find", ".", "-exec", "shutdown", ";"],
        ["start", "shutdown"], ["cmd", "/c", "shutdown", "/s"], ["env", "FOO=1", "dd", "if=x"],
    ])
    def test_hard_denied(self, argv):
        assert classify_command(argv).category == CommandCategory.HARD_DENY

    @pytest.mark.parametrize("argv", [
        ["echo", "shutdown"], ["git", "commit", "-m", "reboot"], ["grep", "dd", "file.txt"],
        ["find", ".", "-name", "format"], ["env", "python", "x.py"],
    ])
    def test_ordinary_mentions_not_hard_denied(self, argv):
        assert classify_command(argv).category != CommandCategory.HARD_DENY
