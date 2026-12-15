"""Tests for sensitive path checking: .operatorignore + built-in denylist."""

from __future__ import annotations

from pathlib import Path

import pytest

from operator_core.sensitive import (
    SENSITIVE_PATH_DENIED,
    SensitivePathChecker,
    _pattern_matches,
)
from operator_core.tools.filesystem import (
    apply_patch,
    delete_file,
    list_dir,
    read_file,
    write_file,
)

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


@pytest.fixture
def checker(workspace: Path) -> SensitivePathChecker:
    return SensitivePathChecker(workspace)


def test_oversized_workspace_ignore_is_rejected(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".operatorignore").write_bytes(b"#" * (1024 * 1024 + 1))

    with pytest.raises(ValueError, match=r"\.operatorignore.*1 MiB"):
        SensitivePathChecker(workspace)


@pytest.mark.parametrize(
    "contents, message",
    [
        ("x" * 4097, "pattern longer than 4096"),
        ("x\n" * 4097, "more than 4096 patterns"),
    ],
)
def test_workspace_ignore_pattern_limits_are_enforced(tmp_path, contents, message):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".operatorignore").write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        SensitivePathChecker(workspace)


# ---------------------------------------------------------------------------
# Pattern matching unit tests
# ---------------------------------------------------------------------------


class TestPatternMatching:
    """Low-level pattern matching for gitignore-like globs."""

    def test_exact_filename(self):
        assert _pattern_matches(".env", ".env")

    def test_exact_filename_in_subdir(self):
        assert _pattern_matches(".env", "subdir/.env")

    def test_wildcard_extension(self):
        assert _pattern_matches("*.pem", "server.pem")
        assert _pattern_matches("*.pem", "certs/server.pem")

    def test_wildcard_prefix(self):
        assert _pattern_matches("id_rsa*", "id_rsa")
        assert _pattern_matches("id_rsa*", "id_rsa.pub")
        assert _pattern_matches("id_rsa*", ".ssh/id_rsa")

    def test_dotenv_wildcard(self):
        assert _pattern_matches(".env.*", ".env.local")
        assert _pattern_matches(".env.*", ".env.production")
        assert _pattern_matches(".env.*", "config/.env.staging")

    def test_glob_star_star(self):
        assert _pattern_matches(".git/hooks/**", ".git/hooks/pre-commit")
        assert _pattern_matches(".git/hooks/**", ".git/hooks/post-merge")

    def test_anchored_pattern(self):
        assert _pattern_matches("/secrets.json", "secrets.json")
        assert not _pattern_matches("/secrets.json", "subdir/secrets.json")

    def test_no_false_positive(self):
        assert not _pattern_matches(".env", "environment.py")
        assert not _pattern_matches("*.pem", "example.txt")
        assert not _pattern_matches("id_rsa*", "identity.txt")

    def test_git_config(self):
        assert _pattern_matches(".git/config", ".git/config")

    def test_git_credentials(self):
        assert _pattern_matches(".git/credentials", ".git/credentials")


# ---------------------------------------------------------------------------
# SensitivePathChecker unit tests
# ---------------------------------------------------------------------------


class TestSensitivePathChecker:
    """Core SensitivePathChecker logic."""

    def test_builtin_deny_env(self, checker: SensitivePathChecker):
        assert checker.is_sensitive(".env")

    def test_builtin_deny_env_local(self, checker: SensitivePathChecker):
        assert checker.is_sensitive(".env.local")

    def test_builtin_deny_pem(self, checker: SensitivePathChecker):
        assert checker.is_sensitive("server.pem")
        assert checker.is_sensitive("certs/server.pem")

    def test_builtin_deny_key(self, checker: SensitivePathChecker):
        assert checker.is_sensitive("private.key")

    def test_builtin_deny_id_rsa(self, checker: SensitivePathChecker):
        assert checker.is_sensitive("id_rsa")
        assert checker.is_sensitive("id_rsa.pub")

    def test_builtin_deny_pfx(self, checker: SensitivePathChecker):
        assert checker.is_sensitive("cert.pfx")
        assert checker.is_sensitive("cert.p12")

    def test_builtin_deny_git_config(self, checker: SensitivePathChecker):
        assert checker.is_sensitive(".git/config")

    def test_builtin_deny_git_credentials(self, checker: SensitivePathChecker):
        assert checker.is_sensitive(".git/credentials")

    def test_builtin_deny_git_hooks(self, checker: SensitivePathChecker):
        assert checker.is_sensitive(".git/hooks/pre-commit")

    def test_builtin_deny_netrc(self, checker: SensitivePathChecker):
        assert checker.is_sensitive(".netrc")

    def test_resolved_sensitive_path_under_double_dot_named_directory(self, tmp_path):
        workspace = tmp_path / "workspace"
        private_dir = workspace / "..credential-store"
        private_dir.mkdir(parents=True)
        sensitive_file = private_dir / "credentials.json"
        sensitive_file.write_text("{}", encoding="utf-8")
        checker = SensitivePathChecker(workspace)

        assert checker.is_sensitive_resolved(sensitive_file.resolve())
        outside_file = tmp_path / "outside" / "credentials.json"
        assert not checker.is_sensitive_resolved(outside_file)

    def test_allow_normal_files(self, checker: SensitivePathChecker):
        assert not checker.is_sensitive("src/main.py")
        assert not checker.is_sensitive("README.md")
        assert not checker.is_sensitive("package.json")
        assert not checker.is_sensitive("config/settings.py")

    def test_allow_env_like_names(self, checker: SensitivePathChecker):
        """Files that look similar to .env but aren't."""
        assert not checker.is_sensitive("environment.py")
        assert not checker.is_sensitive("env_setup.sh")

    def test_backslash_normalised(self, checker: SensitivePathChecker):
        """Windows-style paths should be normalised."""
        assert checker.is_sensitive("subdir\\.env")
        assert checker.is_sensitive("certs\\server.pem")


class TestOperatorignore:
    """Loading custom patterns from .operatorignore."""

    def test_load_custom_patterns(self, workspace: Path):
        (workspace / ".operatorignore").write_text("secrets/**\n*.secret\n")
        checker = SensitivePathChecker(workspace)
        assert checker.is_sensitive("secrets/api_key.txt")
        assert checker.is_sensitive("config.secret")
        # Built-in patterns still active
        assert checker.is_sensitive(".env")

    def test_comments_and_blanks_ignored(self, workspace: Path):
        (workspace / ".operatorignore").write_text(
            "# This is a comment\n\n  \n*.secret\n"
        )
        checker = SensitivePathChecker(workspace)
        assert checker.is_sensitive("foo.secret")
        assert not checker.is_sensitive("foo.txt")

    def test_no_operatorignore_still_works(self, workspace: Path):
        """No .operatorignore file — only built-in denylist."""
        checker = SensitivePathChecker(workspace)
        assert checker.is_sensitive(".env")
        assert not checker.is_sensitive("src/main.py")

    def test_extra_patterns(self, workspace: Path):
        """Programmatic extra patterns (for testing / embedding)."""
        checker = SensitivePathChecker(workspace, extra_patterns=["*.secret"])
        assert checker.is_sensitive("db.secret")


class TestFilterEntries:
    """filter_entries hides sensitive names in directory listings."""

    def test_filters_sensitive(self, checker: SensitivePathChecker):
        names = [".env", "src", "README.md", "server.pem"]
        result = checker.filter_entries(names)
        assert ".env" not in result
        assert "server.pem" not in result
        assert "src" in result
        assert "README.md" in result

    def test_filters_with_parent(self, checker: SensitivePathChecker):
        names = ["config", "credentials"]
        result = checker.filter_entries(names, parent_rel=".git")
        assert "config" not in result  # .git/config is sensitive
        assert "credentials" not in result  # .git/credentials is sensitive


# ---------------------------------------------------------------------------
# Integration with filesystem tools
# ---------------------------------------------------------------------------


class TestReadFileSensitive:
    """read_file should deny access to sensitive paths."""

    def test_read_env_denied(self, workspace: Path):
        (workspace / ".env").write_text("SECRET=value")
        checker = SensitivePathChecker(workspace)
        result = read_file(".env", workspace, sensitive_checker=checker)
        assert not result.success
        assert result.error_code == SENSITIVE_PATH_DENIED

    def test_read_normal_file_allowed(self, workspace: Path):
        (workspace / "main.py").write_text("print('hello')")
        checker = SensitivePathChecker(workspace)
        result = read_file("main.py", workspace, sensitive_checker=checker)
        assert result.success

    def test_read_pem_in_subdir_denied(self, workspace: Path):
        certs = workspace / "certs"
        certs.mkdir()
        (certs / "server.pem").write_text("-----BEGIN CERTIFICATE-----")
        checker = SensitivePathChecker(workspace)
        result = read_file("certs/server.pem", workspace, sensitive_checker=checker)
        assert not result.success
        assert result.error_code == SENSITIVE_PATH_DENIED

    def test_read_without_checker_allowed(self, workspace: Path):
        """No checker = no restriction (backward compat)."""
        (workspace / ".env").write_text("SECRET=value")
        result = read_file(".env", workspace)
        assert result.success


class TestWriteFileSensitive:
    """write_file should deny writes to sensitive paths."""

    def test_write_env_denied(self, workspace: Path):
        checker = SensitivePathChecker(workspace)
        result = write_file(".env", "SECRET=value", workspace, sensitive_checker=checker)
        assert not result.success
        assert result.error_code == SENSITIVE_PATH_DENIED

    def test_write_normal_allowed(self, workspace: Path):
        checker = SensitivePathChecker(workspace)
        result = write_file("output.txt", "hello", workspace, sensitive_checker=checker)
        assert result.success


class TestDeleteFileSensitive:
    """delete_file should deny deletion of sensitive paths."""

    def test_delete_env_denied(self, workspace: Path):
        (workspace / ".env").write_text("SECRET=value")
        checker = SensitivePathChecker(workspace)
        result = delete_file(".env", workspace, sensitive_checker=checker)
        assert not result.success
        assert result.error_code == SENSITIVE_PATH_DENIED


class TestApplyPatchSensitive:
    """apply_patch should deny patching sensitive files."""

    def test_patch_env_denied(self, workspace: Path):
        (workspace / ".env").write_text("KEY=old")
        checker = SensitivePathChecker(workspace)
        patch = "@@ -1 +1 @@\n-KEY=old\n+KEY=new\n"
        result = apply_patch(".env", patch, workspace, sensitive_checker=checker)
        assert not result.success
        assert result.error_code == SENSITIVE_PATH_DENIED


class TestListDirSensitive:
    """list_dir should filter out sensitive entries."""

    def test_list_hides_env(self, workspace: Path):
        (workspace / ".env").write_text("SECRET=value")
        (workspace / "main.py").write_text("print('hello')")
        (workspace / "README.md").write_text("# Hello")
        checker = SensitivePathChecker(workspace)
        result = list_dir(".", workspace, sensitive_checker=checker)
        assert result.success
        names = [e.name for e in result.entries]
        assert ".env" not in names
        assert "main.py" in names
        assert "README.md" in names

    def test_list_hides_pem(self, workspace: Path):
        (workspace / "server.pem").write_text("cert")
        (workspace / "app.py").write_text("code")
        checker = SensitivePathChecker(workspace)
        result = list_dir(".", workspace, sensitive_checker=checker)
        names = [e.name for e in result.entries]
        assert "server.pem" not in names
        assert "app.py" in names


# ---------------------------------------------------------------------------
# Behavior across modes
# ---------------------------------------------------------------------------


class TestAllowSensitive:
    """--allow-sensitive should bypass the checker."""

    def test_no_checker_means_allowed(self, workspace: Path):
        """When allow_sensitive=True, no checker is created."""
        (workspace / ".env").write_text("SECRET=value")
        # Passing sensitive_checker=None means no blocking
        result = read_file(".env", workspace, sensitive_checker=None)
        assert result.success

    def test_checker_blocks(self, workspace: Path):
        (workspace / ".env").write_text("SECRET=value")
        checker = SensitivePathChecker(workspace)
        result = read_file(".env", workspace, sensitive_checker=checker)
        assert not result.success
        assert result.error_code == SENSITIVE_PATH_DENIED


class TestCustomOperatorignore:
    """Custom .operatorignore patterns should work alongside built-in denylist."""

    def test_custom_pattern_blocks(self, workspace: Path):
        (workspace / ".operatorignore").write_text("*.secret\nconfig/passwords.yml\n")
        (workspace / "db.secret").write_text("password=hunter2")
        checker = SensitivePathChecker(workspace)
        result = read_file("db.secret", workspace, sensitive_checker=checker)
        assert not result.success
        assert result.error_code == SENSITIVE_PATH_DENIED

    def test_custom_pattern_plus_builtin(self, workspace: Path):
        """Both custom and built-in patterns are active."""
        (workspace / ".operatorignore").write_text("*.secret\n")
        checker = SensitivePathChecker(workspace)
        # Custom pattern
        assert checker.is_sensitive("db.secret")
        # Built-in pattern
        assert checker.is_sensitive(".env")
        # Neither
        assert not checker.is_sensitive("main.py")


class TestBuiltinDenyCoverage:
    """Every file SECURITY.md lists as protected is actually protected."""

    @pytest.mark.parametrize("rel", [
        "id_ed25519", "id_ed25519.pub", "keys/id_ecdsa", "id_dsa",
        "credentials.json", "sub/credentials.json", "service-account-prod.json",
        ".aws/credentials", "home/.aws/credentials", ".docker/config.json",
        "kubeconfig", ".kube/config", ".npmrc", ".pypirc",
    ])
    def test_documented_credential_files(self, checker, rel):
        assert checker.is_sensitive(rel)

    @pytest.mark.parametrize("rel", [".runs", ".runs/r1/run.jsonl", ".runs/r1/config.json"])
    def test_run_logs_are_protected(self, checker, rel):
        assert checker.is_sensitive(rel)

    @pytest.mark.parametrize("rel", ["README.md", "src/config.json", "runs/x.txt", "my.runs.txt"])
    def test_ordinary_files_unaffected(self, checker, rel):
        assert not checker.is_sensitive(rel)

    def test_model_cannot_forge_run_log(self, workspace):
        log = workspace / ".runs" / "r1" / "run.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text("real\n", encoding="utf-8")
        checker = SensitivePathChecker(workspace)
        r = write_file(".runs/r1/run.jsonl", "forged\n", workspace, sensitive_checker=checker)
        assert not r.success
        assert log.read_text(encoding="utf-8") == "real\n"



# Measured on 15ad078: every one of these was readable through the file tools.
@pytest.mark.parametrize("rel", [
    ".envrc", "sub/.envrc", ".env/prod", ".git-credentials", "_netrc",
    ".git/modules/lib/config", ".ssh/config", ".aws/config", ".gnupg/secring.gpg",
    ".azure/accessTokens.json", ".config/gcloud/credentials.db", ".config/gh/hosts.yml",
    ".gem/credentials", ".dockercfg", ".vault-token", ".htpasswd", ".boto",
    "release.keystore", "app.jks", "vault.kdbx", "terraform.tfstate", "terraform.tfstate.backup",
    "prod.tfvars", ".terraform/terraform.tfstate", "secrets.yml", "config/secrets.json",
    "client_secret_123.json", "application_default_credentials.json", "secring.gpg",
])
def test_round3_credential_files_are_denied(tmp_path, rel):
    assert SensitivePathChecker(tmp_path).is_sensitive(rel)


@pytest.mark.parametrize("rel", [
    "env.py", "src/secrets.py", "docs/secrets-management.md", "environment.ts",
    "tests/test_keystore_helper.py", "terraform/main.tf", "ssh_config_parser.py", "README.md",
])
def test_round3_denylist_leaves_ordinary_files_alone(tmp_path, rel):
    assert not SensitivePathChecker(tmp_path).is_sensitive(rel)
