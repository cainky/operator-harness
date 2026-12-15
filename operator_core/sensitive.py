"""Sensitive path checking: .operatorignore + built-in denylist.

Prevents the agent from reading, writing, or patching files that match
sensitive patterns (secrets, keys, credentials).  The check is applied
on top of path_jail — a path can be inside the workspace and still be
denied if it matches a sensitive pattern.

Built-in denylist (always active):
    .env, .env.*, *.pem, *.key, id_rsa*, *.pfx, *.p12,
    .git/config, .git/credentials, .git/hooks/**

User patterns loaded from:
    1. <workspace>/.operatorignore   (per-project)
    2. ~/.config/operator/ignore     (global, optional)

Pattern syntax: gitignore-like globs interpreted via fnmatch.
    - Leading / anchors to workspace root
    - Trailing / matches directories only (not enforced here — caller decides)
    - ** matches any number of path components
    - # lines and blank lines are ignored
"""

from __future__ import annotations

import fnmatch
import os
import re
import sys
from pathlib import Path, PurePosixPath

# ---------------------------------------------------------------------------
# Built-in denylist — always active, cannot be overridden
# ---------------------------------------------------------------------------

BUILTIN_DENY: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "*.pfx",
    "*.p12",
    ".git/config",
    ".git/credentials",
    ".git/hooks/**",
    # SSH keys other than RSA
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    # Common credential files
    ".netrc",
    ".pgpass",
    ".my.cnf",
    ".npmrc",
    ".pypirc",
    "credentials.json",
    "service-account*.json",
    ".aws/credentials",
    ".docker/config.json",
    "kubeconfig",
    ".kube/config",
    # The harness's own run logs: the model must not be able to rewrite its audit trail.
    ".runs",
    ".runs/**",
    # The deny rules themselves: a model that can rewrite them can disable them.
    ".operatorignore",
    # Round 3: measured as readable through the file tools before this list was extended.
    ".envrc",
    ".env/**",
    ".git-credentials",
    "_netrc",
    ".git/modules/**/config",
    ".ssh/**",
    ".aws/**",
    ".gnupg/**",
    ".azure/**",
    ".config/gcloud/**",
    ".config/gh/hosts.yml",
    ".gem/credentials",
    ".dockercfg",
    ".vault-token",
    ".htpasswd",
    ".boto",
    "*.keystore",
    "*.jks",
    "*.kdbx",
    "*.tfstate",
    "*.tfstate.*",
    "*.tfvars",
    ".terraform/**",
    "secrets.yml",
    "secrets.yaml",
    "secrets.json",
    "secrets.toml",
    "client_secret*.json",
    "application_default_credentials.json",
    "secring.gpg",
)

# Error code returned by filesystem / sandbox tools
SENSITIVE_PATH_DENIED = "SENSITIVE_PATH_DENIED"
MAX_IGNORE_FILE_BYTES = 1024 * 1024
MAX_IGNORE_PATTERNS = 4096
MAX_IGNORE_PATTERN_CHARS = 4096


# ---------------------------------------------------------------------------
# Pattern matching
# ---------------------------------------------------------------------------


_CASE_INSENSITIVE_FS = os.name == "nt" or sys.platform == "darwin"


def _normalise_rel(path_str: str) -> str:
    """Normalise a relative path to forward-slash POSIX form for matching.

    On Windows (and macOS) matching is case-insensitive, and trailing dots/spaces in a
    path component are ignored by the OS (".env " and ".env." open ".env"), so they are
    dropped here too.
    """
    posix = PurePosixPath(path_str.replace("\\", "/")).as_posix()
    if not _CASE_INSENSITIVE_FS:
        return posix
    parts = []
    for part in posix.split("/"):
        if part not in ("", ".", ".."):
            part = part.rstrip(". ")
        if part:
            parts.append(part)
    return "/".join(parts).casefold()


def _pattern_matches(pattern: str, rel_path: str) -> bool:
    """Test whether *pattern* matches *rel_path*.

    Both are expected in POSIX form (forward slashes).

    Rules:
    - ``**`` is expanded to match any number of intermediate directories.
    - A leading ``/`` anchors the pattern to the workspace root (stripped
      before matching so fnmatch works).
    - Otherwise the pattern matches any path component suffix
      (e.g. ``*.pem`` matches ``subdir/foo.pem``).
    """
    anchored = pattern.startswith("/")
    pat = pattern.lstrip("/")
    if _CASE_INSENSITIVE_FS:
        pat = pat.casefold()
    if pat.endswith("/"):
        # "secrets/" denies everything under a directory named secrets.
        pat = pat + "**"

    if "**" in pat:
        regex = _glob_to_regex(pat, anchored)
        return bool(re.fullmatch(regex, rel_path))

    if anchored:
        # Pattern must match from the root
        return fnmatch.fnmatchcase(rel_path, pat)

    # Unanchored: match against the full path OR any suffix starting at a
    # directory boundary.  e.g. pattern "*.pem" should match "sub/dir/foo.pem".
    if fnmatch.fnmatchcase(rel_path, pat):
        return True

    # Check if pattern matches any tail segment
    # e.g. ".env" matches "subdir/.env"
    parts = rel_path.split("/")
    for i in range(len(parts)):
        tail = "/".join(parts[i:])
        if fnmatch.fnmatchcase(tail, pat):
            return True

    return False


def _glob_to_regex(pattern: str, anchored: bool = False) -> str:
    """Convert a gitignore-style glob containing ** to a regex (matched with fullmatch).

    A ``**`` component matches zero or more directories (``**/x`` also matches a root
    level ``x``); a trailing ``**`` matches everything below. Unanchored patterns may
    start at any directory depth.
    """
    comps = pattern.split("/")
    out = [] if anchored or comps[0] == "**" else ["(?:.*/)?"]
    for i, comp in enumerate(comps):
        last = i == len(comps) - 1
        if comp == "**":
            out.append(".*" if last else "(?:.*/)?")
            continue
        out.append(_strip_fnmatch_wrapper(fnmatch.translate(comp.replace("**", "*"))))
        if not last:
            out.append("/")
    return "".join(out)


def _strip_fnmatch_wrapper(translated: str) -> str:
    """Strip fnmatch.translate wrapper to get the inner regex.

    Python versions wrap differently:
    - 3.12+: ``(?s:...)\\z``
    - 3.11-: ``(?s:...)\\Z``  or bare ``...\\Z``
    """
    # Remove trailing anchors: \z, \Z, $
    s = translated
    for suffix in (r"\z", r"\Z", "$"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break

    # Remove (?s:...) wrapper
    if s.startswith("(?s:") and s.endswith(")"):
        s = s[4:-1]

    return s


# ---------------------------------------------------------------------------
# .operatorignore parsing
# ---------------------------------------------------------------------------


def _load_ignore_file(path: Path) -> list[str]:
    """Load patterns from an ignore file, stripping comments and blanks."""
    if not path.is_file():
        return []

    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_IGNORE_FILE_BYTES + 1)
    except OSError:
        return []
    if len(raw) > MAX_IGNORE_FILE_BYTES:
        raise ValueError(
            f"{path.name} exceeds the {MAX_IGNORE_FILE_BYTES // (1024 * 1024)} MiB limit"
        )

    patterns: list[str] = []
    text = raw.decode("utf-8", errors="replace")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(stripped) > MAX_IGNORE_PATTERN_CHARS:
            raise ValueError(
                f"{path.name} contains a pattern longer than {MAX_IGNORE_PATTERN_CHARS} characters"
            )
        if len(patterns) >= MAX_IGNORE_PATTERNS:
            raise ValueError(
                f"{path.name} contains more than {MAX_IGNORE_PATTERNS} patterns"
            )
        patterns.append(stripped)
    return patterns


# ---------------------------------------------------------------------------
# SensitivePathChecker
# ---------------------------------------------------------------------------


class SensitivePathChecker:
    """Check whether a relative path matches sensitive/denied patterns.

    Loads patterns from:
    1. Built-in denylist (always)
    2. <workspace>/.operatorignore (if present)
    3. ~/.config/operator/ignore (global, if present)
    """

    def __init__(
        self,
        workspace: Path,
        extra_patterns: list[str] | None = None,
    ):
        self.workspace = workspace.resolve()
        self._patterns: list[str] = list(BUILTIN_DENY)

        # Load workspace-local .operatorignore
        local_ignore = self.workspace / ".operatorignore"
        self._patterns.extend(_load_ignore_file(local_ignore))

        # Load global ignore (platform-appropriate config dir)
        global_ignore = _global_ignore_path()
        if global_ignore:
            self._patterns.extend(_load_ignore_file(global_ignore))

        # Extra patterns passed programmatically (e.g. from tests)
        if extra_patterns:
            self._patterns.extend(extra_patterns)

    def is_sensitive(self, rel_path: str) -> bool:
        """Return True if *rel_path* matches any deny pattern.

        *rel_path* should be a relative path within the workspace
        (forward or back slashes accepted, normalised internally).
        """
        normalised = _normalise_rel(rel_path)

        for pattern in self._patterns:
            if _pattern_matches(pattern, normalised):
                return True
        return False

    def is_sensitive_resolved(self, resolved: Path) -> bool:
        """Check an already-resolved absolute path (after symlink/8.3/case resolution).

        The raw requested string can disguise a path (``ENV~1``, ``.env `` ...);
        the resolved one cannot.
        """
        try:
            rel = os.path.relpath(resolved, self.workspace)
        except ValueError:  # different drive
            return True
        if rel == os.pardir or rel.startswith(os.pardir + os.sep):
            return False  # outside the workspace: the path jail's job
        return self.is_sensitive(rel)

    def filter_entries(self, names: list[str], parent_rel: str = "") -> list[str]:
        """Filter a list of filenames, removing sensitive ones.

        Used by list_dir to hide sensitive entries from directory listings.

        Args:
            names: List of entry names (just the filename, not full path).
            parent_rel: The relative path of the parent directory
                        (empty string for workspace root).

        Returns:
            Filtered list with sensitive entries removed.
        """
        result = []
        for name in names:
            if parent_rel:
                full_rel = f"{parent_rel}/{name}"
            else:
                full_rel = name
            if not self.is_sensitive(full_rel):
                result.append(name)
        return result

    @property
    def patterns(self) -> list[str]:
        """Return the full list of active patterns (for diagnostics)."""
        return list(self._patterns)


def _global_ignore_path() -> Path | None:
    """Return the platform-appropriate global ignore file path."""
    if os.name == "nt":
        # Windows: %APPDATA%/operator/ignore
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "operator" / "ignore"
    else:
        # Unix: ~/.config/operator/ignore
        xdg = os.environ.get("XDG_CONFIG_HOME")
        if xdg:
            return Path(xdg) / "operator" / "ignore"
        home = Path.home()
        return home / ".config" / "operator" / "ignore"
    return None
