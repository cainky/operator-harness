"""Artifact redaction: pattern-based, best-effort credential scrubbing.

Applies deterministic regex-based redaction to command output (stdout/stderr)
before artifacts are persisted or returned to the model.

Patterns are conservative and high-confidence only:
- PEM blocks (certificates, private keys)
- AWS Access Key IDs (AKIA*, ASIA*, etc.)
- Slack tokens (xoxb-*, xoxp-*, etc.)
- GitHub classic tokens (ghp_*)
- PGP armored blocks, URL credentials, vendor-prefixed tokens, named secrets

This is NOT a DLP system.  It prevents common credential formats from
leaking into artifacts and model context, but makes no completeness guarantee.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


def _hash12(text: str) -> str:
    """SHA-256 of text, truncated to 12 hex chars."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Pattern definitions
# ---------------------------------------------------------------------------

# Token boundary: not preceded/followed by an alphanumeric. Unlike \b this still
# fires next to "_" (e.g. FOO_AKIA..., TOKEN_ghp_...), which is how secrets show up in env dumps.
_B = r"(?<![A-Za-z0-9])"
_E = r"(?![A-Za-z0-9])"

# PEM blocks: certificates, private keys, including encrypted keys with Proc-Type /
# DEK-Info header lines, and keys embedded in JSON with literal "\n" escapes.
# The body stops at the next BEGIN line, so many BEGIN lines without an END stay linear
# (measured before: 1 MB of BEGIN lines took 5 s; the length bound alone was not enough).
_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]{1,49}-----"
    r"(?:(?!-----BEGIN )[A-Za-z0-9+/=:,\-\s\\]){16,16384}?"
    r"-----END [A-Z0-9 ]{1,49}-----",
)

# PGP/GPG armored blocks: the armor headers ("Version: GnuPG v2.0.22 (GNU/Linux)",
# "Comment: ...") contain characters the generic PEM body class rejects, so the generic
# pattern silently skipped real `gpg --export-secret-keys` output. The body stops at the
# next BEGIN line, so many BEGIN lines without an END stay linear.
_PGP_RE = re.compile(
    r"-----BEGIN PGP [A-Z ]{1,40}-----"
    r"(?:(?!-----BEGIN )[\s\S]){16,65536}?"
    r"-----END PGP [A-Z ]{1,40}-----",
)

# AWS Access Key IDs: known prefixes, exactly 20 uppercase alphanums.
_AWS_KEY_RE = re.compile(
    _B + r"(?:AKIA|ASIA|ABIA|ACCA|AIDA|AGPA|ANPA|AROA|AIPA)[0-9A-Z]{16}" + _E
)

# AWS secret access keys: 40 chars after the well-known variable / JSON key name.
_AWS_SECRET_RE = re.compile(
    r"(?i)aws_?secret_?access_?key[\"'\s:=]{1,8}[A-Za-z0-9/+=]{40}" + _E
)

# Slack tokens: xoxb-*, xoxp-*, xoxa-*, xoxr-*, xoxs-*
_SLACK_RE = re.compile(_B + r"xox[baprs]-[0-9A-Za-z-]{10,200}" + _E)

# GitHub tokens: ghp_/gho_/ghu_/ghs_/ghr_ (36+ alphanums) and fine-grained github_pat_.
_GITHUB_RE = re.compile(
    _B + r"(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})" + _E
)

# OpenAI / Anthropic style secret keys.
_SK_KEY_RE = re.compile(_B + r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,200}")

# Google API keys.
_GOOGLE_KEY_RE = re.compile(_B + r"AIza[0-9A-Za-z_\-]{35}" + _E)

# Generic api_key=... / "api_key": "..." assignments.
_API_KEY_ASSIGN_RE = re.compile(
    r"(?i)api[_-]?key[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9_\-./+=]{16,}"
)

# Vendor tokens with a fixed, unmistakable prefix (no false-positive risk on prose).
_VENDOR_TOKEN_RE = re.compile(
    _B + r"(?:"
    r"(?:sk|rk)_live_[A-Za-z0-9]{20,200}"            # Stripe secret / restricted keys
    r"|npm_[A-Za-z0-9]{36}"                          # npm access tokens
    r"|glpat-[A-Za-z0-9_\-]{20,100}"                 # GitLab personal access tokens
    r"|hf_[A-Za-z0-9]{30,100}"                       # Hugging Face tokens
    r"|SG\.[A-Za-z0-9_\-]{16,100}\.[A-Za-z0-9_\-]{16,100}"  # SendGrid API keys
    r")" + _E
)

# Credentials embedded in any URL (https://user:pass@host, ftp://, ssh://, ...): only the
# user:pass part is replaced so the host stays readable. `git remote -v` prints these.
_URL_USERINFO_RE = re.compile(r"(?<=://)[^\s:/@]*:[^\s@/]+(?=@)")

# Authorization header with a Basic/token/Digest credential (Bearer has its own pattern).
_AUTH_HEADER_RE = re.compile(
    r"(?i)\bauthorization[\"']?[ \t]*[=:][ \t]*[\"']?(?:basic|token|digest)[ \t]+[A-Za-z0-9+/=._~\-]{8,}"
)

# Azure storage / service bus keys in connection strings.
_AZURE_KEY_RE = re.compile(
    r"(?i)(?:AccountKey|SharedAccessKey|SharedAccessSignature)=[A-Za-z0-9+/=%]{20,}"
)

# Named secrets: PASSWORD=..., "client_secret": "...", AUTH_TOKEN=..., private_key: ...
# Name must END in one of these words; the value must be 12+ non-space chars on the same
# line and not a function call (`password = get_password()`). Bare "token" is
# deliberately absent (max_tokens=4096, token_count=...).
_NAMED_SECRET_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])[A-Za-z0-9_\-]*"
    r"(?:password|passwd|secret|secret_key|client_secret|access_token|auth_token|"
    r"refresh_token|private_key)"
    r"[\"']?[ \t]*[=:][ \t]*[\"']?(?!\[REDACTED)(?![A-Za-z_][A-Za-z0-9_.]*\()[^\s\"',;]{12,}"
)

# JWTs: three base64url segments, the first two starting with "eyJ".
_JWT_RE = re.compile(
    _B + r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"
)

# URLs with embedded credentials: scheme://user:pass@host
_CONN_STRING_RE = re.compile(
    r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqps?|mssql)"
    r"://[^\s:/@]+:[^\s@/]+@[^\s]+"
)

# Authorization: Bearer <token>
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{16,}")

# PEM BEGIN header for partial-PEM warning (must look like a real PEM header).
_PEM_BEGIN_HEADER_RE = re.compile(r"-----BEGIN [A-Z][A-Z0-9 ]*-----")


@dataclass
class RedactionPattern:
    """A named redaction pattern."""

    name: str
    regex: re.Pattern[str]
    use_hash: bool = False  # If True, include hash of matched text in tag


# Order matters: PEM first (largest blocks), then tokens.
DEFAULT_PATTERNS: list[RedactionPattern] = [
    RedactionPattern("PEM", _PEM_RE, use_hash=True),
    RedactionPattern("PGP_BLOCK", _PGP_RE, use_hash=True),
    RedactionPattern("JWT", _JWT_RE),
    RedactionPattern("CONNECTION_STRING", _CONN_STRING_RE),
    RedactionPattern("URL_CREDENTIALS", _URL_USERINFO_RE),
    RedactionPattern("VENDOR_TOKEN", _VENDOR_TOKEN_RE),
    RedactionPattern("SLACK_TOKEN", _SLACK_RE),
    RedactionPattern("AWS_ACCESS_KEY_ID", _AWS_KEY_RE),
    RedactionPattern("AWS_SECRET_ACCESS_KEY", _AWS_SECRET_RE),
    RedactionPattern("GITHUB_TOKEN", _GITHUB_RE),
    RedactionPattern("API_KEY", _SK_KEY_RE),
    RedactionPattern("GOOGLE_API_KEY", _GOOGLE_KEY_RE),
    RedactionPattern("API_KEY_ASSIGNMENT", _API_KEY_ASSIGN_RE),
    RedactionPattern("BEARER_TOKEN", _BEARER_RE),
    RedactionPattern("AUTH_HEADER", _AUTH_HEADER_RE),
    RedactionPattern("AZURE_KEY", _AZURE_KEY_RE),
    RedactionPattern("NAMED_SECRET", _NAMED_SECRET_RE),
]


# ---------------------------------------------------------------------------
# RedactionInfo
# ---------------------------------------------------------------------------

@dataclass
class RedactionInfo:
    """Metadata about redactions applied to a text."""

    applied: bool = False
    counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Redactor
# ---------------------------------------------------------------------------

class Redactor:
    """Deterministic, pattern-based text redactor.

    Apply patterns in fixed order, replacing matches with structured tags.
    Each call to redact() returns the scrubbed text plus metadata.
    """

    def __init__(
        self,
        patterns: list[RedactionPattern] | None = None,
    ):
        self._patterns = patterns if patterns is not None else DEFAULT_PATTERNS

    def redact(
        self,
        text: str,
        raw_bytes: bytes | None = None,
    ) -> tuple[str, RedactionInfo]:
        """Redact sensitive patterns from text.

        Args:
            text: Input text (decoded command output).
            raw_bytes: Optional original bytes before decode (for binary
                detection).  When provided, NUL-byte check runs on these
                instead of the decoded string.

        Returns:
            Tuple of (redacted_text, info).
        """
        info = RedactionInfo()
        result = text

        for pattern in self._patterns:
            info.counts[pattern.name] = 0

            def _replacer(m: re.Match[str], pat: RedactionPattern = pattern) -> str:
                info.counts[pat.name] += 1
                if pat.use_hash:
                    h = _hash12(m.group(0))
                    return f"[REDACTED:{pat.name}:{h}]"
                return f"[REDACTED:{pat.name}]"

            result = pattern.regex.sub(_replacer, result)

        # Check if any redactions were made
        total = sum(info.counts.values())
        info.applied = total > 0

        # Partial PEM warning: unredacted BEGIN header without matching END.
        # Use a regex matching the actual PEM header format (uppercase type)
        # to avoid false positives on normal text containing "-----BEGIN".
        if _PEM_BEGIN_HEADER_RE.search(result) and "-----END " not in result:
            info.warnings.append("PEM_PARTIAL")

        # Binary-like output warning — prefer raw bytes when available.
        blob = raw_bytes[:8192] if raw_bytes is not None else text[:8192].encode(
            "utf-8", errors="replace"
        )
        if b"\x00" in blob:
            info.warnings.append("BINARY_LIKE_OUTPUT")

        return result, info
