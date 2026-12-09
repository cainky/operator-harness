"""Artifact redaction: pattern-based, best-effort credential scrubbing.

Applies deterministic regex-based redaction to command output (stdout/stderr)
before artifacts are persisted or returned to the model.

Patterns are conservative and high-confidence only:
- PEM blocks (certificates, private keys)
- AWS Access Key IDs (AKIA*, ASIA*, etc.)
- Slack tokens (xoxb-*, xoxp-*, etc.)
- GitHub classic tokens (ghp_*)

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
# The body is length-bounded so many BEGIN lines without an END cannot go quadratic.
_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]{1,49}-----"
    r"[A-Za-z0-9+/=:,\-\s\\]{16,16384}?"
    r"-----END [A-Z0-9 ]{1,49}-----",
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
    RedactionPattern("JWT", _JWT_RE),
    RedactionPattern("CONNECTION_STRING", _CONN_STRING_RE),
    RedactionPattern("SLACK_TOKEN", _SLACK_RE),
    RedactionPattern("AWS_ACCESS_KEY_ID", _AWS_KEY_RE),
    RedactionPattern("AWS_SECRET_ACCESS_KEY", _AWS_SECRET_RE),
    RedactionPattern("GITHUB_TOKEN", _GITHUB_RE),
    RedactionPattern("API_KEY", _SK_KEY_RE),
    RedactionPattern("GOOGLE_API_KEY", _GOOGLE_KEY_RE),
    RedactionPattern("API_KEY_ASSIGNMENT", _API_KEY_ASSIGN_RE),
    RedactionPattern("BEARER_TOKEN", _BEARER_RE),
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
