"""Tests for artifact redaction: pattern-based credential scrubbing."""

from __future__ import annotations

import re

from operator_core.redaction import (
    DEFAULT_PATTERNS,
    Redactor,
    _hash12,
)
from operator_core.tools.command import CmdResult

# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------

SAMPLE_PEM = """\
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JMcnBT0LTNFz7op5UZpUlp2k7TQXtYJYwKeUktjdXx
YcXblpPEliqGcnpFJyVYmQCbG1Nz6cQnfE/CZ33DjT/LPvyZZF6E5ax0aR4B+8P
AQIDAQAB
-----END RSA PRIVATE KEY-----"""

SAMPLE_AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
SAMPLE_AWS_KEY_ASIA = "ASIA1234567890ABCDEF"

SAMPLE_SLACK_BOT = "xoxb-1234567890-abcdefghij"
SAMPLE_SLACK_USER = "xoxp-9876543210-ABCDEFGHIJ-0123456789-abcdef"

SAMPLE_GITHUB = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef1234"


# ---------------------------------------------------------------------------
# Unit tests: Redactor
# ---------------------------------------------------------------------------


class TestRedactorPEM:
    """PEM block redaction."""

    def test_pem_redacted(self):
        r = Redactor()
        result, info = r.redact(f"before\n{SAMPLE_PEM}\nafter")
        assert "-----BEGIN" not in result
        assert "[REDACTED:PEM:" in result
        assert info.applied
        assert info.counts["PEM"] == 1

    def test_pem_hash_stable(self):
        """Same PEM should produce same hash."""
        r = Redactor()
        result1, _ = r.redact(SAMPLE_PEM)
        result2, _ = r.redact(SAMPLE_PEM)
        assert result1 == result2

    def test_pem_hash_is_12_hex(self):
        r = Redactor()
        result, _ = r.redact(SAMPLE_PEM)
        match = re.search(r"\[REDACTED:PEM:([0-9a-f]+)\]", result)
        assert match is not None
        assert len(match.group(1)) == 12

    def test_pem_certificate(self):
        cert = (
            "-----BEGIN CERTIFICATE-----\n"
            "MIIBxTCCAW+gAwIBAgIJAKk3FMVbJoYNMA\n"
            "-----END CERTIFICATE-----"
        )
        r = Redactor()
        result, info = r.redact(cert)
        assert "[REDACTED:PEM:" in result
        assert info.counts["PEM"] == 1


class TestRedactorAWS:
    """AWS Access Key ID redaction."""

    def test_aws_key_redacted(self):
        r = Redactor()
        result, info = r.redact(f"key={SAMPLE_AWS_KEY}")
        assert SAMPLE_AWS_KEY not in result
        assert "[REDACTED:AWS_ACCESS_KEY_ID]" in result
        assert info.counts["AWS_ACCESS_KEY_ID"] == 1

    def test_aws_asia_key_redacted(self):
        r = Redactor()
        result, info = r.redact(f"temp_key={SAMPLE_AWS_KEY_ASIA}")
        assert SAMPLE_AWS_KEY_ASIA not in result
        assert info.counts["AWS_ACCESS_KEY_ID"] == 1

    def test_aws_no_false_positive(self):
        r = Redactor()
        _, info = r.redact("AKIANOTAVALIDKE")  # Too short
        assert info.counts["AWS_ACCESS_KEY_ID"] == 0


class TestRedactorSlack:
    """Slack token redaction."""

    def test_slack_bot_token(self):
        r = Redactor()
        result, info = r.redact(f"token: {SAMPLE_SLACK_BOT}")
        assert SAMPLE_SLACK_BOT not in result
        assert "[REDACTED:SLACK_TOKEN]" in result
        assert info.counts["SLACK_TOKEN"] == 1

    def test_slack_user_token(self):
        r = Redactor()
        result, info = r.redact(f"token: {SAMPLE_SLACK_USER}")
        assert SAMPLE_SLACK_USER not in result
        assert info.counts["SLACK_TOKEN"] == 1


class TestRedactorGitHub:
    """GitHub classic token redaction."""

    def test_github_token(self):
        r = Redactor()
        result, info = r.redact(f"GH_TOKEN={SAMPLE_GITHUB}")
        assert SAMPLE_GITHUB not in result
        assert "[REDACTED:GITHUB_TOKEN]" in result
        assert info.counts["GITHUB_TOKEN"] == 1

    def test_github_no_false_positive(self):
        r = Redactor()
        _, info = r.redact("ghp_short")  # Too short
        assert info.counts["GITHUB_TOKEN"] == 0


class TestRedactorMultiPattern:
    """Multiple patterns in same text."""

    def test_multiple_types(self):
        text = f"key={SAMPLE_AWS_KEY}\ntoken={SAMPLE_SLACK_BOT}\n{SAMPLE_PEM}"
        r = Redactor()
        result, info = r.redact(text)
        assert SAMPLE_AWS_KEY not in result
        assert SAMPLE_SLACK_BOT not in result
        assert "-----BEGIN" not in result
        assert info.applied
        assert info.counts["PEM"] == 1
        assert info.counts["AWS_ACCESS_KEY_ID"] == 1
        assert info.counts["SLACK_TOKEN"] == 1

    def test_multiple_same_type(self):
        # AWS keys are 4-char prefix + 16 uppercase alphanums = 20 total
        text = f"k1={SAMPLE_AWS_KEY} k2=AKIAIOSFODNN7EXAMPL2"
        r = Redactor()
        result, info = r.redact(text)
        assert info.counts["AWS_ACCESS_KEY_ID"] == 2


class TestRedactorDeterminism:
    """Redaction must be deterministic."""

    def test_idempotent(self):
        """Redacting already-redacted text should not change it."""
        r = Redactor()
        text = f"key={SAMPLE_AWS_KEY}"
        result1, info1 = r.redact(text)
        result2, info2 = r.redact(result1)
        assert result1 == result2
        assert info2.counts["AWS_ACCESS_KEY_ID"] == 0

    def test_idempotent_all_patterns(self):
        """All replacement strings must be inert to all patterns."""
        r = Redactor()
        # Redact one of each type
        text = (
            f"{SAMPLE_PEM}\n"
            f"key={SAMPLE_AWS_KEY}\n"
            f"token={SAMPLE_SLACK_BOT}\n"
            f"gh={SAMPLE_GITHUB}"
        )
        result1, info1 = r.redact(text)
        assert info1.applied
        # Second pass must find zero matches
        result2, info2 = r.redact(result1)
        assert result1 == result2
        assert not info2.applied
        assert all(v == 0 for v in info2.counts.values())

    def test_replacement_strings_dont_match_patterns(self):
        """Explicitly verify replacement tags are inert to every regex."""
        tags = [
            "[REDACTED:PEM:abcdef012345]",
            "[REDACTED:AWS_ACCESS_KEY_ID]",
            "[REDACTED:SLACK_TOKEN]",
            "[REDACTED:GITHUB_TOKEN]",
        ]
        for pattern in DEFAULT_PATTERNS:
            for tag in tags:
                assert pattern.regex.search(tag) is None, (
                    f"Pattern {pattern.name!r} matched replacement tag {tag!r}"
                )

    def test_deterministic_across_calls(self):
        r = Redactor()
        text = f"{SAMPLE_PEM}\n{SAMPLE_AWS_KEY}"
        result1, _ = r.redact(text)
        result2, _ = r.redact(text)
        assert result1 == result2


class TestRedactorNoMatch:
    """Clean text should pass through unchanged."""

    def test_no_secrets(self):
        text = "Hello world\nThis is normal output\nexit code 0"
        r = Redactor()
        result, info = r.redact(text)
        assert result == text
        assert not info.applied
        assert all(v == 0 for v in info.counts.values())

    def test_empty_string(self):
        r = Redactor()
        result, info = r.redact("")
        assert result == ""
        assert not info.applied


class TestRedactorWarnings:
    """Redaction warnings for edge cases."""

    def test_partial_pem_warning(self):
        """BEGIN without END should trigger PEM_PARTIAL warning."""
        text = "-----BEGIN RSA PRIVATE KEY-----\nMIIE...(truncated)"
        r = Redactor()
        _, info = r.redact(text)
        assert "PEM_PARTIAL" in info.warnings

    def test_no_partial_warning_when_complete(self):
        r = Redactor()
        _, info = r.redact(SAMPLE_PEM)
        assert "PEM_PARTIAL" not in info.warnings

    def test_partial_pem_no_false_positive_on_lowercase(self):
        """-----BEGIN with lowercase type should not trigger PEM_PARTIAL."""
        text = "See -----BEGIN example----- for details"
        r = Redactor()
        _, info = r.redact(text)
        assert "PEM_PARTIAL" not in info.warnings

    def test_partial_pem_no_false_positive_on_bare_word(self):
        """Normal text mentioning BEGIN should not trigger."""
        text = "-----BEGIN something here"
        r = Redactor()
        _, info = r.redact(text)
        assert "PEM_PARTIAL" not in info.warnings

    def test_binary_like_warning(self):
        text = "some output\x00with nuls"
        r = Redactor()
        _, info = r.redact(text)
        assert "BINARY_LIKE_OUTPUT" in info.warnings

    def test_binary_like_warning_from_raw_bytes(self):
        """BINARY_LIKE_OUTPUT should detect NUL in raw_bytes."""
        text = "clean decoded text"
        raw = b"clean decoded text\x00trailing binary"
        r = Redactor()
        _, info = r.redact(text, raw_bytes=raw)
        assert "BINARY_LIKE_OUTPUT" in info.warnings

    def test_no_binary_warning_when_raw_bytes_clean(self):
        """No warning when raw_bytes has no NUL."""
        text = "clean text"
        raw = b"clean text"
        r = Redactor()
        _, info = r.redact(text, raw_bytes=raw)
        assert "BINARY_LIKE_OUTPUT" not in info.warnings


# ---------------------------------------------------------------------------
# Integration: engine redacts CmdResult
# ---------------------------------------------------------------------------


class TestEngineRedaction:
    """Engine's _redact_cmd_result applies redaction to CmdResult."""

    def test_cmd_result_stdout_redacted(self):
        """Simulate what the engine does: create Redactor, apply to CmdResult."""
        from operator_core.redaction import Redactor

        redactor = Redactor()
        result = CmdResult(
            success=True,
            exit_code=0,
            stdout=f"output: {SAMPLE_AWS_KEY}",
            stderr="",
            duration_ms=100,
        )

        # Apply redaction (same logic as engine._redact_cmd_result)
        if result.stdout:
            result.stdout, info = redactor.redact(result.stdout)
        assert "[REDACTED:AWS_ACCESS_KEY_ID]" in result.stdout
        assert SAMPLE_AWS_KEY not in result.stdout

    def test_cmd_result_stderr_redacted(self):
        from operator_core.redaction import Redactor

        redactor = Redactor()
        result = CmdResult(
            success=False,
            exit_code=1,
            stdout="",
            stderr=f"error: leaked {SAMPLE_SLACK_BOT}",
            duration_ms=50,
        )

        if result.stderr:
            result.stderr, info = redactor.redact(result.stderr)
        assert "[REDACTED:SLACK_TOKEN]" in result.stderr
        assert SAMPLE_SLACK_BOT not in result.stderr

    def test_cmd_result_both_streams(self):
        from operator_core.redaction import Redactor

        redactor = Redactor()
        result = CmdResult(
            success=True,
            exit_code=0,
            stdout=f"key={SAMPLE_AWS_KEY}",
            stderr=f"debug: {SAMPLE_SLACK_BOT}",
            duration_ms=100,
        )

        counts: dict[str, int] = {}
        if result.stdout:
            result.stdout, si = redactor.redact(result.stdout)
            for k, v in si.counts.items():
                counts[k] = counts.get(k, 0) + v
        if result.stderr:
            result.stderr, si = redactor.redact(result.stderr)
            for k, v in si.counts.items():
                counts[k] = counts.get(k, 0) + v

        assert counts["AWS_ACCESS_KEY_ID"] == 1
        assert counts["SLACK_TOKEN"] == 1
        assert SAMPLE_AWS_KEY not in result.stdout
        assert SAMPLE_SLACK_BOT not in result.stderr


# ---------------------------------------------------------------------------
# Verify event fields
# ---------------------------------------------------------------------------


class TestToolResultEventRedactionFields:
    """ToolResultEvent should accept redaction metadata."""

    def test_event_with_redaction_fields(self):
        from operator_core.events import ToolResultEvent

        ev = ToolResultEvent(
            run_id="test",
            tool_call_id="tc_1",
            tool="run_cmd",
            success=True,
            result_summary="test",
            duration_ms=100.0,
            truncated=False,
            redaction_applied=True,
            redaction_counts={"PEM": 1, "AWS_ACCESS_KEY_ID": 0},
            redaction_warnings=["PEM_PARTIAL"],
        )
        data = ev.model_dump(exclude_none=True)
        assert data["redaction_applied"] is True
        assert data["redaction_counts"]["PEM"] == 1
        assert "PEM_PARTIAL" in data["redaction_warnings"]

    def test_event_without_redaction_fields(self):
        from operator_core.events import ToolResultEvent

        ev = ToolResultEvent(
            run_id="test",
            tool_call_id="tc_1",
            tool="run_cmd",
            success=True,
            result_summary="test",
            duration_ms=100.0,
            truncated=False,
        )
        data = ev.model_dump(exclude_none=True)
        assert "redaction_applied" not in data
        assert "redaction_counts" not in data
        assert "redaction_warnings" not in data


# ---------------------------------------------------------------------------
# Hash function
# ---------------------------------------------------------------------------


class TestHash12:
    def test_length(self):
        assert len(_hash12("test")) == 12

    def test_hex_chars(self):
        h = _hash12("test")
        assert all(c in "0123456789abcdef" for c in h)

    def test_deterministic(self):
        assert _hash12("same") == _hash12("same")

    def test_different_inputs(self):
        assert _hash12("a") != _hash12("b")
