"""Tests for repair hints."""

from operator_core.engine.repair_hints import REPAIR_HINTS, format_error_with_hint


class TestRepairHints:
    """Test repair hint formatting."""

    def test_path_escape_hint(self):
        """Test PATH_ESCAPE includes actionable hint."""
        result = format_error_with_hint(
            "PATH_ESCAPE",
            "Colon not allowed (blocks ADS and drive paths)"
        )

        assert "ERROR_CODE: PATH_ESCAPE" in result
        assert "MESSAGE: Colon not allowed" in result
        assert "HINT:" in result
        assert "workspace-relative" in result.lower()
        assert "VALID:" in result
        assert "INVALID:" in result

    def test_unknown_error_code_no_hint(self):
        """Test unknown error codes still format correctly."""
        result = format_error_with_hint(
            "SOME_NEW_ERROR",
            "Something went wrong"
        )

        assert "ERROR_CODE: SOME_NEW_ERROR" in result
        assert "MESSAGE: Something went wrong" in result
        # No hint for unknown codes
        assert "HINT:" not in result

    def test_all_defined_hints_have_examples(self):
        """Test all defined hints have valid/invalid examples."""
        for code, hint in REPAIR_HINTS.items():
            assert hint.hint, f"{code} missing hint text"
            assert hint.valid_examples, f"{code} missing valid examples"
            assert hint.invalid_examples, f"{code} missing invalid examples"

    def test_policy_denied_hint(self):
        """Test POLICY_DENIED hint."""
        result = format_error_with_hint(
            "POLICY_DENIED",
            "Command denied by policy"
        )

        assert "HINT:" in result
        assert "policy" in result.lower()
