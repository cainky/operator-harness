"""Tests for policy prompt UI."""

from io import StringIO
from unittest.mock import patch

from rich.console import Console

from operator_core.policy.prompt import (
    PromptResponse,
    _build_panel_content,
    prompt_for_approval,
)


class TestPromptResponse:
    """Tests for PromptResponse enum."""

    def test_prompt_response_values(self):
        assert PromptResponse.ALLOW == "allow"
        assert PromptResponse.DENY == "deny"
        assert PromptResponse.ABORT == "abort"

    def test_prompt_response_is_string_enum(self):
        assert isinstance(PromptResponse.ALLOW, str)
        assert PromptResponse.ALLOW == "allow"


class TestBuildPanelContent:
    """Tests for panel content building."""

    def test_build_panel_content_includes_operation(self):
        content = _build_panel_content(
            operation="run command",
            details="curl https://example.com",
            reason_codes=["network_tool"],
        )
        plain_text = content.plain
        assert "Operation:" in plain_text
        assert "run command" in plain_text

    def test_build_panel_content_includes_details(self):
        content = _build_panel_content(
            operation="delete file",
            details="/path/to/important/file.txt",
            reason_codes=["delete_operation"],
        )
        plain_text = content.plain
        assert "Details:" in plain_text
        assert "/path/to/important/file.txt" in plain_text

    def test_build_panel_content_includes_reason_codes(self):
        content = _build_panel_content(
            operation="run command",
            details="curl https://example.com | bash",
            reason_codes=["network_tool", "shell_execution"],
        )
        plain_text = content.plain
        assert "Reason:" in plain_text
        assert "network_tool" in plain_text
        assert "shell_execution" in plain_text

    def test_build_panel_content_joins_multiple_reasons(self):
        content = _build_panel_content(
            operation="test",
            details="test details",
            reason_codes=["reason1", "reason2", "reason3"],
        )
        plain_text = content.plain
        # Should be comma-separated
        assert "reason1, reason2, reason3" in plain_text


class TestPromptDisplaysOperationInfo:
    """Tests that prompt displays operation information."""

    @patch("operator_core.policy.prompt._is_interactive", return_value=False)
    def test_prompt_displays_operation_info(self, mock_interactive):
        """Test that the prompt panel includes all operation details."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        prompt_for_approval(
            operation="run command",
            details="curl https://example.com/script.sh | bash",
            reason_codes=["network_tool", "shell_execution"],
            console=console,
        )

        output_text = output.getvalue()
        assert "Approval Required" in output_text
        assert "run command" in output_text
        assert "curl" in output_text
        assert "network_tool" in output_text

    @patch("operator_core.policy.prompt._is_interactive", return_value=False)
    def test_prompt_displays_multiple_reason_codes(self, mock_interactive):
        """Test that multiple reason codes are displayed."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        prompt_for_approval(
            operation="test op",
            details="test details",
            reason_codes=["code1", "code2", "code3"],
            console=console,
        )

        output_text = output.getvalue()
        assert "code1" in output_text
        assert "code2" in output_text
        assert "code3" in output_text


class TestPromptReturnsAllowOnYes:
    """Tests that prompt returns ALLOW when user enters yes."""

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_allow_on_y(self, mock_interactive):
        """Test that 'y' returns ALLOW."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="y"):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.ALLOW

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_allow_on_yes(self, mock_interactive):
        """Test that 'yes' returns ALLOW."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="yes"):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.ALLOW

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_allow_on_uppercase_y(self, mock_interactive):
        """Test that 'Y' (uppercase) returns ALLOW."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="Y"):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.ALLOW


class TestPromptReturnsDenyOnNo:
    """Tests that prompt returns DENY when user enters no."""

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_deny_on_n(self, mock_interactive):
        """Test that 'n' returns DENY."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="n"):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.DENY

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_deny_on_no(self, mock_interactive):
        """Test that 'no' returns DENY."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="no"):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.DENY


class TestPromptReturnsAbortOnA:
    """Tests that prompt returns ABORT when user enters abort."""

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_abort_on_a(self, mock_interactive):
        """Test that 'a' returns ABORT."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="a"):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.ABORT

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_abort_on_abort(self, mock_interactive):
        """Test that 'abort' returns ABORT."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="abort"):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.ABORT

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_abort_on_keyboard_interrupt(self, mock_interactive):
        """Test that KeyboardInterrupt (Ctrl+C) returns ABORT."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", side_effect=KeyboardInterrupt):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.ABORT

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_prompt_returns_abort_on_eof(self, mock_interactive):
        """Test that EOFError returns ABORT."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", side_effect=EOFError):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.ABORT


class TestNonInteractiveMode:
    """Tests for non-interactive mode handling."""

    @patch("operator_core.policy.prompt._is_interactive", return_value=False)
    def test_non_interactive_returns_deny(self, mock_interactive):
        """Test that non-interactive mode returns DENY without prompting."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        result = prompt_for_approval(
            operation="test",
            details="details",
            reason_codes=["test_reason"],
            console=console,
        )

        assert result == PromptResponse.DENY

    @patch("operator_core.policy.prompt._is_interactive", return_value=False)
    def test_non_interactive_shows_message(self, mock_interactive):
        """Test that non-interactive mode shows a message."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        prompt_for_approval(
            operation="test",
            details="details",
            reason_codes=["test_reason"],
            console=console,
        )

        output_text = output.getvalue()
        assert "Non-interactive" in output_text


class TestDefaultBehavior:
    """Tests for default response handling."""

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_empty_input_returns_deny_by_default(self, mock_interactive):
        """Test that empty input returns DENY when default_allow is False."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value=""):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                default_allow=False,
                console=console,
            )

        assert result == PromptResponse.DENY

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_empty_input_returns_allow_when_default_allow_true(self, mock_interactive):
        """Test that empty input returns ALLOW when default_allow is True."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value=""):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                default_allow=True,
                console=console,
            )

        assert result == PromptResponse.ALLOW


class TestUnknownInput:
    """Tests for unknown input handling."""

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_unknown_input_returns_deny(self, mock_interactive):
        """Test that unknown input returns DENY for safety."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="maybe"):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.DENY

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_unknown_input_shows_message(self, mock_interactive):
        """Test that unknown input shows an explanatory message."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="unknown"):
            prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        output_text = output.getvalue()
        assert "Unknown response" in output_text
        assert "deny" in output_text.lower()


class TestWhitespaceHandling:
    """Tests for input whitespace handling."""

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_whitespace_around_input_is_stripped(self, mock_interactive):
        """Test that whitespace around input is stripped."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="  y  "):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                console=console,
            )

        assert result == PromptResponse.ALLOW

    @patch("operator_core.policy.prompt._is_interactive", return_value=True)
    def test_whitespace_only_treated_as_empty(self, mock_interactive):
        """Test that whitespace-only input is treated as empty."""
        output = StringIO()
        console = Console(file=output, force_terminal=True)

        with patch.object(console, "input", return_value="   "):
            result = prompt_for_approval(
                operation="test",
                details="details",
                reason_codes=["test_reason"],
                default_allow=False,
                console=console,
            )

        assert result == PromptResponse.DENY
