"""Tests for Telegram notifications."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operator_core import notifications
from operator_core.events import StopReason
from operator_core.notifications import Notifier


class TestNotifierDisabled:
    """Test Notifier when disabled or unavailable."""

    def test_notifier_disabled_when_explicitly_disabled(self):
        """Notifier should be disabled when enabled=False."""
        notifier = Notifier(enabled=False)
        assert notifier.enabled is False

    @pytest.mark.asyncio
    async def test_notify_returns_false_when_disabled(self):
        """notify_run_complete should return False when disabled."""
        notifier = Notifier(enabled=False)
        result = await notifier.notify_run_complete(
            run_id="test-123",
            stop_reason=StopReason.SUCCESS,
            total_steps=5,
            total_tool_calls=10,
            wall_time_s=30.0,
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_get_alert_returns_none_when_disabled(self):
        """_get_alert should return None when disabled."""
        notifier = Notifier(enabled=False)
        alert = await notifier._get_alert()
        assert alert is None


class TestNotifierWithMockedTelegram:
    """Test Notifier with mocked Telegram client."""

    @pytest.mark.asyncio
    async def test_notify_run_complete_success(self):
        """Test successful notification."""
        mock_alert = AsyncMock()
        mock_alert.send = AsyncMock()

        with patch.object(notifications, "TELEGRAM_AVAILABLE", True):
            with patch.object(notifications, "TelegramAlert", return_value=mock_alert):
                notifier = Notifier(enabled=True)
                notifier.enabled = True  # Force enabled

                # Manually set the alert to bypass _get_alert
                notifier._alert = mock_alert

                result = await notifier.notify_run_complete(
                    run_id="run-abc123",
                    stop_reason=StopReason.SUCCESS,
                    total_steps=10,
                    total_tool_calls=25,
                    wall_time_s=120.5,
                )

                assert result is True
                mock_alert.send.assert_called_once()
                call_args = mock_alert.send.call_args
                message = call_args[0][0]

                # Verify message content
                assert "Run Complete" in message
                assert "run-abc123" in message
                assert "success" in message
                assert "120.5s" in message
                assert "10" in message
                assert "25" in message

    @pytest.mark.asyncio
    async def test_notify_with_final_message(self):
        """Test notification includes final message."""
        mock_alert = AsyncMock()
        mock_alert.send = AsyncMock()

        notifier = Notifier(enabled=True)
        notifier.enabled = True
        notifier._alert = mock_alert

        await notifier.notify_run_complete(
            run_id="run-123",
            stop_reason=StopReason.NEEDS_INPUT,
            total_steps=5,
            total_tool_calls=3,
            wall_time_s=10.0,
            final_message="Please provide API key",
        )

        message = mock_alert.send.call_args[0][0]
        assert "Please provide API key" in message
        assert "<b>Message:</b>" in message

    @pytest.mark.asyncio
    async def test_notify_truncates_long_message(self):
        """Test that long final messages are truncated."""
        mock_alert = AsyncMock()
        mock_alert.send = AsyncMock()

        notifier = Notifier(enabled=True)
        notifier.enabled = True
        notifier._alert = mock_alert

        long_message = "x" * 600

        await notifier.notify_run_complete(
            run_id="run-123",
            stop_reason=StopReason.SUCCESS,
            total_steps=1,
            total_tool_calls=1,
            wall_time_s=1.0,
            final_message=long_message,
        )

        message = mock_alert.send.call_args[0][0]
        # Should be truncated to 500 chars + "..."
        assert "..." in message
        assert len(long_message) > 500

    @pytest.mark.asyncio
    async def test_notify_handles_telegram_error(self):
        """Test graceful handling of Telegram errors."""
        mock_alert = AsyncMock()

        # Create a mock error class
        class MockTelegramError(Exception):
            pass

        mock_alert.send = AsyncMock(side_effect=MockTelegramError("Send failed"))

        with patch.object(notifications, "TelegramAlertError", MockTelegramError):
            notifier = Notifier(enabled=True)
            notifier.enabled = True
            notifier._alert = mock_alert

            result = await notifier.notify_run_complete(
                run_id="run-123",
                stop_reason=StopReason.ERROR,
                total_steps=1,
                total_tool_calls=1,
                wall_time_s=1.0,
            )

            assert result is False

    @pytest.mark.asyncio
    async def test_close_clears_alert(self):
        """Test that close() clears the alert client."""
        mock_alert = AsyncMock()
        mock_alert.close = AsyncMock()

        notifier = Notifier(enabled=True)
        notifier._alert = mock_alert

        await notifier.close()

        mock_alert.close.assert_called_once()
        assert notifier._alert is None


class TestMessageFormatting:
    """Test message formatting for different stop reasons."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stop_reason,expected_emoji",
        [
            (StopReason.SUCCESS, "\u2705"),
            (StopReason.NEEDS_INPUT, "\u23f8\ufe0f"),
            (StopReason.ABORT, "\U0001f6d1"),
            (StopReason.LOOP, "\U0001f504"),
            (StopReason.BUDGET, "\u23f1\ufe0f"),
            (StopReason.PROTOCOL_VIOLATION, "\u26a0\ufe0f"),
            (StopReason.ERROR, "\u274c"),
            (StopReason.USER_ABORT, "\U0001f6ab"),
        ],
    )
    async def test_stop_reason_emoji(self, stop_reason, expected_emoji):
        """Test that each stop reason gets the correct emoji."""
        mock_alert = AsyncMock()
        mock_alert.send = AsyncMock()

        notifier = Notifier(enabled=True)
        notifier.enabled = True
        notifier._alert = mock_alert

        await notifier.notify_run_complete(
            run_id="run-123",
            stop_reason=stop_reason,
            total_steps=1,
            total_tool_calls=1,
            wall_time_s=1.0,
        )

        message = mock_alert.send.call_args[0][0]
        assert message.startswith(expected_emoji)


class TestConfigError:
    """Test handling of configuration errors."""

    @pytest.mark.asyncio
    async def test_config_error_disables_notifier(self):
        """Test that ConfigError disables the notifier."""

        class MockConfigError(Exception):
            pass

        mock_telegram_class = MagicMock(side_effect=MockConfigError("No config"))

        with patch.object(notifications, "TELEGRAM_AVAILABLE", True):
            with patch.object(notifications, "TelegramAlert", mock_telegram_class):
                with patch.object(notifications, "ConfigError", MockConfigError):
                    notifier = Notifier(enabled=True)
                    notifier.enabled = True  # Force enabled for test

                    alert = await notifier._get_alert()

                    assert alert is None
                    assert notifier.enabled is False
