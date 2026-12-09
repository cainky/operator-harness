"""Telegram notifications for task completion."""

from __future__ import annotations

import asyncio
import html
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from operator_core.events import StopReason

# Optional import - gracefully handle if not installed
try:
    from telegram_alert import ConfigError, TelegramAlert, TelegramAlertError

    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    TelegramAlert = None  # type: ignore[misc, assignment]
    ConfigError = Exception  # type: ignore[misc, assignment]
    TelegramAlertError = Exception  # type: ignore[misc, assignment]


class Notifier:
    """Sends notifications for task events."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and TELEGRAM_AVAILABLE
        self._alert: TelegramAlert | None = None

    async def _get_alert(self) -> TelegramAlert | None:
        """Lazy-load the Telegram alert client."""
        if not self.enabled:
            return None
        if self._alert is None:
            try:
                self._alert = TelegramAlert()
            except ConfigError:
                # Telegram not configured - disable silently
                self.enabled = False
                return None
        return self._alert

    async def notify_run_complete(
        self,
        run_id: str,
        stop_reason: StopReason,
        total_steps: int,
        total_tool_calls: int,
        wall_time_s: float,
        final_message: str | None = None,
    ) -> bool:
        """Send notification when a run completes. Returns True if sent."""
        alert = await self._get_alert()
        if not alert:
            return False

        # Format the message
        status_emoji = {
            "success": "\u2705",
            "needs_input": "\u23f8\ufe0f",
            "abort": "\U0001f6d1",
            "loop": "\U0001f504",
            "budget": "\u23f1\ufe0f",
            "protocol_violation": "\u26a0\ufe0f",
            "error": "\u274c",
            "user_abort": "\U0001f6ab",
        }.get(stop_reason.value if hasattr(stop_reason, "value") else str(stop_reason), "\u2753")

        run_id = html.escape(str(run_id))
        message = f"""{status_emoji} <b>Run Complete</b>

<b>Run ID:</b> <code>{run_id}</code>
<b>Status:</b> {stop_reason.value if hasattr(stop_reason, 'value') else stop_reason}
<b>Duration:</b> {wall_time_s:.1f}s
<b>Steps:</b> {total_steps}
<b>Tool Calls:</b> {total_tool_calls}"""

        if final_message:
            # Truncate if too long
            msg = html.escape(final_message[:500]) + ("..." if len(final_message) > 500 else "")
            message += f"\n\n<b>Message:</b>\n{msg}"

        try:
            await alert.send(message, parse_mode="HTML")
            return True
        except TelegramAlertError:
            return False

    async def close(self):
        """Close the notification client."""
        if self._alert:
            await self._alert.close()
            self._alert = None


def notify_run_complete_sync(
    run_id: str,
    stop_reason: StopReason,
    total_steps: int,
    total_tool_calls: int,
    wall_time_s: float,
    final_message: str | None = None,
) -> bool:
    """Synchronous wrapper for notify_run_complete."""
    notifier = Notifier()
    try:
        return asyncio.run(
            notifier.notify_run_complete(
                run_id, stop_reason, total_steps, total_tool_calls, wall_time_s, final_message
            )
        )
    finally:
        asyncio.run(notifier.close())
