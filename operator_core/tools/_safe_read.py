"""Shared error for bounded file reads."""

from __future__ import annotations


class FileTooLargeError(OSError):
    def __init__(self, size: int, max_bytes: int):
        super().__init__(f"File too large: {size} bytes (max {max_bytes})")
        self.size = size
        self.max_bytes = max_bytes
