"""Read a workspace file without letting the file's contents control the reader.

Workspace files may be created by the model's own commands (or by a process
in the sandbox container), so a "file" can be:

- a FIFO or device: a plain open() blocks forever (and holds any lock the caller
  holds), or reads without end;
- huge: read_bytes() loads it all into the host process's memory;
- a symlink swapped in after the path was validated.

`read_regular_file` opens without following a final symlink and without blocking,
checks the open handle is a regular file, and never reads more than max_bytes + 1.
"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path


class NotRegularFileError(OSError):
    """The path is a FIFO, device, socket, directory or symlink."""


class FileTooLargeError(OSError):
    def __init__(self, size: int, max_bytes: int):
        super().__init__(f"File too large: {size} bytes (max {max_bytes})")
        self.size = size
        self.max_bytes = max_bytes


_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)  # opening a FIFO for read must not wait for a writer
    | getattr(os, "O_NOCTTY", 0)
)


def read_regular_file(path: Path, max_bytes: int) -> bytes:
    """Return the file's bytes, or raise NotRegularFileError / FileTooLargeError / OSError."""
    try:
        fd = os.open(path, _FLAGS)
    except OSError as e:
        # ELOOP from O_NOFOLLOW on a symlink
        if e.errno == errno.ELOOP:
            raise NotRegularFileError(f"Not a regular file (symlink): {path}") from e
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise NotRegularFileError(f"Not a regular file: {path}")
        if st.st_size > max_bytes:
            raise FileTooLargeError(st.st_size, max_bytes)
        chunks: list[bytes] = []
        remaining = max_bytes + 1  # the file may have grown since fstat
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > max_bytes:
            raise FileTooLargeError(len(data), max_bytes)
        return data
    finally:
        os.close(fd)
