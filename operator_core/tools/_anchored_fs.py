"""Workspace file operations anchored to no-follow directory handles on POSIX.

Windows validates and opens every directory component with OPEN_REPARSE_POINT;
path-based Windows mutations still have a residual race against a hostile process
that can rename directories between the component checks and the operation.
"""

from __future__ import annotations

import ctypes
import errno
import os
import secrets
import stat
import tempfile
from pathlib import Path


class AnchoredPath:
    def __init__(self, workspace: Path, target: Path, *, create_parents: bool = False):
        self.workspace = workspace.resolve()
        self.target = target
        try:
            self.parts = target.relative_to(self.workspace).parts
        except ValueError as exc:
            raise OSError("Path is outside workspace") from exc
        self.name = self.parts[-1] if self.parts else "."
        self.parent_parts = self.parts[:-1]
        self.fds: list[int] = []
        self.handles: list[int] = []
        try:
            self._open(create_parents)
        except Exception:
            self.close()
            raise

    def _open(self, create_parents: bool) -> None:
        if os.name == "nt":
            self._open_windows(create_parents)
            return
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.workspace, flags)
        self.fds.append(fd)
        for part in self.parent_parts:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                if not create_parents:
                    raise
                os.mkdir(part, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
            self.fds.append(child)
            fd = child

    def _open_windows(self, create_parents: bool, include_target: bool = False) -> None:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel32.CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                           wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        get_info = kernel32.GetFileInformationByHandleEx
        get_info.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        class TagInfo(ctypes.Structure):
            _fields_ = [("attributes", wintypes.DWORD), ("tag", wintypes.DWORD)]

        paths = [self.workspace]
        current = self.workspace
        for part in self.parent_parts:
            current = current / part
            paths.append(current)
        if include_target and self.parts:
            paths.append(self.target)

        for path in paths:
            handle = create(str(path), 0x80, 0x1 | 0x2, None, 3,
                            0x02000000 | 0x00200000, None)
            if handle == wintypes.HANDLE(-1).value:
                error = ctypes.get_last_error()
                if error == 2 and create_parents:
                    os.mkdir(path)
                    handle = create(str(path), 0x80, 0x1 | 0x2, None, 3,
                                    0x02000000 | 0x00200000, None)
                if handle == wintypes.HANDLE(-1).value:
                    raise ctypes.WinError(ctypes.get_last_error() or error)
            info = TagInfo()
            if not get_info(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                error = ctypes.get_last_error()
                kernel32.CloseHandle(handle)
                raise ctypes.WinError(error)
            if info.attributes & 0x400:
                kernel32.CloseHandle(handle)
                raise OSError(errno.ELOOP, "Reparse point in workspace path", str(path))
            self.handles.append(handle)

    @property
    def parent_fd(self) -> int:
        return self.fds[-1]

    def read(self, limit: int) -> bytes:
        if os.name == "nt":
            from operator_core.tools._safe_read import read_regular_file
            return read_regular_file(self.target, limit)
        fd = os.open(self.name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
                     getattr(os, "O_NONBLOCK", 0), dir_fd=self.parent_fd)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise OSError(errno.EINVAL, "Not a regular file", self.name)
            if info.st_size > limit:
                from operator_core.tools._safe_read import FileTooLargeError
                raise FileTooLargeError(info.st_size, limit)
            chunks, remaining = [], limit + 1
            while remaining:
                data = os.read(fd, min(remaining, 1 << 20))
                if not data:
                    break
                chunks.append(data)
                remaining -= len(data)
            data = b"".join(chunks)
            if len(data) > limit:
                from operator_core.tools._safe_read import FileTooLargeError
                raise FileTooLargeError(len(data), limit)
            return data
        finally:
            os.close(fd)

    def write(self, data: bytes) -> None:
        if os.name == "nt":
            self._write_windows(data)
            return
        temp = f".tmp_{secrets.token_hex(12)}.partial"
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=self.parent_fd)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.close(fd)
            fd = -1
            os.replace(temp, self.name, src_dir_fd=self.parent_fd, dst_dir_fd=self.parent_fd)
        except Exception:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(temp, dir_fd=self.parent_fd)
            except OSError:
                pass
            raise

    def _write_windows(self, data: bytes) -> None:
        fd, temp = tempfile.mkstemp(dir=self.target.parent, prefix=".tmp_", suffix=".partial")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            os.replace(temp, self.target)
        except Exception:
            try:
                os.unlink(temp)
            except OSError:
                pass
            raise

    def unlink(self) -> None:
        if os.name == "nt":
            self.target.unlink()
        else:
            os.unlink(self.name, dir_fd=self.parent_fd)

    def entries(self):
        if os.name == "nt":
            self._open_windows(False, include_target=True)
            return list(self.target.iterdir())
        if self.parts:
            fd = os.open(self.name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) |
                         getattr(os, "O_NOFOLLOW", 0), dir_fd=self.parent_fd)
            self.fds.append(fd)
        return list(os.scandir(self.fds[-1]))

    def close(self) -> None:
        for fd in reversed(self.fds):
            os.close(fd)
        self.fds.clear()
        if self.handles:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int
            for handle in reversed(self.handles):
                kernel32.CloseHandle(handle)
            self.handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def anchored_path(workspace: Path, target: Path, *, create_parents: bool = False) -> AnchoredPath:
    return AnchoredPath(workspace, target, create_parents=create_parents)
