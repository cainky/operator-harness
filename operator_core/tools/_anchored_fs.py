"""Workspace file operations anchored to no-follow directory handles."""

from __future__ import annotations

import ctypes
import errno
import os
import secrets
import stat
from pathlib import Path
from types import SimpleNamespace


class AnchoredPath:
    def __init__(self, workspace: Path, target: Path, *, create_parents: bool = False):
        # Keep the configured root's lexical absolute path. Resolving it here
        # would silently accept a root/ancestor symlink installed after setup.
        self.workspace = Path(os.path.abspath(workspace))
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
        fd = os.open(self.workspace.anchor or "/", flags)
        self.fds.append(fd)
        for part in self.workspace.parts[1:]:
            fd = os.open(part, flags, dir_fd=fd)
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
        get_info = kernel32.GetFileInformationByHandleEx
        get_info.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        class TagInfo(ctypes.Structure):
            _fields_ = [("attributes", wintypes.DWORD), ("tag", wintypes.DWORD)]

        workspace_name = self.workspace.anchor
        nt_workspace_name = (
            "\\??\\UNC\\" + workspace_name.lstrip("\\")
            if workspace_name.startswith("\\\\")
            else "\\??\\" + workspace_name
        )
        root = self._nt_open(None, nt_workspace_name,
                             0x1 | 0x20 | 0x80 | 0x100000, 0x1 | 0x2, 1,
                             0x1 | 0x00200000 | 0x20)
        self.handles.append(root)
        info = TagInfo()
        if not get_info(root, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.attributes & 0x400:
            raise OSError(errno.ELOOP, "Workspace root is a reparse point", str(self.workspace))

        workspace_components = list(self.workspace.parts[1:])
        components = workspace_components + list(self.parent_parts)
        if include_target and self.parts:
            components.append(self.name)
        parent = root
        for index, part in enumerate(components):
            is_workspace_component = index < len(workspace_components)
            is_parent = not is_workspace_component and index - len(workspace_components) < len(self.parent_parts)
            try:
                handle = self._nt_open(parent, part, 0x1 | 0x20 | 0x80 | 0x100000,
                                       0x1 | 0x2, 3 if create_parents and is_parent else 1,
                                       0x1 | 0x00200000 | 0x20)
            except OSError:
                raise
            info = TagInfo()
            if not get_info(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                error = ctypes.get_last_error()
                kernel32.CloseHandle(handle)
                raise ctypes.WinError(error)
            if info.attributes & 0x400:
                kernel32.CloseHandle(handle)
                raise OSError(errno.ELOOP, "Reparse point in workspace path", part)
            self.handles.append(handle)
            parent = handle

    @staticmethod
    def _nt_open(parent, name: str, access: int, share: int, disposition: int, options: int):
        from ctypes import wintypes

        class UnicodeString(ctypes.Structure):
            _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                        ("Buffer", wintypes.LPWSTR)]
        class ObjectAttributes(ctypes.Structure):
            _fields_ = [("Length", wintypes.ULONG), ("RootDirectory", wintypes.HANDLE),
                        ("ObjectName", ctypes.POINTER(UnicodeString)), ("Attributes", wintypes.ULONG),
                        ("SecurityDescriptor", wintypes.LPVOID),
                        ("SecurityQualityOfService", wintypes.LPVOID)]
        class IoStatusBlock(ctypes.Structure):
            _fields_ = [("Status", ctypes.c_void_p), ("Information", ctypes.c_size_t)]

        buffer = ctypes.create_unicode_buffer(name)
        byte_length = len(name.encode("utf-16-le"))
        unicode_name = UnicodeString(byte_length, byte_length,
                                     ctypes.cast(buffer, wintypes.LPWSTR))
        attrs = ObjectAttributes(ctypes.sizeof(ObjectAttributes), parent,
                                 ctypes.pointer(unicode_name), 0x40, None, None)
        iosb = IoStatusBlock()
        handle = wintypes.HANDLE()
        ntdll = ctypes.WinDLL("ntdll")
        create = ntdll.NtCreateFile
        create.argtypes = [ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD,
                           ctypes.POINTER(ObjectAttributes), ctypes.POINTER(IoStatusBlock),
                           ctypes.c_void_p, wintypes.ULONG, wintypes.ULONG, wintypes.ULONG,
                           wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG]
        create.restype = ctypes.c_long
        status = create(ctypes.byref(handle), access, ctypes.byref(attrs), ctypes.byref(iosb),
                        None, 0, share, disposition, options, None, 0)
        if status < 0:
            to_dos = ntdll.RtlNtStatusToDosError
            to_dos.argtypes = [ctypes.c_long]
            to_dos.restype = wintypes.ULONG
            raise ctypes.WinError(to_dos(status))
        return handle.value

    @property
    def parent_fd(self) -> int:
        return self.fds[-1]

    def read(self, limit: int) -> bytes:
        if os.name == "nt":
            return self._read_windows(limit)
        fd = os.open(self.name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
                     getattr(os, "O_NONBLOCK", 0), dir_fd=self.parent_fd)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise OSError(errno.EINVAL, "Not a regular file", self.name)
            if info.st_nlink > 1:
                raise OSError(errno.EMLINK, "Hard-linked files are not allowed", self.name)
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

    def _read_windows(self, limit: int) -> bytes:
        from ctypes import wintypes

        from operator_core.tools._safe_read import FileTooLargeError

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_info = kernel32.GetFileInformationByHandleEx
        get_info.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        get_size = kernel32.GetFileSizeEx
        get_size.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong)]
        get_size.restype = wintypes.BOOL
        read_file = kernel32.ReadFile
        read_file.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        read_file.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        class TagInfo(ctypes.Structure):
            _fields_ = [("attributes", wintypes.DWORD), ("tag", wintypes.DWORD)]

        class StandardInfo(ctypes.Structure):
            _fields_ = [
                ("allocation_size", ctypes.c_longlong),
                ("end_of_file", ctypes.c_longlong),
                ("number_of_links", wintypes.DWORD),
                ("delete_pending", wintypes.BOOLEAN),
                ("directory", wintypes.BOOLEAN),
            ]

        handle = self._nt_open(self.handles[-1], self.name, 0x80000000 | 0x100000,
                               0x1 | 0x2, 1, 0x40 | 0x00200000 | 0x20)
        try:
            info = TagInfo()
            if not get_info(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            if info.attributes & (0x400 | 0x10):
                raise OSError(errno.EINVAL, "Not a regular file", self.name)
            standard = StandardInfo()
            if not get_info(handle, 1, ctypes.byref(standard), ctypes.sizeof(standard)):
                raise ctypes.WinError(ctypes.get_last_error())
            if standard.number_of_links > 1:
                raise OSError(errno.EMLINK, "Hard-linked files are not allowed", self.name)
            size = ctypes.c_longlong()
            if not get_size(handle, ctypes.byref(size)):
                raise ctypes.WinError(ctypes.get_last_error())
            if size.value > limit:
                raise FileTooLargeError(size.value, limit)
            chunks, remaining = [], limit + 1
            while remaining:
                amount = min(remaining, 1 << 20)
                buffer = ctypes.create_string_buffer(amount)
                count = wintypes.DWORD()
                if not read_file(handle, buffer, amount, ctypes.byref(count), None):
                    error = ctypes.get_last_error()
                    if error == 38:  # ERROR_HANDLE_EOF
                        break
                    raise ctypes.WinError(error)
                if not count.value:
                    break
                chunks.append(buffer.raw[:count.value])
                remaining -= count.value
            data = b"".join(chunks)
            if len(data) > limit:
                raise FileTooLargeError(len(data), limit)
            return data
        finally:
            kernel32.CloseHandle(handle)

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
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        write_file = kernel32.WriteFile
        write_file.argtypes = [wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        write_file.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        temp = f".tmp_{secrets.token_hex(12)}.partial"
        handle = self._nt_open(self.handles[-1], temp,
                               0x2 | 0x10000 | 0x100000, 0x1 | 0x2,
                               2, 0x40 | 0x00200000 | 0x20)
        try:
            offset = 0
            while offset < len(data):
                block = data[offset:offset + (1 << 20)]
                buffer = ctypes.create_string_buffer(block)
                written = wintypes.DWORD()
                if not write_file(handle, buffer, len(block), ctypes.byref(written), None):
                    raise ctypes.WinError(ctypes.get_last_error())
                if not written.value:
                    raise OSError("Short write")
                offset += written.value

            class RenameInfo(ctypes.Structure):
                _fields_ = [("ReplaceIfExists", wintypes.BOOLEAN),
                            ("Padding", ctypes.c_byte * (ctypes.sizeof(ctypes.c_void_p) - 1)),
                            ("RootDirectory", wintypes.HANDLE), ("FileNameLength", wintypes.DWORD),
                            ("FileName", wintypes.WCHAR * len(self.name))]

            padding = (ctypes.c_byte * (ctypes.sizeof(ctypes.c_void_p) - 1))()
            rename = RenameInfo(1, padding, self.handles[-1],
                                len(self.name.encode("utf-16-le")), self.name)
            self._nt_set_info(handle, ctypes.byref(rename), ctypes.sizeof(rename), 10)
        except Exception:
            try:
                class DispositionInfo(ctypes.Structure):
                    _fields_ = [("DeleteFile", wintypes.BOOLEAN)]

                delete = DispositionInfo(1)
                self._nt_set_info(handle, ctypes.byref(delete), ctypes.sizeof(delete), 13)
            except OSError:
                pass
            raise
        finally:
            kernel32.CloseHandle(handle)

    def unlink(self) -> None:
        if os.name == "nt":
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = self._nt_open(self.handles[-1], self.name,
                                   0x10000 | 0x100000, 0x1 | 0x2,
                                   1, 0x00200000 | 0x20)
            try:
                class DispositionInfo(ctypes.Structure):
                    _fields_ = [("DeleteFile", wintypes.BOOLEAN)]

                delete = DispositionInfo(1)
                self._nt_set_info(handle, ctypes.byref(delete), ctypes.sizeof(delete), 13)
            finally:
                kernel32.CloseHandle(handle)
        else:
            os.unlink(self.name, dir_fd=self.parent_fd)

    @staticmethod
    def _nt_set_info(handle, buffer, size: int, information_class: int) -> None:
        from ctypes import wintypes

        class IoStatusBlock(ctypes.Structure):
            _fields_ = [("Status", ctypes.c_void_p), ("Information", ctypes.c_size_t)]

        iosb = IoStatusBlock()
        ntdll = ctypes.WinDLL("ntdll")
        set_info = ntdll.NtSetInformationFile
        set_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(IoStatusBlock),
                             wintypes.LPVOID, wintypes.ULONG, ctypes.c_int]
        set_info.restype = ctypes.c_long
        status = set_info(handle, ctypes.byref(iosb), buffer, size, information_class)
        if status < 0:
            to_dos = ntdll.RtlNtStatusToDosError
            to_dos.argtypes = [ctypes.c_long]
            to_dos.restype = wintypes.ULONG
            raise ctypes.WinError(to_dos(status))

    def entries(self):
        if os.name == "nt":
            self._open_windows(False, include_target=True)
            return self._entries_windows(self.handles[-1])
        if self.parts:
            fd = os.open(self.name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) |
                         getattr(os, "O_NOFOLLOW", 0), dir_fd=self.parent_fd)
            self.fds.append(fd)
        return self._entries_posix(self.fds[-1])

    @staticmethod
    def _entries_posix(fd):
        with os.scandir(fd) as entries:
            yield from entries

    @staticmethod
    def _entries_windows(handle):
        from ctypes import wintypes

        class IoStatusBlock(ctypes.Structure):
            _fields_ = [("Status", ctypes.c_void_p), ("Information", ctypes.c_size_t)]

        ntdll = ctypes.WinDLL("ntdll")
        query = ntdll.NtQueryDirectoryFile
        query.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.POINTER(IoStatusBlock), ctypes.c_void_p, wintypes.ULONG,
                          ctypes.c_int, wintypes.BOOLEAN, ctypes.c_void_p, wintypes.BOOLEAN]
        query.restype = ctypes.c_long
        status_block = IoStatusBlock()
        buffer = ctypes.create_string_buffer(65536)
        restart = True
        while True:
            status = query(handle, None, None, None, ctypes.byref(status_block), buffer,
                           len(buffer), 1, False, None, restart)
            restart = False
            if status == -2147483642:  # STATUS_NO_MORE_FILES
                break
            if status < 0 and status != -2147483643:  # STATUS_BUFFER_OVERFLOW
                to_dos = ntdll.RtlNtStatusToDosError
                to_dos.argtypes = [ctypes.c_long]
                to_dos.restype = wintypes.ULONG
                raise ctypes.WinError(to_dos(status))
            offset = 0
            while offset < status_block.Information:
                next_offset = ctypes.c_uint32.from_buffer(buffer, offset).value
                size = ctypes.c_int64.from_buffer(buffer, offset + 40).value
                attrs = ctypes.c_uint32.from_buffer(buffer, offset + 56).value
                name_length = ctypes.c_uint32.from_buffer(buffer, offset + 60).value
                name = bytes(buffer[offset + 64:offset + 64 + name_length]).decode("utf-16-le")
                if name not in {".", ".."}:
                    mode = stat.S_IFDIR if attrs & 0x10 else stat.S_IFREG
                    yield _WindowsEntry(name, mode, size)
                if not next_offset:
                    break
                offset += next_offset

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


class _WindowsEntry:
    def __init__(self, name: str, mode: int, size: int):
        self.name = name
        self._mode = mode
        self._size = size

    def stat(self, *, follow_symlinks: bool = True):
        return SimpleNamespace(st_mode=self._mode, st_size=self._size)
