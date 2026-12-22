"""Cross-process claims for Docker containers that are between create and start."""

from __future__ import annotations

import errno
import os
import re
import shutil
import stat
import tempfile
import time
from pathlib import Path

from operator_core.path_jail import is_reparse_point

if os.name != "nt":
    import fcntl

_CLAIM_ID = re.compile(r"^[0-9a-f]{32}$")
_LEASE_PREFIX = "operator-harness-lease-"


def lease_root(claim_id: str) -> Path:
    if not isinstance(claim_id, str) or not _CLAIM_ID.fullmatch(claim_id):
        raise ValueError("invalid Docker lease claim ID")
    return Path(tempfile.gettempdir()) / f"{_LEASE_PREFIX}{claim_id}"


class ContainerClaim:
    """An OS lock held from before `docker create` until confirmed removal.

    Docker labels carry only a random claim ID. A new runner can derive the lock
    path, and may remove a stopped `created` container only after it acquires
    this lock non-blockingly. Process exit releases the OS lock automatically.
    """

    def __init__(self, path: Path, fd: int):
        self.path = path
        self.fd = fd
        self._released = False

    @classmethod
    def create(cls, claim_id: str) -> ContainerClaim:
        root = lease_root(claim_id)
        root.mkdir(mode=0o700)
        path = root / "claim.lock"
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0)
        try:
            if os.name != "nt":
                os.chmod(root, 0o700)
            fd = os.open(path, flags, 0o600)
        except BaseException:
            try:
                root.rmdir()
            except OSError:
                pass
            raise
        try:
            os.write(fd, b"1")
            os.fsync(fd)
            cls._lock(fd)
        except Exception:
            os.close(fd)
            try:
                path.unlink()
                root.rmdir()
            except OSError:
                pass
            raise
        return cls(path, fd)

    @classmethod
    def try_acquire(cls, claim_id: str) -> ContainerClaim | None:
        """Acquire a dead owner's existing claim; return None if it is active."""
        try:
            root = lease_root(claim_id)
            if is_reparse_point(root) or not root.is_dir():
                return None
            path = root / "claim.lock"
            if is_reparse_point(path):
                return None
            info = path.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return None
            flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(path, flags)
            opened = os.fstat(fd)
            if not os.path.samestat(info, opened) or not stat.S_ISREG(opened.st_mode):
                os.close(fd)
                return None
            deadline = time.monotonic() + (0.05 if os.name == "nt" else 0)
            while True:
                try:
                    cls._lock(fd)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        os.close(fd)
                        return None
                    time.sleep(0.005)
            return cls(path, fd)
        except (OSError, ValueError):
            return None

    @staticmethod
    def _lock(fd: int) -> None:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def _unlock(fd: int) -> None:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            return
        fcntl.flock(fd, fcntl.LOCK_UN)

    def release(self, *, remove: bool = False) -> None:
        if not self._released:
            self._released = True
            try:
                self._unlock(self.fd)
            except OSError as exc:
                if exc.errno not in (errno.EBADF, errno.EINVAL):
                    raise
            finally:
                os.close(self.fd)
        if remove:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            try:
                self.path.parent.rmdir()
            except OSError:
                pass


def remove_lease_root(claim_id: str) -> bool:
    """Remove a dead lease directory; return whether removal was confirmed."""
    try:
        root = lease_root(claim_id)
        if is_reparse_point(root):
            return False
        shutil.rmtree(root)
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False
    return True
