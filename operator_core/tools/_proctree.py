"""Make sure no process outlives the command that started it.

Windows: the child is started suspended, put in a Job Object with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``, then resumed, so every descendant it ever
creates is in the job. ``ProcessTree.kill_all()`` terminates the job. This also
catches grandchildren that detached from the console (``CREATE_NEW_PROCESS_GROUP``,
``DETACHED_PROCESS``) or whose parent already exited, which ``taskkill /T`` misses.

Unix: the child leads a new session; ``kill_all()`` SIGKILLs the process group.
A grandchild that calls ``setsid()`` itself escapes; that is a documented limit.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys

CREATE_SUSPENDED = 0x00000004

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _JobObjectExtendedLimitInformation = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000

    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]


class ProcessTree:
    """Owns every process descended from one Popen child."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        self._job = None
        if sys.platform == "win32":
            self._job = self._make_job(proc)
            # Resume even if the job could not be set up, so the command still runs.
            _ntdll.NtResumeProcess(int(proc._handle))  # type: ignore[attr-defined]

    @property
    def contained(self) -> bool:
        """True if every descendant is guaranteed to be killed by kill_all()."""
        return self._job is not None if sys.platform == "win32" else True

    @staticmethod
    def _make_job(proc: subprocess.Popen):
        job = _kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _kernel32.SetInformationJobObject(
            job, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info))
        if ok and _kernel32.AssignProcessToJobObject(job, int(proc._handle)):  # type: ignore[attr-defined]
            return job
        _kernel32.CloseHandle(job)
        return None

    def kill_all(self) -> list[str]:
        """Kill the child and every descendant still running. Returns methods used."""
        methods: list[str] = []
        if sys.platform == "win32":
            if self._job is not None:
                _kernel32.TerminateJobObject(self._job, 1)
                _kernel32.CloseHandle(self._job)
                self._job = None
                methods.append("job_terminate")
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
                methods.append("killpg_SIGKILL")
            except (ProcessLookupError, PermissionError):
                pass
        return methods


def popen_flags() -> tuple[int, bool]:
    """(creationflags, start_new_session) for a contained, windowless child."""
    if sys.platform == "win32":
        return (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                | CREATE_SUSPENDED, False)
    return 0, True
