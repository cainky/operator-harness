"""Make sure no process outlives the command that started it.

Windows: the child is started suspended, put in a Job Object with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``, then resumed, so every descendant it ever
creates is in the job. ``ProcessTree.kill_all()`` terminates the job. This also
catches grandchildren that detached from the console (``CREATE_NEW_PROCESS_GROUP``,
``DETACHED_PROCESS``) or whose parent already exited, which ``taskkill /T`` misses.

Unix: the child leads a new session; ``kill_all()`` SIGKILLs its original process
group. A descendant can leave that group with ``setpgid()`` or leave the session
with ``setsid()``, so this is cleanup support, not an OS containment boundary.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time

CREATE_SUSPENDED = 0x00000004


class ProcessTreeSetupError(OSError):
    """A child could not be started with the required process-tree containment."""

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

    class _BasicAccounting(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", ctypes.c_longlong),
            ("TotalKernelTime", ctypes.c_longlong),
            ("ThisPeriodTotalUserTime", ctypes.c_longlong),
            ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    _JobObjectExtendedLimitInformation = 9
    _JobObjectBasicAccountingInformation = 1
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JOB_CLEANUP_TIMEOUT_S = 5.0

    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD)]
    _kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = ctypes.c_long


class ProcessTree:
    """Owns every process descended from one Popen child."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self._lock = threading.Lock()
        self.proc = proc
        self._job = None
        self._cleanup_confirmed = True
        if sys.platform == "win32":
            self._job = self._make_job(proc)
            if self._job is None:
                raise ProcessTreeSetupError(
                    "could not assign suspended child to a kill-on-close Job Object"
                )
            # The child was created suspended, so it cannot execute before it is
            # attached to the job. Refuse to run it if resuming fails.
            status = _ntdll.NtResumeProcess(int(proc._handle))  # type: ignore[attr-defined]
            if status < 0:
                self.kill_all()
                raise ProcessTreeSetupError(
                    f"NtResumeProcess failed with NTSTATUS {status:#x}"
                )

    @property
    def contained(self) -> bool:
        """Whether a Windows job or POSIX process-group cleanup boundary was set up.

        POSIX descendants can leave the group with ``setpgid()`` or the session
        with ``setsid()``.
        """
        with self._lock:
            return self._job is not None if sys.platform == "win32" else True

    @property
    def cleanup_confirmed(self) -> bool:
        """Whether the last Windows cleanup attempt confirmed job termination."""
        with self._lock:
            return self._cleanup_confirmed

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

    @staticmethod
    def _wait_for_job_empty(job) -> bool:
        """Confirm all job processes have exited, not merely been signaled to exit."""
        deadline = time.monotonic() + _JOB_CLEANUP_TIMEOUT_S
        while True:
            info = _BasicAccounting()
            if not _kernel32.QueryInformationJobObject(
                job,
                _JobObjectBasicAccountingInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
                None,
            ):
                return False
            if info.ActiveProcesses == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def kill_all(self) -> list[str]:
        """Kill processes in this job or process group; return methods attempted.

        POSIX descendants that change process group or session are outside this
        cleanup boundary.
        """
        with self._lock:
            return self._kill_all_locked()

    def _kill_all_locked(self) -> list[str]:
        """Terminate the process boundary while holding the state lock."""
        methods: list[str] = []
        if sys.platform == "win32":
            if self._job is not None:
                job = self._job
                if _kernel32.TerminateJobObject(job, 1):
                    methods.append("job_terminate")
                self._cleanup_confirmed = self._wait_for_job_empty(job)
                if _kernel32.CloseHandle(job):
                    # If the job is not empty, KILL_ON_JOB_CLOSE requests a final
                    # tree-wide stop, but closing the handle cannot confirm that
                    # asynchronous termination has completed.
                    self._job = None
                    if not self._cleanup_confirmed:
                        methods.append("job_close_kill_requested")
                elif not self._cleanup_confirmed:
                    self._cleanup_confirmed = False
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
                methods.append("killpg_SIGKILL")
            except (ProcessLookupError, PermissionError):
                pass
        return methods

    def __del__(self) -> None:
        """Close any retained Windows job handle; kill-on-close remains enforced."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            job = getattr(self, "_job", None)
            if job is not None and sys.platform == "win32":
                try:
                    _kernel32.CloseHandle(job)
                    self._job = None
                except Exception:
                    pass


def popen_flags() -> tuple[int, bool]:
    """(creationflags, start_new_session) for grouped cleanup and windowless launch."""
    if sys.platform == "win32":
        return (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                | CREATE_SUSPENDED, False)
    return 0, True
