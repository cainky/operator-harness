"""Windows device names are not workspace files.

Measured before the fix (Windows 11): write_file("CON" / "COM1" / "CONOUT$" / "aux")
reported success, but no file existed afterwards: the temp file was renamed onto
the device and the content was gone.
"""

from __future__ import annotations

import sys

import pytest

from operator_core.path_jail import PathJailError, is_windows_device_name, validate_path
from operator_core.tools.filesystem import read_file, write_file

win_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows device names")


@pytest.mark.parametrize("name", [
    "CON", "nul", "Aux", "PRN", "COM1", "lpt9", "CONIN$", "conout$", "CLOCK$",
    "NUL.txt", "aux.json", "com1.log", "con .txt", "nul.", "COM1 ", "COM¹",
])
def test_device_names_detected(name):
    assert is_windows_device_name(name)


@pytest.mark.parametrize("name", [
    "console.py", "nullable.ts", "auxiliary", "com10", "lpt", "con_fig", "a.nul", "printer",
    "my-aux.json",
])
def test_ordinary_names_not_detected(name):
    assert not is_windows_device_name(name)


@win_only
@pytest.mark.parametrize("path", ["CON", "nul", "sub/COM1", "AUX/x.txt", "conout$", "NUL.txt"])
def test_jail_refuses_device_names(tmp_path, path):
    with pytest.raises(PathJailError, match="device name"):
        validate_path(path, tmp_path)


@win_only
@pytest.mark.parametrize("name", ["CON", "COM1", "CONOUT$", "aux"])
def test_write_to_device_name_is_an_error_not_a_lost_write(tmp_path, name):
    r = write_file(name, "hello", tmp_path)
    assert not r.success
    assert list(tmp_path.iterdir()) == []


@win_only
def test_read_of_device_name_refused(tmp_path):
    r = read_file("CONIN$", tmp_path)
    assert not r.success and "device name" in (r.error_message or "")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX keeps these names")
def test_posix_allows_these_names(tmp_path):
    # The Linux kernel tree has an aux.c; these are ordinary files outside Windows.
    assert validate_path("aux.c", tmp_path).name == "aux.c"


def test_ordinary_files_still_work(tmp_path):
    assert write_file("console.py", "x = 1\n", tmp_path).success
    assert read_file("console.py", tmp_path).success
