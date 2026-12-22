"""Tests for filesystem tools."""

import pytest

from operator_core.sensitive import SensitivePathChecker
from operator_core.tools.filesystem import (
    FILE_NOT_FOUND,
    HASH_MISMATCH,
    IS_DIRECTORY,
    NOT_A_DIRECTORY,
    NOT_FOUND,
    PATCH_FAILED,
    PATH_ESCAPE,
    TOO_LARGE,
    UNSUPPORTED_ENCODING,
    _compute_hash,
    _detect_line_endings,
    apply_patch,
    delete_file,
    list_dir,
    read_file,
    write_file,
)


class TestHelpers:
    """Tests for helper functions."""

    def test_compute_hash_returns_12_chars(self):
        """Hash should be 12 hex characters."""
        result = _compute_hash(b"hello world")
        assert len(result) == 12
        assert all(c in "0123456789abcdef" for c in result)

    def test_compute_hash_deterministic(self):
        """Same input should give same hash."""
        assert _compute_hash(b"test") == _compute_hash(b"test")

    def test_compute_hash_different_inputs(self):
        """Different inputs should give different hashes."""
        assert _compute_hash(b"test1") != _compute_hash(b"test2")

    def test_detect_line_endings_lf(self):
        """Should detect Unix line endings."""
        assert _detect_line_endings(b"line1\nline2\n") == "LF"

    def test_detect_line_endings_crlf(self):
        """Should detect Windows line endings."""
        assert _detect_line_endings(b"line1\r\nline2\r\n") == "CRLF"

    def test_detect_line_endings_mixed(self):
        """Should detect mixed line endings."""
        assert _detect_line_endings(b"line1\nline2\r\nline3\n") == "mixed"

    def test_detect_line_endings_none(self):
        """Should detect no line endings."""
        assert _detect_line_endings(b"no line endings here") == "none"


class TestReadFile:
    """Tests for read_file function."""

    @pytest.mark.parametrize("kwargs", [
        {"start_line": 0}, {"start_line": -1}, {"start_line": True},
        {"start_line": "1"}, {"max_lines": -1}, {"max_lines": True},
        {"max_lines": 1.0}, {"max_bytes": -1}, {"max_bytes": False},
    ])
    def test_invalid_read_ranges_are_rejected(self, tmp_path, kwargs):
        (tmp_path / "lines.txt").write_text("first\nsecond\n")
        result = read_file("lines.txt", tmp_path, **kwargs)
        assert not result.success
        assert result.error_code == "INVALID_ARGS"

    def test_zero_line_limit_returns_empty_excerpt(self, tmp_path):
        (tmp_path / "lines.txt").write_text("first\nsecond\n")
        result = read_file("lines.txt", tmp_path, max_lines=0)
        assert result.success
        assert result.content == ""
        assert result.lines_in_excerpt == 0
        assert result.truncated

    def test_read_simple_file(self, tmp_path):
        """Should read a simple text file."""
        (tmp_path / "test.txt").write_text("hello world")
        result = read_file("test.txt", tmp_path)
        assert result.success
        assert result.content == "hello world"
        assert result.is_binary is False
        assert result.content_hash is not None

    def test_read_line_range(self, tmp_path):
        """Should read specific line range."""
        content = "\n".join(f"line {i}" for i in range(1, 11))
        (tmp_path / "lines.txt").write_text(content)

        result = read_file("lines.txt", tmp_path, start_line=3, max_lines=3)
        assert result.success
        assert result.content == "line 3\nline 4\nline 5"
        assert result.start_line == 3
        assert result.end_line == 5
        assert result.lines_in_excerpt == 3

    def test_read_preserves_non_newline_separators(self, tmp_path):
        first_line = "a\u2028b\vc\rd"
        (tmp_path / "separators.txt").write_bytes((first_line + "\nnext\n").encode())
        first = read_file("separators.txt", tmp_path, start_line=1, max_lines=1)
        second = read_file("separators.txt", tmp_path, start_line=2, max_lines=1)
        assert first.content == first_line and first.truncated
        assert second.content == "next"
        assert (first.lines_in_excerpt, second.start_line, second.end_line) == (1, 2, 2)

    def test_read_truncated(self, tmp_path):
        """Should indicate when content is truncated."""
        content = "\n".join(f"line {i}" for i in range(1, 101))
        (tmp_path / "many.txt").write_text(content)

        result = read_file("many.txt", tmp_path, max_lines=10)
        assert result.success
        assert result.truncated
        assert result.lines_in_excerpt == 10

    def test_read_binary_detection(self, tmp_path):
        """Should detect binary files."""
        (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02\x03")
        result = read_file("binary.bin", tmp_path)
        assert result.success
        assert result.is_binary
        assert result.content is None
        assert result.content_hash is not None

    def test_read_hash_computation(self, tmp_path):
        """Should compute correct hash."""
        content = b"test content"
        (tmp_path / "hash.txt").write_bytes(content)
        result = read_file("hash.txt", tmp_path)
        assert result.success
        assert result.content_hash == _compute_hash(content)

    def test_read_lf_line_endings(self, tmp_path):
        """Should detect LF line endings."""
        (tmp_path / "lf.txt").write_bytes(b"line1\nline2\n")
        result = read_file("lf.txt", tmp_path)
        assert result.success
        assert result.line_endings == "LF"

    def test_read_crlf_line_endings(self, tmp_path):
        """Should detect CRLF line endings."""
        (tmp_path / "crlf.txt").write_bytes(b"line1\r\nline2\r\n")
        result = read_file("crlf.txt", tmp_path)
        assert result.success
        assert result.line_endings == "CRLF"

    def test_read_path_escape_rejected(self, tmp_path):
        """Should reject path traversal attempts."""
        result = read_file("../outside.txt", tmp_path)
        assert not result.success
        assert result.error_code == PATH_ESCAPE

    def test_read_nonexistent_file(self, tmp_path):
        """Should return NOT_FOUND for missing files."""
        result = read_file("missing.txt", tmp_path)
        assert not result.success
        assert result.error_code == NOT_FOUND

    def test_read_directory_fails(self, tmp_path):
        """Should fail when reading a directory."""
        (tmp_path / "subdir").mkdir()
        result = read_file("subdir", tmp_path)
        assert not result.success
        assert result.error_code == IS_DIRECTORY

    def test_read_too_large_file(self, tmp_path):
        """Should return TOO_LARGE error when file exceeds max size."""
        # Create a file larger than max_bytes
        large_content = b"x" * 1000
        (tmp_path / "large.txt").write_bytes(large_content)
        result = read_file("large.txt", tmp_path, max_bytes=500)
        assert not result.success
        assert result.error_code == TOO_LARGE
        assert result.total_bytes == 1000

    def test_read_latin1_fallback(self, tmp_path):
        """Should fall back to latin-1 when UTF-8 decoding fails."""
        # Create a file with latin-1 encoded content that's invalid UTF-8
        latin1_content = b"caf\xe9"  # 'cafe' with e-acute in latin-1
        (tmp_path / "latin1.txt").write_bytes(latin1_content)
        result = read_file("latin1.txt", tmp_path)
        assert result.success
        assert result.content == "caf\xe9"

    def test_read_empty_file(self, tmp_path):
        """Should handle empty files correctly."""
        (tmp_path / "empty.txt").write_bytes(b"")
        result = read_file("empty.txt", tmp_path)
        assert result.success
        assert result.content == ""
        assert result.total_bytes == 0
        assert result.lines_in_excerpt == 0
        assert result.line_endings == "none"


class TestWriteFile:
    """Tests for write_file function."""

    @pytest.mark.parametrize("limit", [-1, True, 1.5, "5"])
    def test_invalid_byte_limit_does_not_modify_file(self, tmp_path, limit):
        target = tmp_path / "existing.txt"
        target.write_text("original")

        result = write_file("existing.txt", "new", tmp_path, max_bytes=limit)

        assert not result.success
        assert result.error_code == "INVALID_ARGS"
        assert target.read_text() == "original"

    def test_zero_byte_limit_allows_empty_content(self, tmp_path):
        result = write_file("empty.txt", "", tmp_path, max_bytes=0)
        assert result.success
        assert (tmp_path / "empty.txt").read_bytes() == b""

    def test_write_new_file(self, tmp_path):
        """Should create a new file."""
        result = write_file("new.txt", "hello", tmp_path)
        assert result.success
        assert result.bytes_written == 5
        assert (tmp_path / "new.txt").read_text() == "hello"

    def test_write_creates_parent_dirs(self, tmp_path):
        """Should create parent directories."""
        result = write_file("a/b/c/file.txt", "nested", tmp_path)
        assert result.success
        assert (tmp_path / "a" / "b" / "c" / "file.txt").read_text() == "nested"

    def test_write_overwrites_existing(self, tmp_path):
        """Should overwrite existing file."""
        (tmp_path / "existing.txt").write_text("old content")
        result = write_file("existing.txt", "new content", tmp_path)
        assert result.success
        assert (tmp_path / "existing.txt").read_text() == "new content"

    def test_write_returns_hash(self, tmp_path):
        """Should return hash of written content."""
        content = "test content"
        result = write_file("hash.txt", content, tmp_path)
        assert result.success
        expected_hash = _compute_hash(content.encode("utf-8"))
        assert result.new_hash == expected_hash

    def test_write_path_escape_rejected(self, tmp_path):
        """Should reject path traversal attempts."""
        result = write_file("../outside.txt", "bad", tmp_path)
        assert not result.success
        assert result.error_code == PATH_ESCAPE


class TestListDir:
    """Tests for list_dir function."""

    def test_denied_directory_cannot_be_listed(self, tmp_path):
        (tmp_path / "vault").mkdir()
        (tmp_path / "vault" / "visible-name.txt").write_text("private")
        checker = SensitivePathChecker(tmp_path, extra_patterns=["/vault"])

        result = list_dir("vault", tmp_path, sensitive_checker=checker)

        assert not result.success
        assert result.error_code == "SENSITIVE_PATH_DENIED"
        assert not result.entries

    def test_listing_filters_using_resolved_directory_name(self, tmp_path, monkeypatch):
        real = tmp_path / "long-directory"
        real.mkdir()
        (real / "private.txt").write_text("private")
        (real / "public.txt").write_text("public")
        checker = SensitivePathChecker(tmp_path, extra_patterns=["/long-directory/private.txt"])
        monkeypatch.setattr("operator_core.tools.filesystem.validate_path", lambda *args: real)

        result = list_dir("alias", tmp_path, sensitive_checker=checker)

        assert result.success
        assert [entry.name for entry in result.entries] == ["public.txt"]

    def test_list_empty_dir(self, tmp_path):
        """Should list empty directory."""
        (tmp_path / "empty").mkdir()
        result = list_dir("empty", tmp_path)
        assert result.success
        assert result.entries == []
        assert result.total_count == 0

    def test_list_with_files(self, tmp_path):
        """Should list files and directories."""
        (tmp_path / "file1.txt").write_text("a")
        (tmp_path / "file2.txt").write_text("bb")
        (tmp_path / "subdir").mkdir()

        result = list_dir(".", tmp_path)
        assert result.success
        assert result.total_count == 3

        names = [e.name for e in result.entries]
        assert "file1.txt" in names
        assert "file2.txt" in names
        assert "subdir" in names

        # Check metadata
        for entry in result.entries:
            if entry.name == "file1.txt":
                assert not entry.is_dir
                assert entry.size == 1
            elif entry.name == "subdir":
                assert entry.is_dir

    def test_list_max_entries_truncation(self, tmp_path):
        """Should truncate when exceeding max_entries."""
        for i in range(10):
            (tmp_path / f"file{i}.txt").write_text("x")

        result = list_dir(".", tmp_path, max_entries=5)
        assert result.success
        assert len(result.entries) == 5
        assert result.total_count == 10
        assert result.truncated
        assert not result.count_is_lower_bound

    def test_list_caps_scan_work_for_huge_directories(self, tmp_path, monkeypatch):
        import operator_core.tools.filesystem as filesystem

        for i in range(6):
            (tmp_path / f"file{i}.txt").write_text("x")
        monkeypatch.setattr(filesystem, "MAX_LIST_SCAN_ENTRIES", 3)

        result = list_dir(".", tmp_path, max_entries=2)

        assert result.success
        assert len(result.entries) <= 2
        assert result.total_count <= 3
        assert result.truncated
        assert result.count_is_lower_bound

    @pytest.mark.parametrize("max_entries", [-1, True, "bad"])
    def test_list_rejects_invalid_max_entries(self, tmp_path, max_entries):
        result = list_dir(".", tmp_path, max_entries=max_entries)

        assert not result.success
        assert result.error_code == "INVALID_ARGUMENT"

    def test_list_sorted_by_name(self, tmp_path):
        """Should return entries sorted by name."""
        (tmp_path / "zebra.txt").write_text("")
        (tmp_path / "apple.txt").write_text("")
        (tmp_path / "middle.txt").write_text("")

        result = list_dir(".", tmp_path)
        assert result.success
        names = [e.name for e in result.entries]
        assert names == ["apple.txt", "middle.txt", "zebra.txt"]

    def test_list_path_escape_rejected(self, tmp_path):
        """Should reject path traversal attempts."""
        result = list_dir("../", tmp_path)
        assert not result.success
        assert result.error_code == PATH_ESCAPE

    def test_list_file_not_directory(self, tmp_path):
        """Should return NOT_A_DIRECTORY when path is a file."""
        (tmp_path / "file.txt").write_text("content")
        result = list_dir("file.txt", tmp_path)
        assert not result.success
        assert result.error_code == NOT_A_DIRECTORY


class TestDeleteFile:
    """Tests for delete_file function."""

    def test_delete_existing_file(self, tmp_path):
        """Should delete an existing file."""
        file_path = tmp_path / "to_delete.txt"
        file_path.write_text("delete me")

        result = delete_file("to_delete.txt", tmp_path)
        assert result.success
        assert not file_path.exists()

    def test_delete_nonexistent_file(self, tmp_path):
        """Should return NOT_FOUND for missing file."""
        result = delete_file("missing.txt", tmp_path)
        assert not result.success
        assert result.error_code == NOT_FOUND

    def test_delete_directory_fails(self, tmp_path):
        """Should not delete directories."""
        (tmp_path / "subdir").mkdir()
        result = delete_file("subdir", tmp_path)
        assert not result.success
        assert result.error_code == IS_DIRECTORY
        assert (tmp_path / "subdir").exists()

    def test_delete_path_escape_rejected(self, tmp_path):
        """Should reject path traversal attempts."""
        result = delete_file("../outside.txt", tmp_path)
        assert not result.success
        assert result.error_code == PATH_ESCAPE


class TestApplyPatch:
    """Tests for apply_patch function."""

    @pytest.mark.parametrize("patch", [
        "@@ -1,2 +1,2 @@\n-a\n+x\n",
        "@@ -0,0 +1,1 @@\n a\n",
        "@@ -0,1 +1,1 @@\n-a\n+x\n",
        "@@ -1,0 +2,1 @@\n+x\n@@ -1,0 +2,1 @@\n+y\n",
        "@@ -1,1 +1,1 @@\n-a\n+x\n@@ invalid @@\n",
        "@@ -1,1 +9,1 @@\n-a\n+x\n",
        "--- a/one\n+++ b/one\n@@ -1,1 +1,1 @@\n-a\n+x\n"
        "--- a/two\n+++ b/two\n@@ -2,1 +2,1 @@\n-b\n+y\n",
    ])
    def test_malformed_patch_never_changes_file(self, tmp_path, patch):
        target = tmp_path / "test.txt"
        original = b"a\nb\n"
        target.write_bytes(original)

        result = apply_patch("test.txt", patch, tmp_path)

        assert not result.success
        assert result.error_code == PATCH_FAILED
        assert target.read_bytes() == original

    @pytest.mark.parametrize("original,patch,expected", [
        (b"a\n", "@@ -1 +1 @@\n-a\n+b\n\\ No newline at end of file\n", b"b"),
        (b"a", "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n", b"b\n"),
        (b"a", "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n"
                "\\ No newline at end of file\n", b"b"),
    ])
    def test_no_newline_markers_control_final_newline(self, tmp_path, original, patch, expected):
        target = tmp_path / "test.txt"
        target.write_bytes(original)
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success, result.error_message
        assert target.read_bytes() == expected

    def test_no_newline_marker_cannot_refer_to_middle_of_file(self, tmp_path):
        target = tmp_path / "test.txt"
        original = b"a\nb\n"
        target.write_bytes(original)
        patch = "@@ -1 +1 @@\n-a\n+x\n\\ No newline at end of file\n"
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.error_code == PATCH_FAILED
        assert target.read_bytes() == original

    def test_multiple_hunks_with_line_count_change(self, tmp_path):
        target = tmp_path / "test.txt"
        target.write_bytes(b"a\nb\nc\nd\n")
        patch = "@@ -1,1 +1,2 @@\n-a\n+x\n+y\n@@ -4,1 +5,1 @@\n-d\n+z\n"
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success, result.error_message
        assert target.read_bytes() == b"x\ny\nb\nc\nz\n"

    def test_patch_preserves_unrelated_mixed_line_endings(self, tmp_path):
        target = tmp_path / "test.txt"
        target.write_bytes(b"a\r\nb\nc\r\n")
        result = apply_patch("test.txt", "@@ -2 +2 @@\n-b\n+B\n", tmp_path)
        assert result.success, result.error_message
        assert target.read_bytes() == b"a\r\nB\nc\r\n"

    def test_patch_uses_corresponding_endings_for_replacement_lines(self, tmp_path):
        target = tmp_path / "test.txt"
        target.write_bytes(b"a\r\nb\nc\r\n")
        patch = "@@ -1,3 +1,3 @@\n-a\n-b\n-c\n+x\n+y\n+z\n"
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success, result.error_message
        assert target.read_bytes() == b"x\r\ny\nz\r\n"

    def test_insertion_into_empty_file_ends_with_newline(self, tmp_path):
        target = tmp_path / "test.txt"
        target.write_bytes(b"")
        result = apply_patch("test.txt", "@@ -0,0 +1,1 @@\n+added\n", tmp_path)
        assert result.success, result.error_message
        assert target.read_bytes() == b"added\n"

    def test_removing_unterminated_final_line_preserves_previous_newline(self, tmp_path):
        target = tmp_path / "test.txt"
        target.write_bytes(b"a\nb")
        result = apply_patch("test.txt", "@@ -2,1 +1,0 @@\n-b\n", tmp_path)
        assert result.success, result.error_message
        assert target.read_bytes() == b"a\n"

    @pytest.mark.parametrize("before,after", [
        (b"a", b"b\n"), (b"a\n", b"b"), (b"", b"added\n"),
        (b"a\r\nb\nc\r\n", b"a\r\nB\nc\r\n"), (b"a\nb", b"a\n"),
    ])
    def test_git_generated_patch_reproduces_exact_bytes(self, tmp_path, before, after):
        import shutil
        import subprocess

        if shutil.which("git") is None:
            pytest.skip("Git is unavailable")
        old, new, target = (tmp_path / name for name in ("old", "new", "target"))
        old.write_bytes(before)
        new.write_bytes(after)
        target.write_bytes(before)
        diff = subprocess.run(["git", "diff", "--no-index", "--", str(old), str(new)],
                              capture_output=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert diff.returncode == 1, diff.stderr
        result = apply_patch("target", diff.stdout.decode("utf-8"), tmp_path)
        assert result.success, result.error_message
        assert target.read_bytes() == after

    def test_apply_simple_patch(self, tmp_path):
        """Should apply a basic patch that adds and removes lines."""
        # Create original file
        original = "line 1\nline 2\nline 3\nline 4\n"
        (tmp_path / "test.txt").write_text(original)

        # Patch that removes line 2 and adds a new line
        patch = """\
@@ -1,4 +1,4 @@
 line 1
-line 2
+line 2 modified
 line 3
 line 4
"""
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success
        assert result.lines_added == 1
        assert result.lines_removed == 1
        assert result.old_hash is not None
        assert result.new_hash is not None
        assert result.old_hash != result.new_hash

        # Verify file content
        content = (tmp_path / "test.txt").read_text()
        assert content == "line 1\nline 2 modified\nline 3\nline 4\n"

    def test_apply_patch_add_lines(self, tmp_path):
        """Should apply a patch that only adds lines."""
        original = "line 1\nline 2\n"
        (tmp_path / "test.txt").write_text(original)

        patch = """\
@@ -1,2 +1,4 @@
 line 1
+new line a
+new line b
 line 2
"""
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success
        assert result.lines_added == 2
        assert result.lines_removed == 0

        content = (tmp_path / "test.txt").read_text()
        assert content == "line 1\nnew line a\nnew line b\nline 2\n"

    def test_apply_patch_remove_lines(self, tmp_path):
        """Should apply a patch that only removes lines."""
        original = "line 1\nline 2\nline 3\nline 4\n"
        (tmp_path / "test.txt").write_text(original)

        patch = """\
@@ -1,4 +1,2 @@
 line 1
-line 2
-line 3
 line 4
"""
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success
        assert result.lines_added == 0
        assert result.lines_removed == 2

        content = (tmp_path / "test.txt").read_text()
        assert content == "line 1\nline 4\n"

    def test_apply_patch_preserves_crlf(self, tmp_path):
        """CRLF files should stay CRLF after patching."""
        # Create file with CRLF line endings
        original = b"line 1\r\nline 2\r\nline 3\r\n"
        (tmp_path / "crlf.txt").write_bytes(original)

        patch = """\
@@ -1,3 +1,3 @@
 line 1
-line 2
+line 2 modified
 line 3
"""
        result = apply_patch("crlf.txt", patch, tmp_path)
        assert result.success

        # Verify CRLF preserved
        content = (tmp_path / "crlf.txt").read_bytes()
        assert content == b"line 1\r\nline 2 modified\r\nline 3\r\n"
        assert b"\r\n" in content
        # Verify no standalone LF
        assert content.replace(b"\r\n", b"").count(b"\n") == 0

    def test_apply_patch_preserves_lf(self, tmp_path):
        """LF files should stay LF after patching."""
        # Create file with LF line endings
        original = b"line 1\nline 2\nline 3\n"
        (tmp_path / "lf.txt").write_bytes(original)

        patch = """\
@@ -1,3 +1,3 @@
 line 1
-line 2
+line 2 modified
 line 3
"""
        result = apply_patch("lf.txt", patch, tmp_path)
        assert result.success

        # Verify LF preserved (no CRLF)
        content = (tmp_path / "lf.txt").read_bytes()
        assert content == b"line 1\nline 2 modified\nline 3\n"
        assert b"\r\n" not in content

    def test_apply_patch_hash_validation(self, tmp_path):
        """Should apply patch when expected_hash matches."""
        original = b"line 1\nline 2\n"
        (tmp_path / "test.txt").write_bytes(original)

        # Get the correct hash
        correct_hash = _compute_hash(original)

        patch = """\
@@ -1,2 +1,2 @@
 line 1
-line 2
+line 2 modified
"""
        result = apply_patch("test.txt", patch, tmp_path, expected_hash=correct_hash)
        assert result.success
        assert result.old_hash == correct_hash

    def test_apply_patch_hash_mismatch(self, tmp_path):
        """Should reject patch when expected_hash doesn't match."""
        original = b"line 1\nline 2\n"
        (tmp_path / "test.txt").write_bytes(original)

        wrong_hash = "wronghash123"

        patch = """\
@@ -1,2 +1,2 @@
 line 1
-line 2
+line 2 modified
"""
        result = apply_patch("test.txt", patch, tmp_path, expected_hash=wrong_hash)
        assert not result.success
        assert result.error_code == HASH_MISMATCH
        assert "wronghash123" in result.error_message
        assert result.old_hash is not None

        # Verify file unchanged
        assert (tmp_path / "test.txt").read_bytes() == original

    def test_apply_patch_line_mismatch(self, tmp_path):
        """Should return PATCH_FAILED when context lines don't match."""
        original = "line 1\nline 2\nline 3\n"
        (tmp_path / "test.txt").write_text(original)

        # Patch with wrong context
        patch = """\
@@ -1,3 +1,3 @@
 line 1
-wrong line 2
+line 2 modified
 line 3
"""
        result = apply_patch("test.txt", patch, tmp_path)
        assert not result.success
        assert result.error_code == PATCH_FAILED
        assert "does not match" in result.error_message

        # Verify file unchanged
        assert (tmp_path / "test.txt").read_text() == original

    def test_apply_patch_file_not_found(self, tmp_path):
        """Should return FILE_NOT_FOUND for missing files."""
        patch = """\
@@ -1,1 +1,1 @@
-old
+new
"""
        result = apply_patch("missing.txt", patch, tmp_path)
        assert not result.success
        assert result.error_code == FILE_NOT_FOUND

    def test_apply_patch_path_escape(self, tmp_path):
        """Should reject path traversal attempts."""
        patch = """\
@@ -1,1 +1,1 @@
-old
+new
"""
        result = apply_patch("../outside.txt", patch, tmp_path)
        assert not result.success
        assert result.error_code == PATH_ESCAPE

    def test_apply_patch_multiple_hunks(self, tmp_path):
        """Should apply multiple hunks correctly."""
        original = "line 1\nline 2\nline 3\nline 4\nline 5\n"
        (tmp_path / "test.txt").write_text(original)

        # Patch with two hunks
        patch = """\
@@ -1,2 +1,2 @@
-line 1
+line 1 modified
 line 2
@@ -4,2 +4,2 @@
 line 4
-line 5
+line 5 modified
"""
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success
        assert result.lines_added == 2
        assert result.lines_removed == 2

        content = (tmp_path / "test.txt").read_text()
        assert content == "line 1 modified\nline 2\nline 3\nline 4\nline 5 modified\n"

    def test_apply_patch_empty_lines(self, tmp_path):
        """Should handle patches with empty lines correctly."""
        original = "line 1\n\nline 3\n"
        (tmp_path / "test.txt").write_text(original)

        patch = """\
@@ -1,3 +1,3 @@
 line 1

-line 3
+line 3 modified
"""
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success

        content = (tmp_path / "test.txt").read_text()
        assert content == "line 1\n\nline 3 modified\n"

    def test_apply_patch_no_trailing_newline(self, tmp_path):
        """Should handle files without trailing newline."""
        original = "line 1\nline 2"  # No trailing newline
        (tmp_path / "test.txt").write_text(original)

        patch = """\
@@ -1,2 +1,2 @@
 line 1
-line 2
+line 2 modified
"""
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success

        content = (tmp_path / "test.txt").read_text()
        # Should preserve lack of trailing newline
        assert content == "line 1\nline 2 modified"

    def test_apply_patch_with_trailing_newline(self, tmp_path):
        """Should preserve trailing newline when present."""
        original = "line 1\nline 2\n"  # Has trailing newline
        (tmp_path / "test.txt").write_text(original)

        patch = """\
@@ -1,2 +1,2 @@
 line 1
-line 2
+line 2 modified
"""
        result = apply_patch("test.txt", patch, tmp_path)
        assert result.success

        content = (tmp_path / "test.txt").read_text()
        # Should preserve trailing newline
        assert content == "line 1\nline 2 modified\n"

    def test_apply_patch_unsupported_encoding(self, tmp_path):
        """Should reject non-UTF-8 files with UNSUPPORTED_ENCODING error."""
        # Create file with invalid UTF-8 bytes
        non_utf8_content = b"\x80\x81\x82 some text"
        (tmp_path / "non_utf8.txt").write_bytes(non_utf8_content)

        patch = """\
@@ -1,1 +1,1 @@
-old
+new
"""
        result = apply_patch("non_utf8.txt", patch, tmp_path)
        assert not result.success
        assert result.error_code == UNSUPPORTED_ENCODING
        assert "not valid UTF-8" in result.error_message

        # Verify file unchanged
        assert (tmp_path / "non_utf8.txt").read_bytes() == non_utf8_content

    def test_apply_patch_binary_file_unsupported(self, tmp_path):
        """Should reject binary files (containing NUL bytes) with UNSUPPORTED_ENCODING."""
        # Create file with NUL byte (binary indicator)
        binary_content = b"some text\x00binary content"
        (tmp_path / "binary.bin").write_bytes(binary_content)

        patch = """\
@@ -1,1 +1,1 @@
-old
+new
"""
        result = apply_patch("binary.bin", patch, tmp_path)
        assert not result.success
        assert result.error_code == UNSUPPORTED_ENCODING
        assert "binary" in result.error_message.lower()

        # Verify file unchanged
        assert (tmp_path / "binary.bin").read_bytes() == binary_content

    def test_apply_patch_no_valid_hunks(self, tmp_path):
        """Should return PATCH_FAILED when patch has no valid hunks."""
        (tmp_path / "test.txt").write_text("content\n")

        result = apply_patch("test.txt", "not a valid patch", tmp_path)
        assert not result.success
        assert result.error_code == PATCH_FAILED
        assert "No valid hunks" in result.error_message

    def test_apply_patch_directory_fails(self, tmp_path):
        """Should return IS_DIRECTORY when path is a directory."""
        (tmp_path / "subdir").mkdir()
        patch = "@@ -1,1 +1,1 @@\n-old\n+new\n"
        result = apply_patch("subdir", patch, tmp_path)
        assert not result.success
        assert result.error_code == IS_DIRECTORY
