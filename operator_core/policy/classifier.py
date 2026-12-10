"""Command classification system for security policy enforcement."""

import shutil
from dataclasses import dataclass, field
from enum import Enum


class CommandCategory(str, Enum):
    """Classification categories for commands."""

    ALLOWLISTED = "allowlisted"  # Safe, no prompt in normal mode
    UNKNOWN = "unknown"  # Unknown, prompts in normal mode
    DANGEROUS = "dangerous"  # Always prompts (even YOLO mode prompts)
    HARD_DENY = "hard_deny"  # Always blocked


@dataclass
class ClassificationResult:
    """Result of command classification."""

    category: CommandCategory
    reason_codes: list[str] = field(default_factory=list)
    resolved_executable: str | None = None


# Allowlisted commands - safe to run without prompts in normal mode
ALLOWLISTED_EXECUTABLES = frozenset({
    # Python ecosystem
    "python",
    "python3",
    "python.exe",
    "python3.exe",
    "uv",
    "uv.exe",
    "pytest",
    "pytest.exe",
    "ruff",
    "ruff.exe",
    "mypy",
    "mypy.exe",
    "black",
    "black.exe",
    "pip",
    "pip.exe",
    "pip3",
    "pip3.exe",
    # Node ecosystem
    "node",
    "node.exe",
    "npm",
    "npm.exe",
    "npx",
    "npx.exe",
    # Rust ecosystem
    "cargo",
    "cargo.exe",
    "rustc",
    "rustc.exe",
    # Go ecosystem
    "go",
    "go.exe",
})

# Git subcommands that are safe (read-only or local-only operations)
SAFE_GIT_SUBCOMMANDS = frozenset({
    "status",
    "diff",
    "log",
    "add",
    "commit",
    "branch",
    "checkout",
    "show",
    "stash",
    "fetch",
    "pull",  # pull without --force is generally safe
    "push",  # push without --force is generally safe
    "merge",
    "rebase",  # local rebase without --force is okay
    "tag",
    "blame",
    "reflog",
    "rev-parse",
    "config",
    "init",
    "clone",
    "remote",
})

# Commands that are always blocked (require --allow-unsafe-system)
HARD_DENY_EXECUTABLES = frozenset({
    # Windows system commands
    "format",
    "format.com",
    "format.exe",
    "diskpart",
    "diskpart.exe",
    "bcdedit",
    "bcdedit.exe",
    # Unix/Linux system commands
    "fdisk",
    "mkfs",
    "dd",
    "parted",
    "wipefs",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    # Privilege escalation
    "sudo",
    "su",
    "doas",
    "runas",
    "runas.exe",
})

# Network tools that are dangerous
NETWORK_TOOLS = frozenset({
    "curl",
    "curl.exe",
    "wget",
    "wget.exe",
    "ssh",
    "ssh.exe",
    "scp",
    "scp.exe",
    "sftp",
    "sftp.exe",
    "nc",
    "nc.exe",
    "netcat",
    "ncat",
    "socat",
    "ftp",
    "tftp",
    "nmap",
    "nmap.exe",
    "telnet",
    "telnet.exe",
})

# Shell invocations that are dangerous
SHELL_EXECUTABLES = frozenset({
    "cmd",
    "cmd.exe",
    "powershell",
    "powershell.exe",
    "pwsh",
    "pwsh.exe",
    "bash",
    "bash.exe",
    "sh",
    "zsh",
    "fish",
    "dash",
    "ash",
    "ksh",
    "csh",
    "tcsh",
    "wsl",
    "wsl.exe",
})

_EXE_SUFFIXES = (".exe", ".com", ".bat", ".cmd")


def _program_name(token: str) -> str:
    """Lowercased file name Windows would actually run for a program token.

    Drops directories, a drive prefix (drive-relative ``C:foo.bat`` runs foo.bat in
    C:'s current directory), an NTFS stream suffix (``x.exe::$DATA``) and the trailing
    dots/spaces Windows ignores. The executable suffix is kept.
    """
    name = token.replace("\\", "/").split("/")[-1].lower()
    if len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        name = name[2:]
    return name.split(":", 1)[0].rstrip(" .")


def _base_exe(token: str) -> str:
    """Lowercased basename of a command token, normalized the way Windows resolves it.

    Windows ignores trailing dots and spaces in a program name and runs the default
    stream for ``name:stream`` forms, so ``shutdown.exe.`` / ``shutdown `` /
    ``shutdown.exe::$DATA`` all start shutdown.exe. The executable suffix is removed.
    """
    name = _program_name(token)
    for suffix in _EXE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)].rstrip(" .")
    return name


def _get_executable_name(argv: list[str]) -> str:
    """Extract the executable name from argv[0] (keeps any .exe suffix)."""
    if not argv:
        return ""
    # Handle paths like /usr/bin/python or C:\Python\python.exe
    return argv[0].replace("\\", "/").split("/")[-1].lower()


def _short_letters(arg: str) -> str:
    """Letters of a single-dash option cluster (-fr -> 'fr'); '' for anything else."""
    if arg.startswith("-") and not arg.startswith("--") and len(arg) > 1:
        return arg[1:]
    return ""


# Interpreter option letters that run code from the command line, and letters whose
# remainder is a value (so later letters are not options).
_INTERPRETER_RULES: dict[str, tuple[str, str, frozenset[str]]] = {
    "python": ("cm", "WXQ", frozenset()),
    "node": ("epri", "", frozenset({
        "--eval", "--print", "--require", "--import", "--loader",
        "--experimental-loader", "--input-type",
    })),
    "ruby": ("e", "", frozenset()),
    "perl": ("eE", "", frozenset()),
}


def _interpreter_key(exe: str) -> str | None:
    if exe == "python" or (exe.startswith("python") and exe[6:].replace(".", "").isdigit()):
        return "python"
    if exe in ("node", "nodejs"):
        return "node"
    if exe in ("ruby", "perl"):
        return exe
    return None


# Global git options that take a separate value argument.
_GIT_VALUE_OPTS = frozenset({
    "-c", "-C", "--git-dir", "--work-tree", "--namespace", "--exec-path",
    "--super-prefix", "--config-env",
})


def _split_git(argv: list[str]) -> tuple[list[str], str, list[str]]:
    """Split a git argv into (global options, subcommand, subcommand args)."""
    global_opts: list[str] = []
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg in _GIT_VALUE_OPTS:
            global_opts.append(arg)
            i += 2
            continue
        if arg.startswith("-"):
            global_opts.append(arg)
            i += 1
            continue
        return global_opts, arg.lower(), argv[i + 1:]
    return global_opts, "", []


_GIT_READ_ONLY_CONFIG = frozenset({
    "--get", "--get-all", "--get-regexp", "--list", "-l", "--show-origin", "--show-scope",
})


def _check_git(argv: list[str]) -> list[str]:
    """Dangerous git usage: history rewrites, force/delete pushes, code execution via config."""
    reasons: list[str] = []
    global_opts, sub, args = _split_git(argv)
    args_lower = [a.lower() for a in args]
    letters = "".join(_short_letters(a) for a in args)

    if any(g in ("-c", "--config-env") or g.startswith("--exec-path") for g in global_opts):
        reasons.append("git_config_override")
    if any(a.startswith("ext::") for a in args_lower):
        reasons.append("git_ext_transport")

    if sub == "push":
        if (
            "f" in letters
            or "d" in letters
            or any(a.startswith(("--force", "--delete", "--mirror", "--prune")) for a in args_lower)
            or any(a.startswith(("+", ":")) for a in args)
        ):
            reasons.append("git_push_force")
    elif sub == "reset":
        if "--hard" in args_lower:
            reasons.append("git_reset_hard")
    elif sub == "clean":
        if "f" in letters or any(a.startswith("--force") for a in args_lower):
            reasons.append("git_clean_force")
    elif sub == "rebase":
        if "x" in letters or any(a.startswith("--exec") for a in args_lower):
            reasons.append("git_exec_option")
    elif sub == "config":
        first = args_lower[0] if args_lower else ""
        if first not in _GIT_READ_ONLY_CONFIG:
            reasons.append("git_config_write")
    elif sub in ("fetch", "pull", "clone", "ls-remote"):
        if any(a.startswith(("--upload-pack", "--receive-pack", "--exec")) for a in args_lower):
            reasons.append("git_exec_option")
    elif sub == "branch":
        if "D" in letters or any(a.startswith(("--delete", "--force")) for a in args_lower):
            reasons.append("git_branch_delete")
    elif sub == "checkout":
        if "f" in letters or any(a.startswith("--force") for a in args_lower):
            reasons.append("git_checkout_force")
    return reasons


def _check_dangerous_patterns(argv: list[str]) -> list[str]:
    """Check for dangerous command patterns. Returns list of reason codes."""
    reasons: list[str] = []
    if len(argv) < 1:
        return reasons

    exe = _base_exe(argv[0])
    args = argv[1:]
    args_lower = [arg.lower() for arg in args]
    letters = "".join(_short_letters(a) for a in args)
    full_cmd = " ".join(argv).lower()

    # rm -rf, rm -fr, rm -r -f, rm --recursive ...
    if exe == "rm":
        recursive = "r" in letters.lower() or "--recursive" in args_lower
        force = "f" in letters or "--force" in args_lower
        if "--recursive" in args_lower or (recursive and force):
            reasons.append("rm_recursive_force")

    # Windows del /s /q (also glued: del /s/q), rmdir /s
    win_switches = {seg for a in args_lower if a.startswith("/") for seg in a.split("/")[1:]}
    if exe == "del" and win_switches & {"s", "q"}:
        reasons.append("del_recursive")
    if exe in ("rmdir", "rd") and "s" in win_switches:
        reasons.append("rmdir_recursive")

    if exe == "remove-item" or "remove-item" in full_cmd:
        if "-recurse" in full_cmd and "-force" in full_cmd:
            reasons.append("remove_item_recursive_force")

    if exe == "git":
        reasons.extend(_check_git(argv))

    # Any shell invocation is a payload carrier (bash -lc, cmd /k, pwsh -ec, ...).
    if exe in SHELL_EXECUTABLES:
        reasons.append("shell_command_execution")
    # Tools that run a whole command line given as one string.
    if exe == "watch" or (exe in _STRING_COMMAND_WRAPPERS and any(
            a in ("-c", "--command") or a.startswith("--command=") for a in args)):
        reasons.append("shell_command_execution")
    # A batch file is cmd.exe running a script with the arguments re-parsed by cmd.
    if _batch_position(argv) is not None:
        reasons.append("batch_file_via_cmd")

    if exe in NETWORK_TOOLS:
        reasons.append("network_tool")

    # Inline-code flags: allowlisted interpreters can still run arbitrary code with them.
    key = _interpreter_key(exe)
    if key is not None:
        flag_letters, value_letters, long_flags = _INTERPRETER_RULES[key]
        hit = False
        for arg in args:
            low = arg.lower()
            if any(low == f or low.startswith(f + "=") for f in long_flags):
                hit = True
            cluster = _short_letters(arg)
            for ch in cluster:
                if ch in flag_letters:
                    hit = True
                    break
                if ch in value_letters:
                    break
            if hit:
                break
        if hit:
            reasons.append(f"interpreter_inline_code:{exe}")

    return reasons


# Tokens that run another command, so a following `su` is a real privilege escalation
# (as opposed to an ordinary argument that happens to be spelled "su").
_COMMAND_WRAPPERS = frozenset({
    "env", "nice", "nohup", "time", "xargs", "command", "exec", "timeout", "stdbuf",
    "setsid", "busybox", "start", "call", "cmd", "powershell", "pwsh", "bash", "sh",
    "zsh", "dash", "ksh", "wsl", "-exec", "-execdir",
    # Linux process wrappers that run their remaining arguments as a command.
    "ionice", "taskset", "strace", "ltrace", "flock", "chrt", "unbuffer", "valgrind",
    "catchsegv", "chroot", "firejail", "runuser", "cpulimit", "prlimit", "numactl",
    "systemd-run", "parallel", "sg", "dbus-run-session", "caffeinate",
})

# Wrappers whose first plain argument is not the command (lock file, new root, CPU
# mask, priority, group): that many leading positionals are skipped.
_WRAPPER_LEADING_ARGS = {"flock": 1, "chroot": 1, "taskset": 1, "chrt": 1, "sg": 1}

# Wrappers that take the whole command as ONE string via -c / --command.
_STRING_COMMAND_WRAPPERS = frozenset({"flock", "runuser", "sg", "su", "script"})


def _check_hard_deny(argv: list[str]) -> list[str]:
    """Check for hard-deny patterns. Returns list of reason codes."""
    reasons: list[str] = []
    if len(argv) < 1:
        return reasons

    # Walk argv tracking "command positions": argv[0], and the first real word after a
    # wrapper (env, nohup, timeout 5, nice -n 10, xargs, find -exec, cmd /c, ...).
    # Options, numbers and VAR=value assignments between a wrapper and its command keep
    # the position open. Hard-deny names and `su` count only in a command position;
    # sudo/doas/runas count anywhere.
    positions = _command_positions(argv)
    for i, arg in enumerate(argv):
        name = _base_exe(arg)
        in_command_position = i in positions
        if in_command_position and (name in HARD_DENY_EXECUTABLES or name.startswith("mkfs")):
            reasons.append(f"hard_deny_executable:{name}")
        if name in ("sudo", "doas", "runas") or (name == "su" and in_command_position):
            reasons.append(f"privilege_escalation:{name}")

    # A .bat/.cmd file always runs through cmd.exe, which re-parses the whole command
    # line; Python does not escape for it. Any cmd metacharacter in a later argument
    # can start a second command (x"&shutdown /s&"), bypassing every check above.
    batch_at = _batch_position(argv, positions)
    if batch_at is not None and any(
        any(c in _CMD_METACHARS for c in arg) for arg in argv[batch_at + 1:]
    ):
        reasons.append("batch_file_metacharacters")

    return reasons


def _command_positions(argv: list[str]) -> set[int]:
    """Indices of argv that name the program to run: argv[0], and the first real word
    after a wrapper (env, nohup, timeout 5, nice -n 10, xargs, find -exec, cmd /c, ...).
    Options, numbers and VAR=value assignments between a wrapper and its command keep
    the position open."""
    positions: set[int] = set()
    in_command_position = True
    after_wrapper = False
    after_option = False  # previous token was a wrapper option that may take a value
    skip = 0  # leading non-command positionals still owed to the current wrapper
    wrapper = ""
    for i, arg in enumerate(argv):
        if in_command_position and skip == 0:
            positions.add(i)
        name = _base_exe(arg)
        if name in _COMMAND_WRAPPERS:
            in_command_position = after_wrapper = True
            after_option = False
            wrapper = name
            skip = _WRAPPER_LEADING_ARGS.get(name, 0)
        elif after_wrapper and skip > 0 and not arg.startswith("-") and not after_option:
            skip -= 1  # e.g. flock's lock file, chroot's new root, taskset's mask
        elif after_wrapper and _is_wrapper_operand(arg):
            in_command_position = True
            # For wrappers with a leading argument (chrt -f 1 CMD, taskset -c 0 CMD) the
            # options are flags; for others an option may take the next word as value.
            after_option = (arg.startswith("-") and "=" not in arg
                            and wrapper not in _WRAPPER_LEADING_ARGS)
        elif after_wrapper and after_option:
            # "-u x bash": x may be the option's value or the command; keep looking.
            in_command_position = True
            after_option = False
        else:
            in_command_position = after_wrapper = after_option = False
    return positions


_BATCH_SUFFIXES = (".bat", ".cmd")
_CMD_METACHARS = frozenset('&|<>^%!"\r\n')


def _is_batch_file(token: str) -> bool:
    """Would Windows run this program token through cmd.exe? (case, trailing dots and
    spaces, and ::$DATA stream suffixes are normalized the way Windows does)."""
    return _program_name(token).endswith(_BATCH_SUFFIXES)


def _batch_position(argv: list[str], positions: set[int] | None = None) -> int | None:
    positions = _command_positions(argv) if positions is None else positions
    for i in sorted(positions):
        if _is_batch_file(argv[i]):
            return i
    return None


def _is_wrapper_operand(arg: str) -> bool:
    """An option / number / assignment that sits between a wrapper and its command."""
    if arg.startswith("-") or "=" in arg:
        return True
    if arg.startswith("/") and 1 < len(arg) <= 3:  # Windows switches: cmd /c, start /b
        return True
    return arg.replace(".", "", 1).isdigit()  # timeout 5, nice -n 10, sleep 0.5


def _check_allowlisted(argv: list[str]) -> list[str]:
    """Check if command is allowlisted. Returns list of reason codes."""
    reasons = []
    if len(argv) < 1:
        return reasons

    exe = _get_executable_name(argv)

    # Direct allowlist match
    if exe in ALLOWLISTED_EXECUTABLES:
        reasons.append(f"allowlisted_executable:{exe}")
        return reasons

    # Git with safe subcommand
    if exe in ("git", "git.exe") and len(argv) > 1:
        _, subcommand, _ = _split_git(argv)
        if subcommand in SAFE_GIT_SUBCOMMANDS:
            reasons.append(f"git_safe_subcommand:{subcommand}")
            return reasons

    # Cargo with safe subcommands
    if exe in ("cargo", "cargo.exe") and len(argv) > 1:
        subcommand = argv[1].lower()
        safe_cargo = {"check", "test", "build", "clippy", "fmt", "doc", "run"}
        if subcommand in safe_cargo:
            reasons.append(f"cargo_safe_subcommand:{subcommand}")
            return reasons

    # npm with safe subcommands
    if exe in ("npm", "npm.exe") and len(argv) > 1:
        subcommand = argv[1].lower()
        safe_npm = {"test", "run", "install", "ci", "build", "start", "lint"}
        if subcommand in safe_npm:
            reasons.append(f"npm_safe_subcommand:{subcommand}")
            return reasons

    return reasons


def _resolve_executable(argv: list[str]) -> str | None:
    """Try to resolve the executable to its full path."""
    if not argv:
        return None
    try:
        return shutil.which(argv[0])
    except Exception:
        return None


# Options that take a separate value, per launcher (anything else starting with "-"
# is treated as a flag; "--opt=value" is always one token).
_UV_RUN_VALUE_OPTS = frozenset({
    "--with", "--with-editable", "--with-requirements", "--python", "-p", "--project",
    "--directory", "--env-file", "--extra", "--group", "--only-group", "--no-group",
    "--package", "--index", "--index-url", "--default-index", "--extra-index-url",
    "--find-links", "-f", "--from", "--cache-dir", "--config-file", "--color",
    "--python-platform", "--exclude-newer", "--prerelease", "--resolution",
    "--index-strategy", "--keyring-provider", "--link-mode", "--refresh-package",
    "--reinstall-package", "--upgrade-package", "-P", "--config-setting", "-C",
    "--no-binary-package", "--no-build-package", "--allow-insecure-host",
})
# Known value-less flags: after these the next word is certainly the command.
_LAUNCHER_FLAGS = frozenset({
    "--frozen", "--locked", "--no-sync", "--isolated", "--no-project", "--all-extras",
    "--no-dev", "--dev", "--active", "--no-active", "--exact", "--inexact", "--offline",
    "--quiet", "-q", "--verbose", "-v", "--no-cache", "-n", "--native-tls", "--no-progress",
    "--no-config", "--no-env-file", "--refresh", "--reinstall", "--upgrade", "-U",
    "--all-packages", "--no-editable", "--compile-bytecode", "--script", "-s", "--gui-script",
    "--no-build", "--no-binary", "--no-build-isolation", "--yes", "-y", "--no", "--no-install",
    "--ignore-existing", "--prefer-offline", "--prefer-online", "--silent",
})
_NPX_VALUE_OPTS = frozenset({
    "-p", "--package", "--cache", "--userconfig", "--registry", "-w", "--workspace",
    "--loglevel", "--prefix",
})
_NPX_SHELL_OPTS = frozenset({"-c", "--call"})

_SEVERITY = {
    CommandCategory.ALLOWLISTED: 0,
    CommandCategory.UNKNOWN: 1,
    CommandCategory.DANGEROUS: 2,
    CommandCategory.HARD_DENY: 3,
}


def _launch_candidates(args: list[str], value_opts: frozenset[str],
                       shell_opts: frozenset[str] = frozenset()) -> list[list[str]]:
    """Every argv the launcher might start, given its arguments.

    Options with a known value are skipped with their value. After an option we do
    NOT know, the next word may be its value or the command, so both readings are
    returned (the caller takes the strictest): an unlisted option can't hide the real
    command. A shell-string option (npx -c "...") yields ["sh", "-c", value].
    """
    out: list[list[str]] = []
    i = 0
    prev_unknown_opt = False
    while i < len(args):
        a = args[i]
        if a == "--":
            if args[i + 1:]:
                out.append(args[i + 1:])
            return out
        if a in shell_opts:
            out.append(["sh", "-c", args[i + 1] if i + 1 < len(args) else ""])
            return out
        if any(a.startswith(o + "=") for o in shell_opts):
            out.append(["sh", "-c", a.split("=", 1)[1]])
            return out
        if a in value_opts:
            i += 2
            prev_unknown_opt = False
            continue
        if a in ("-m", "--module") and value_opts is _UV_RUN_VALUE_OPTS:
            out.append(["python", "-m", *args[i + 1:]])  # uv run -m mod == python -m mod
            return out
        if a.startswith("-"):
            prev_unknown_opt = "=" not in a and a not in _LAUNCHER_FLAGS
            i += 1
            continue
        out.append(args[i:])
        if not prev_unknown_opt:
            return out  # definitely the command; words after it are its arguments
        prev_unknown_opt = False
        i += 1  # this word may have been an option's value: also try the next one
    return out


def _launched_argvs(argv: list[str]) -> list[list[str]]:
    """For a launcher (uv run, uv tool run, uvx, npx, npm exec/x), the argv(s) it may start."""
    exe = _base_exe(argv[0])
    args = argv[1:]
    cands: list[list[str]] = []
    if exe == "uv" and args:
        sub = args[0].lower()
        if sub == "run":
            cands = _launch_candidates(args[1:], _UV_RUN_VALUE_OPTS)
        elif sub == "tool" and len(args) > 1 and args[1].lower() == "run":
            cands = _launch_candidates(args[2:], _UV_RUN_VALUE_OPTS)
    elif exe == "uvx":
        cands = _launch_candidates(args, _UV_RUN_VALUE_OPTS)
    elif exe == "npx":
        cands = _launch_candidates(args, _NPX_VALUE_OPTS, _NPX_SHELL_OPTS)
    elif exe == "npm" and args and args[0].lower() in ("exec", "x"):
        cands = _launch_candidates(args[1:], _NPX_VALUE_OPTS, _NPX_SHELL_OPTS)
    return [
        ["python", *c] if _base_exe(c[0]) != "python" and c[0].lower().endswith(".py") else c
        for c in cands
    ]


def classify_command(argv: list[str]) -> ClassificationResult:
    """Classify a command, including whatever a launcher (uv run, npx, ...) starts.

    The stricter of the launcher's own classification and the launched command's
    wins, so `uv run pytest` stays allowlisted but `uv run bash -c ...` is dangerous
    and `uv run shutdown` is hard-denied.
    """
    outer = _classify_flat(argv)
    if not argv:
        return outer
    # Everything that may start a command: a launcher's target (uv run X, npx X) and
    # each command position after a wrapper (env X, nohup X, timeout 5 X, xargs X,
    # find -exec X). Each is classified as a whole command, recursively.
    candidates = _launched_argvs(argv)
    candidates += [argv[i:] for i in sorted(_command_positions(argv)) if i > 0]
    if not candidates:
        return outer
    inner = max((classify_command(c) for c in candidates),
                key=lambda r: _SEVERITY[r.category])
    if _SEVERITY[inner.category] <= _SEVERITY[outer.category]:
        return outer
    launcher = _base_exe(argv[0])
    return ClassificationResult(
        category=inner.category,
        reason_codes=[f"launched_by:{launcher}", *inner.reason_codes],
        resolved_executable=outer.resolved_executable,
    )


def _classify_flat(argv: list[str]) -> ClassificationResult:
    """
    Classify a command based on its argv.

    Args:
        argv: Command as list of arguments (like sys.argv)

    Returns:
        ClassificationResult with category, reason codes, and resolved path
    """
    if not argv:
        return ClassificationResult(
            category=CommandCategory.UNKNOWN,
            reason_codes=["empty_command"],
        )

    resolved = _resolve_executable(argv)

    # Check hard-deny first (highest priority)
    hard_deny_reasons = _check_hard_deny(argv)
    if hard_deny_reasons:
        return ClassificationResult(
            category=CommandCategory.HARD_DENY,
            reason_codes=hard_deny_reasons,
            resolved_executable=resolved,
        )

    # Check dangerous patterns next
    dangerous_reasons = _check_dangerous_patterns(argv)
    if dangerous_reasons:
        return ClassificationResult(
            category=CommandCategory.DANGEROUS,
            reason_codes=dangerous_reasons,
            resolved_executable=resolved,
        )

    # Check allowlist
    allowlist_reasons = _check_allowlisted(argv)
    if allowlist_reasons:
        return ClassificationResult(
            category=CommandCategory.ALLOWLISTED,
            reason_codes=allowlist_reasons,
            resolved_executable=resolved,
        )

    # Unknown command
    return ClassificationResult(
        category=CommandCategory.UNKNOWN,
        reason_codes=["not_in_allowlist"],
        resolved_executable=resolved,
    )
