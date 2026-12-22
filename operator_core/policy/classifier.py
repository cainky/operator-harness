"""Command classification system for security policy enforcement."""

import re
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


MAX_CLASSIFIER_ARGUMENTS = 1024
MAX_CLASSIFIER_CHARACTERS = 64_000
MAX_CLASSIFICATION_DEPTH = 32
MAX_CLASSIFICATION_WORK = 256


# Allowlisted commands - safe to run without prompts in normal mode
ALLOWLISTED_EXECUTABLES = frozenset({
    # Python ecosystem
    "python",
    "python3",
    "uv",
    "pytest",
    "ruff",
    "mypy",
    "black",
    "pip",
    "pip3",
    # Node ecosystem
    "node",
    "npm",
    "npx",
    # Rust ecosystem
    "cargo",
    "rustc",
    # Go ecosystem
    "go",
})

# Git subcommands whose base forms have been reviewed for direct code execution.
# More specific options can still add a dangerous-pattern reason.
SAFE_GIT_SUBCOMMANDS = frozenset({
    "branch",
    "blame",
    "reflog",
    "rev-parse",
    "config",
    "init",
    "remote",
    "tag",
})

# Commands that are always blocked (require --allow-unsafe-system)
HARD_DENY_EXECUTABLES = frozenset({
    # Windows system commands
    "format",
    "diskpart",
    "bcdedit",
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
})

# Network tools that are dangerous
NETWORK_TOOLS = frozenset({
    "curl",
    "wget",
    "ssh",
    "scp",
    "sftp",
    "nc",
    "netcat",
    "ncat",
    "socat",
    "ftp",
    "tftp",
    "nmap",
    "telnet",
})

# Shell invocations that are dangerous
SHELL_EXECUTABLES = frozenset({
    "cmd",
    "powershell",
    "pwsh",
    "bash",
    "sh",
    "zsh",
    "fish",
    "dash",
    "ash",
    "ksh",
    "csh",
    "tcsh",
    "wsl",
})

# These programs are code/script hosts or invoke a named DLL entry point. They are
# not allowlisted, but YOLO allows UNKNOWN commands, so recognize them explicitly.
CODE_EXECUTION_HOSTS = frozenset({
    "cscript", "wscript", "mshta", "rundll32", "regsvr32", "osascript",
    "java", "javaw", "dotnet", "installutil", "regasm", "regsvcs", "msxsl",
    "explorer", "open", "xdg-open", "gtk-launch", "hh", "applaunch", "msdt", "wt",
})

# Project build tools run commands and extensibility hooks described by repository
# files. YOLO allows UNKNOWN commands, so identify common build orchestrators rather
# than treating a project build as an opaque, harmless utility invocation.
PROJECT_BUILD_HOSTS = frozenset({
    "make", "gmake", "mingw32-make", "nmake", "ninja", "cmake", "msbuild",
    "xbuild", "ant", "mvn", "mvnd", "gradle", "sbt",
})

_SCHTASKS_MUTATIONS = frozenset({"/create", "/change", "/delete", "/run", "/end"})
_SC_SERVICE_MUTATIONS = frozenset({
    "create", "config", "start", "stop", "delete", "failure", "failureflag",
    "sidtype", "privs", "sdset",
})
_MSI_EXECUTION_SWITCHES = frozenset({
    "/i", "/package", "/x", "/uninstall", "/update", "/p", "/a", "/f",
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
    "ruby": ("er", "", frozenset({"--require"})),
    "perl": ("eEmM", "", frozenset()),
    "php": ("rRBEa", "", frozenset()),
    "lua": ("eil", "", frozenset()),
    "rscript": ("", "", frozenset({"-e", "--expression"})),
    "js": ("e", "", frozenset({"--eval"})),
    "bun": ("epr", "", frozenset({"--eval", "--print"})),
    "awk": ("", "", frozenset()),
    "deno": ("", "", frozenset({"--preload", "--require"})),
}

_SCRIPT_ARGUMENT_INTERPRETERS = frozenset({
    "ruby", "perl", "php", "lua", "rscript", "js", "bun", "deno", "awk",
    "groovy", "julia", "r", "swift", "jshell", "kotlin", "ghci",
})
_HELP_VERSION_ARGS = frozenset({"--help", "-h", "-?", "--version", "-version", "-v", "-V"})


def _interpreter_key(exe: str) -> str | None:
    if exe == "python" or (exe.startswith("python") and exe[6:].replace(".", "").isdigit()):
        return "python"
    if exe in ("node", "nodejs"):
        return "node"
    if exe in ("ruby", "perl", "php", "lua", "rscript", "js", "bun", "deno",
               "groovy", "julia", "r", "swift", "jshell", "kotlin", "ghci"):
        return exe
    if exe in ("awk", "gawk", "mawk", "nawk"):
        return "awk"
    return None


def _python_reads_code_from_stdin(args: list[str]) -> bool:
    """Whether Python's source target is stdin, ignoring its option values."""
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return i + 1 < len(args) and args[i + 1] == "-"
        if arg == "-":
            return True
        if arg in {"-W", "-X", "-Q"}:
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        return False
    return False


def _uv_run_reads_code_from_stdin(args: list[str]) -> bool:
    """Whether the command target after uv run options is the stdin script marker."""
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return i + 1 < len(args) and args[i + 1] == "-"
        if arg in _UV_RUN_VALUE_OPTS:
            i += 2
            continue
        if arg == "-":
            return True
        if arg.startswith("-"):
            i += 1
            continue
        return False
    return False


_GO_GENERATE_VALUE_FLAGS = frozenset({
    "run", "skip", "asmflags", "buildmode", "buildvcs", "compiler", "covermode",
    "coverpkg", "gcflags", "installsuffix", "ldflags", "mod", "modfile", "overlay",
    "p", "pkgdir", "tags", "toolexec", "C",
})
_GO_GENERATE_BOOL_FLAGS = frozenset({
    "v", "x", "work", "trimpath", "cover", "race", "msan", "asan", "linkshared", "modcacherw",
})


def _go_generate_dry_run(args: list[str]) -> bool:
    """Recognize -n only when it is a flag, not another option's value."""
    dry_run = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--" or not arg.startswith("-") or arg == "-":
            break
        name, equals, value = arg.lstrip("-").partition("=")
        if name == "n":
            if not equals:
                dry_run = True
            elif value in {"1", "t", "T", "true", "TRUE", "True"}:
                dry_run = True
            elif value in {"0", "f", "F", "false", "FALSE", "False"}:
                dry_run = False
            else:
                return False
        elif name in _GO_GENERATE_VALUE_FLAGS and not equals:
            i += 1
        elif name not in _GO_GENERATE_BOOL_FLAGS and name not in _GO_GENERATE_VALUE_FLAGS:
            # An unfamiliar option may consume the next token; do not guess.
            return False
        i += 1
    return dry_run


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
    "--get", "--get-all", "--get-regexp", "--list", "-l",
})
_GIT_CONFIG_DISPLAY_OPTIONS = frozenset({"--show-origin", "--show-scope"})


def _git_ref_listing(args: list[str], *, branch: bool) -> bool:
    """Whether Git's branch/tag arguments select listing rather than creation."""
    list_options = {"-l", "--list", "--contains", "--no-contains", "--points-at", "--merged", "--no-merged"}
    if branch:
        list_options.update({"-a", "--all", "-r", "--remotes", "--show-current"})
    # Formatting options may appear on both listing and creation. Their values
    # are not branch or tag names, but their presence does not imply listing.
    i = 0
    has_name = False
    listing = False
    while i < len(args):
        arg = args[i]
        if arg == "--":
            has_name |= i + 1 < len(args)
            break
        if arg in {"--sort", "--format"}:
            i += 2
        else:
            if arg.split("=", 1)[0] in list_options or (not branch and arg.startswith("-n")):
                listing = True
            elif not arg.startswith("-"):
                has_name = True
            i += 1
    return listing or not has_name


def _check_git(argv: list[str]) -> list[str]:
    """Dangerous git usage: remote writes, history rewrites, and config execution."""
    reasons: list[str] = []
    global_opts, sub, args = _split_git(argv)
    args_lower = [a.lower() for a in args]
    letters = "".join(_short_letters(a) for a in args)

    if any(g in ("-c", "--config-env") or g.startswith(("--config-env=", "--exec-path"))
           for g in global_opts):
        reasons.append("git_config_override")
    if sub and sub not in SAFE_GIT_SUBCOMMANDS:
        # Unknown subcommands may resolve to configured `!` shell aliases.
        reasons.append("git_unreviewed_subcommand")
    if any(re.match(r"^[a-z][a-z0-9+.-]*::", arg) for arg in args_lower):
        reasons.append("git_external_remote_helper")

    if sub == "status":
        # Repository-local core.fsmonitor is an executable hook invoked by status.
        reasons.append("git_status_executes_configured_fsmonitor")
    if sub == "diff":
        # Repository-local diff.external and textconv drivers are executable.
        reasons.append("git_diff_executes_configured_driver")
    if sub == "add":
        # .gitattributes plus local filter.* config can execute clean filters.
        reasons.append("git_add_executes_configured_filter")
    if sub == "checkout":
        # .gitattributes plus local filter.* config can execute smudge filters.
        reasons.append("git_checkout_executes_configured_filter")
    if sub == "clone":
        # An untrusted checkout can select filters from the caller's global config.
        reasons.append("git_clone_executes_configured_filter")
    if sub in {"log", "show"}:
        # log.showSignature can make either command invoke the configured verifier.
        reasons.append("git_log_show_may_run_configured_signature_verifier")
    if sub == "merge":
        # Custom merge drivers and merge hooks are repository-controlled code.
        reasons.append("git_merge_executes_configured_driver_or_hook")
    if sub == "pull":
        # Pull delegates to fetch and merge/rebase, which can invoke configured helpers.
        reasons.append("git_pull_executes_configured_helper_or_hook")
    if sub == "fetch":
        # The configured remote URL can use ext:: or another external helper.
        reasons.append("git_fetch_executes_configured_remote_helper")
    if sub == "rebase":
        # Pre-rebase and post-rewrite hooks are executable repository configuration.
        reasons.append("git_rebase_executes_configured_hook")
    if sub == "stash":
        # Stash push/pop passes worktree content through configured clean/smudge filters.
        reasons.append("git_stash_executes_configured_filter")
    if sub == "tag" and any(
        arg in {"-s", "--sign", "-u"}
        or arg in {"-v", "--verify"}
        or arg.startswith("--local-user=")
        or (arg.startswith("-u") and len(arg) > 2)
        for arg in args_lower
    ):
        reasons.append("git_tag_executes_configured_signer_or_verifier")
    elif sub == "tag":
        tag_actions = {"-a", "--annotate", "-d", "--delete", "-f", "--force", "-m", "--message", "--file"}
        tag_mutation = any(
            arg in tag_actions or arg.startswith(("--message=", "--file=", "-m", "-f"))
            for arg in args_lower
        )
        if tag_mutation or not _git_ref_listing(args_lower, branch=False):
            # Creation/deletion can invoke gpg.program or reference-transaction hooks.
            reasons.append("git_tag_updates_refs_or_signs")
    if sub in {"show", "log", "blame"} and any(
        arg in {"--ext-diff", "--textconv"} for arg in args_lower
    ):
        # These options enable repository-configured external diff/textconv drivers.
        reasons.append("git_output_executes_configured_diff_driver")
    elif sub == "push":
        # A non-force push still mutates a remote repository and can trigger
        # releases/workflows. Require confirmation for every remote write.
        reasons.append("git_push")
        if (
            "f" in letters
            or "d" in letters
            or any(a.startswith(("--force", "--delete", "--mirror", "--prune")) for a in args_lower)
            or any(a.startswith(("+", ":")) for a in args)
        ):
            reasons.append("git_push_force")
    if sub == "commit":
        # A repository controls core.editor and commit hooks. Even a plain
        # commit can therefore execute workspace-supplied code.
        reasons.append("git_commit_executes_configured_code")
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
        first = next((arg for arg in args_lower if arg not in _GIT_CONFIG_DISPLAY_OPTIONS), "")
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
    if sub == "branch":
        branch_actions = {"-d", "--delete", "-m", "--move", "-c", "--copy", "-f", "--force",
                          "-u", "--set-upstream-to", "--unset-upstream", "--edit-description"}
        branch_mutation = any(
            arg in branch_actions or arg.startswith(("--set-upstream-to=", "-u"))
            for arg in args_lower
        )
        if branch_mutation or not _git_ref_listing(args_lower, branch=True):
            # Branch changes can update configuration or invoke reference hooks.
            reasons.append("git_branch_updates_refs")
    if sub == "reflog" and args_lower and args_lower[0] in {"expire", "delete", "drop"}:
        reasons.append("git_reflog_updates_refs")
    if sub == "remote":
        remote_args = [arg for arg in args_lower if arg not in {"-v", "--verbose"}]
        action = remote_args[0] if remote_args else ""
        if action in {"add", "rename", "remove", "rm", "set-head", "set-branches", "set-url"}:
            reasons.append("git_remote_changes_configuration")
        elif action == "show" and "-n" not in remote_args and "--no-query" not in remote_args:
            reasons.append("git_remote_show_queries_remote")
        elif action == "update" or (action == "prune" and "-n" not in remote_args and "--dry-run" not in remote_args):
            reasons.append("git_remote_updates_or_prunes_refs")
    return reasons


def _check_dangerous_patterns(argv: list[str], positions: dict[int, int]) -> list[str]:
    """Check for dangerous command patterns. Returns list of reason codes."""
    reasons: list[str] = []
    if len(argv) < 1:
        return reasons

    exe = _base_exe(argv[0])
    args = argv[1:]
    args_lower = [arg.lower() for arg in args]
    letters = "".join(_short_letters(a) for a in args)
    full_cmd = " ".join(argv).lower()

    if _interpreter_key(exe) == "python":
        if any(
            arg == "-m" and index + 1 < len(args) and args[index + 1].lower() == "site"
            for index, arg in enumerate(args)
        ):
            reasons.append("python_site_module_loads_workspace_customization")
        if _python_reads_code_from_stdin(args):
            reasons.append("python_stdin_executes_code")

    if any(
        arg.lower().split("=", 1)[0].lstrip("-") in {
            "onload-script", "npm_config_onload_script", "npm-config-onload-script",
        } or "npm_config_onload_script" in arg.lower()
        for arg in argv[1:]
    ):
        # CLI config outranks the forced false environment value; env wrappers can
        # also set, unset, or otherwise alter the key before starting legacy npm.
        reasons.append("npm_onload_hook_override")

    if exe == "mypy" and args and not all(
        arg in {"--help", "-h", "--version"} for arg in args_lower
    ):
        # Mypy imports repository-configured Python plugins while checking sources.
        reasons.append("mypy_configured_plugin_execution")

    if exe == "go":
        sub, index = _first_subcommand(args, frozenset({"-C"}))
        if sub == "generate" and not _go_generate_dry_run(args[index + 1:]):
            # go:generate directives execute commands embedded in source comments.
            reasons.append("go_generate_executes_source_directives")

    if exe == "cargo":
        sub, cargo_index = _first_subcommand(
            args, frozenset({"--config", "--manifest-path", "--target-dir", "--color"})
        )
        cargo_install_args = args[cargo_index + 1:]
        if sub == "install" and not any(
            arg.lower() in {"--list", "--help", "-h", "--version"}
            for arg in cargo_install_args
        ):
            reasons.append("cargo_install_builds_package_code")

    # Ephemeral package runners can download and immediately execute an arbitrary
    # package. An unfamiliar package binary is otherwise only UNKNOWN, which YOLO
    # permits, so classify the runner itself as dangerous.
    if exe in {"npx", "uvx", "pnpx", "pnx"}:
        if args and not all(arg.lower() in _HELP_VERSION_ARGS for arg in args):
            reasons.append("ephemeral_package_runner_executes_package_code")
    elif exe == "pipx":
        pipx_sub, pipx_index = _first_subcommand(args, frozenset())
        pipx_run_args = args[pipx_index + 1:]
        if pipx_sub == "run" and pipx_run_args and not all(
            arg.lower() in _HELP_VERSION_ARGS for arg in pipx_run_args
        ):
            reasons.append("ephemeral_package_runner_executes_package_code")
    elif exe == "uv":
        uv_sub, uv_index = _first_subcommand(args, _UV_RUN_VALUE_OPTS)
        if uv_sub == "tool" and args[uv_index + 1:uv_index + 2] == ["run"]:
            uv_run_args = args[uv_index + 2:]
            if uv_run_args and not all(arg.lower() in _HELP_VERSION_ARGS for arg in uv_run_args):
                reasons.append("ephemeral_package_runner_executes_package_code")
        elif uv_sub == "run":
            uv_run_args = args[uv_index + 1:]
            uv_targets = _launch_candidates(uv_run_args, _UV_RUN_VALUE_OPTS)
            if _uv_run_reads_code_from_stdin(uv_run_args) or any(
                target and target[0].lower().startswith(("http://", "https://"))
                for target in uv_targets
            ):
                reasons.append("uv_remote_or_stdin_script_execution")
    elif exe == "npm":
        npm_sub, npm_index = _first_subcommand(args, _NPM_SUBCOMMAND_VALUE_OPTS)
        if npm_sub in {"exec", "x"}:
            npm_exec_args = args[npm_index + 1:]
            if npm_exec_args and not all(arg.lower() in _HELP_VERSION_ARGS for arg in npm_exec_args):
                reasons.append("ephemeral_package_runner_executes_package_code")
    elif exe in {"yarn", "pnpm"}:
        sub, index = _package_manager_subcommand(exe, args)
        launch_args = args[index + 1:]
        if sub in {"dlx", "exec", "create"} and launch_args and not all(
            arg.lower() in _HELP_VERSION_ARGS for arg in launch_args
        ):
            reasons.append("ephemeral_package_runner_executes_package_code")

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

    reasons.extend(_check_cargo_external_subcommand(argv))
    reasons.extend(_check_docker_runtime(argv))
    reasons.extend(_check_registry_mutations(argv))

    regasm_regfile_only = exe == "regasm" and any(
        arg.lower() == "/regfile" or arg.lower().startswith("/regfile:") for arg in args
    )
    wt_help_only = exe == "wt" and bool(args) and all(
        arg.lower() in _HELP_VERSION_ARGS or arg.lower() == "/?" for arg in args
    )
    if exe in CODE_EXECUTION_HOSTS and not regasm_regfile_only and not wt_help_only:
        reasons.append("code_execution_host")
    if exe == "pcalua" and any(arg.lower() == "-a" for arg in args):
        reasons.append("code_execution_host")
    if exe == "control" and any(arg.lower().rstrip(" .").endswith(".cpl") for arg in args):
        reasons.append("code_execution_host")
    if exe == "gio" and args and args[0].lower() == "open":
        reasons.append("file_association_execution")
    if exe == "scriptrunner" and any(arg.lower() == "-appvscript" for arg in args):
        reasons.append("code_execution_host")
    if exe in {"kioclient", "kioclient5", "kioclient6", "kfmclient"} and args:
        if args[0].lower() in {"exec", "openurl", "newtab"}:
            reasons.append("file_association_execution")
    if exe == "dex" and any(
        arg.lower() == "-a" or arg.lower().endswith(".desktop") for arg in args
    ):
        reasons.append("file_association_execution")
    if exe in PROJECT_BUILD_HOSTS:
        reasons.append("project_build_execution")
    # forfiles executes its /C command through cmd.exe; Microsoft documents the
    # default command as `cmd /c echo @file`, so any use crosses a shell boundary.
    if exe == "forfiles":
        reasons.append("shell_command_execution")

    # These Windows administration commands can create, reconfigure, or launch
    # persistent code. Keep read-only query forms available to YOLO mode.
    if exe == "schtasks" and any(
        arg.lower().split(":", 1)[0] in _SCHTASKS_MUTATIONS for arg in args
    ):
        reasons.append("scheduled_task_execution")
    if exe == "sc":
        subcommand_index = 1 if args and args[0].startswith("\\\\") else 0
        if len(args) > subcommand_index and args[subcommand_index].lower() in _SC_SERVICE_MUTATIONS:
            reasons.append("service_control_mutation")
    if exe == "wmic":
        wmic_words = {arg.lower() for arg in args}
        if {"process", "call", "create"}.issubset(wmic_words):
            reasons.append("process_creation")
    if exe == "msiexec" and any(
        arg.lower().split(":", 1)[0] in _MSI_EXECUTION_SWITCHES for arg in args
    ):
        reasons.append("installer_code_execution")
    if exe == "appinstaller" and args and not all(
        arg.lower() in {"/?", "/h", "/help", "--help"} for arg in args
    ):
        reasons.append("installer_code_execution")
    if exe == "atbroker" and any(arg.lower() == "/start" for arg in args):
        reasons.append("code_execution_host")
    if exe == "msconfig" and any(arg.lower() == "-5" for arg in args):
        reasons.append("code_execution_host")
    if exe == "xwizard" and args and args[0].lower() == "runwizard":
        reasons.append("code_execution_host")
    # BITS can launch a configured program when the job completes or enters a
    # state. Flag only the command-setting operation; queries and help stay usable.
    if exe == "bitsadmin" and any(arg.lower() == "/setnotifycmdline" for arg in args):
        reasons.append("code_execution_host")
    if exe == "odbcconf" and args:
        help_only = all(arg.lower() in {"/?", "/h", "/help"} for arg in args)
        has_action = any(
            action in " ".join(args).upper()
            for action in ("REGSVR", "CONFIGDRIVER", "CONFIGDSN", "CONFIGSYSDSN",
                           "INSTALLDRIVER", "INSTALLTRANSLATOR", "SETFILEDSNDIR")
        )
        response_file = any(
            arg.lower() == "/f" or arg.lower().startswith("/f:") for arg in args
        )
        if not help_only and (has_action or response_file):
            reasons.append("odbc_driver_or_dll_execution")

    # GNU env parses its split-string operand into a command and argv. The command
    # can be hidden inside one token, so the ordinary wrapper-position scan cannot
    # inspect it reliably. Treat the feature itself as a shell payload carrier.
    if exe == "env" and any(
        arg == "-S" or arg.startswith("-S")
        or arg == "--split-string" or arg.startswith("--split-string=")
        for arg in args
    ):
        reasons.append("env_split_string")

    # Any shell invocation is a payload carrier (bash -lc, cmd /k, pwsh -ec, ...).
    if exe in SHELL_EXECUTABLES:
        reasons.append("shell_command_execution")
    # Tools that run a whole command line given as one string.
    if exe == "watch" or (exe == "flock" and _flock_uses_shell(args)) or (
        exe in _STRING_COMMAND_WRAPPERS - {"flock"} and any(
            a in ("-c", "--command") or a.startswith("--command=") for a in args
        )
    ):
        reasons.append("shell_command_execution")
    # GNU Parallel accepts a shell command template as one argv token. The current
    # wrapper scan cannot reliably tokenize that string, so require confirmation for
    # every invocation instead of letting embedded shell syntax remain UNKNOWN.
    if exe == "parallel":
        reasons.append("shell_command_execution")
    # A batch file is cmd.exe running a script with the arguments re-parsed by cmd.
    if any(_is_batch_file(argv[i]) for i in positions):
        reasons.append("batch_file_via_cmd")

    if exe in NETWORK_TOOLS:
        reasons.append("network_tool")

    # Interpreter switches may execute inline code or run module initialization before
    # a script. These payloads need confirmation even when the command is allowlisted.
    key = _interpreter_key(exe)
    if key is not None:
        flag_letters, value_letters, long_flags = _INTERPRETER_RULES.get(
            key, ("", "", frozenset())
        )
        # These interpreters take a script/module as an argument. Except for explicit
        # help/version queries, an argument means code is being run or loaded.
        hit = key in _SCRIPT_ARGUMENT_INTERPRETERS and bool(args) and not all(
            arg.lower() in _HELP_VERSION_ARGS for arg in args
        )
        # Deno's eval/repl are subcommands, not interpreter option flags.
        if key == "deno" and args and args[0].lower() in {"eval", "repl"}:
            hit = True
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
            reasons.append(f"interpreter_code_execution:{exe}")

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

# Value-taking options must be consumed before counting a wrapper's required
# positional operand (for example, flock's lock file or chroot's new root).
_WRAPPER_VALUE_OPTIONS = {
    "flock": frozenset({"-w", "--timeout", "-E", "--conflict-exit-code",
                        "-c", "--command"}),
    "chroot": frozenset({"--userspec", "--groups"}),
    "chrt": frozenset({"-T", "--sched-runtime", "-P", "--sched-period",
                       "-D", "--sched-deadline"}),
}


def _wrapper_option_needs_value(wrapper: str, arg: str) -> bool:
    options = _WRAPPER_VALUE_OPTIONS.get(wrapper, ())
    if arg in options:
        return True
    if not arg.startswith("-") or arg.startswith("--"):
        return False
    for index, letter in enumerate(arg[1:], start=1):
        if f"-{letter}" in options:
            return index == len(arg) - 1  # remaining characters are an attached value
    return False


def _flock_short_command_option(arg: str) -> bool:
    if not arg.startswith("-") or arg.startswith("--"):
        return False
    for letter in arg[1:]:
        if letter == "c":
            return True
        if letter in "wE":
            break  # remaining characters belong to this option's value
    return False


def _flock_uses_shell(args: list[str]) -> bool:
    """Inspect flock options and its command position, not the command's arguments."""
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            index += 1
            break
        if not arg.startswith("-") or arg == "-":
            break
        if (arg == "--command" or arg.startswith("--command=")
                or _flock_short_command_option(arg)):
            return True
        index += 2 if _wrapper_option_needs_value("flock", arg) else 1
    # The first positional is the lock; flock also accepts -c after it.
    command_index = index + 1
    return command_index < len(args) and (
        args[command_index] in ("-c", "--command")
        or args[command_index].startswith("--command=")
    )

# Wrappers that take the whole command as ONE string via -c / --command.
_STRING_COMMAND_WRAPPERS = frozenset({"flock", "runuser", "sg", "su", "script"})

# GNU find tests and actions whose next argument is data, even if it resembles
# another predicate. -fprintf consumes both a file name and a format string.
_FIND_VALUE_OPTIONS = frozenset({
    "-D", "-regextype", "-files0-from", "-maxdepth", "-mindepth", "-amin",
    "-anewer", "-atime", "-cmin", "-cnewer", "-context", "-ctime", "-fstype",
    "-gid", "-group", "-ilname", "-iname", "-inum", "-ipath", "-iwholename",
    "-iregex", "-links", "-lname", "-mmin", "-mtime", "-name", "-newer",
    "-path", "-perm", "-regex", "-samefile", "-size", "-type", "-uid",
    "-used", "-user", "-wholename", "-xtype", "-printf", "-fprint0", "-fprint",
    "-fls",
})


def _check_hard_deny(argv: list[str], positions: dict[int, int]) -> list[str]:
    """Check for hard-deny patterns. Returns list of reason codes."""
    reasons: list[str] = []
    if len(argv) < 1:
        return reasons

    # Walk argv tracking "command positions": argv[0], and the first real word after a
    # wrapper (env, nohup, timeout 5, nice -n 10, xargs, find -exec, cmd /c, ...).
    # Options, numbers and VAR=value assignments between a wrapper and its command keep
    # the position open. Hard-deny names and `su` count only in a command position;
    # sudo/doas/runas count anywhere.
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
    if any(
        _is_batch_file(argv[index]) and any(
            any(c in _CMD_METACHARS for c in arg)
            for arg in argv[index + 1:end]
        )
        for index, end in positions.items()
    ):
        reasons.append("batch_file_metacharacters")

    return reasons


def _command_positions(argv: list[str]) -> dict[int, int]:
    """Map command positions to their exclusive argv end, including find actions."""
    positions: dict[int, int] = {}
    in_command_position = True
    after_wrapper = False
    after_option = False  # previous token was a wrapper option that may take a value
    skip = 0  # leading non-command positionals still owed to the current wrapper
    skip_option_value = False
    options_done = False
    wrapper = ""
    find_active = False
    find_action = ""
    find_action_positions: list[int] = []
    find_values = 0
    for i, arg in enumerate(argv):
        if find_action and (arg == ";" or (find_action in ("-exec", "-execdir")
                                           and arg == "+" and i > 0 and argv[i - 1] == "{}")):
            for position in find_action_positions:
                positions[position] = i
            find_action_positions.clear()
            find_action = ""
        if find_values:
            find_values -= 1
            continue
        if find_active and not find_action:
            if arg == "-fprintf":
                find_values = 2
                continue
            if arg in _FIND_VALUE_OPTIONS or re.fullmatch(r"-newer[acmB][acmtB]", arg):
                find_values = 1
                continue
        if skip_option_value:
            skip_option_value = False
            continue
        if after_wrapper and skip > 0 and not options_done and arg == "--":
            options_done = True
            continue
        if (after_wrapper and skip > 0 and not options_done
                and _wrapper_option_needs_value(wrapper, arg)):
            skip_option_value = True
            continue
        if in_command_position and skip == 0:
            positions[i] = len(argv)
            if find_action:
                find_action_positions.append(i)
        name = _base_exe(arg)
        if i in positions and name == "find":
            find_active = True
        find_action_start = (find_active and not find_action
                             and arg in ("-exec", "-execdir", "-ok", "-okdir"))
        if find_action_start:
            find_action = name
        if (i in positions and name in _COMMAND_WRAPPERS) or find_action_start:
            in_command_position = after_wrapper = True
            after_option = False
            wrapper = name
            skip = _WRAPPER_LEADING_ARGS.get(name, 0)
            options_done = False
        elif (after_wrapper and skip > 0 and (options_done or not arg.startswith("-"))
              and not after_option):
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


def _is_wrapper_operand(arg: str) -> bool:
    """An option / number / assignment that sits between a wrapper and its command."""
    if arg.startswith("-") or "=" in arg:
        return True
    if arg.startswith("/") and 1 < len(arg) <= 3:  # Windows switches: cmd /c, start /b
        return True
    return arg.replace(".", "", 1).isdigit()  # timeout 5, nice -n 10, sleep 0.5


def _check_allowlisted(argv: list[str]) -> list[str]:
    """Check if command is allowlisted. Returns list of reason codes."""
    if not argv:
        return []

    exe = _get_executable_name(argv)

    # Direct allowlist match
    if exe.removesuffix(".exe") in ALLOWLISTED_EXECUTABLES:
        return [f"allowlisted_executable:{exe}"]

    # Git with safe subcommand
    if exe in ("git", "git.exe") and len(argv) > 1:
        _, subcommand, _ = _split_git(argv)
        if subcommand in SAFE_GIT_SUBCOMMANDS:
            return [f"git_safe_subcommand:{subcommand}"]
    return []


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
_PIPX_RUN_VALUE_OPTS = frozenset({
    "--index-url", "--pip-args", "--python", "--python-path", "--spec", "--suffix",
})

_NPM_SUBCOMMAND_VALUE_OPTS = frozenset({
    "--access", "--auth-type", "--cache", "--fetch-retries", "--fetch-timeout",
    "--fund", "--loglevel", "--otp", "--prefix", "--registry", "--scope",
    "--tag", "--userconfig", "--workspace", "-w",
})
_NPM_REGISTRY_MUTATIONS = frozenset({
    "publish", "unpublish", "deprecate", "undeprecate", "login", "adduser", "logout",
    "token",
})
_CARGO_REGISTRY_MUTATIONS = frozenset({"publish", "yank", "owner", "login", "logout"})
_PACKAGE_UPLOAD_COMMANDS = {
    "twine": frozenset({"upload"}),
    "poetry": frozenset({"publish"}),
    "hatch": frozenset({"publish"}),
    "flit": frozenset({"publish"}),
    "pdm": frozenset({"publish"}),
    "pnpm": frozenset({"publish", "unpublish"}),
    "yarn": frozenset({"publish"}),
    "bun": frozenset({"publish"}),
    "deno": frozenset({"publish"}),
    "gem": frozenset({"push", "yank"}),
}
_PACKAGE_MANAGER_VALUE_OPTS = frozenset({
    "--auth", "--config", "--config-dir", "--config-file", "--cwd", "--dir",
    "--directory", "--filter", "--index", "--manifest-path", "--password",
    "--password-env-var", "--project", "--repo", "--repository", "--repository-url",
    "--target-dir", "--user", "--username", "--username-env-var", "-C", "-p", "-r",
})
_CARGO_BUILTIN_SUBCOMMANDS = frozenset({
    "add", "b", "bench", "build", "c", "check", "clean", "clippy", "config",
    "d", "doc", "fetch", "fix", "fmt", "generate-lockfile", "help", "info", "init",
    "install", "locate-project", "login", "logout", "metadata", "new", "owner",
    "package", "pkgid", "publish", "r", "read-manifest", "remove", "rm", "run",
    "rustc", "rustdoc", "search", "t", "test", "tree", "uninstall", "update",
    "vendor", "verify-project", "version", "yank",
})
_NPM_MUTATING_SUBCOMMANDS = {
    "owner": frozenset({"add", "rm", "remove"}),
    "access": frozenset({
        "public", "restricted", "grant", "revoke", "set", "2fa-required", "2fa-not-required",
    }),
    "dist-tag": frozenset({"add", "rm", "remove"}),
    "org": frozenset({"add", "rm", "remove", "set", "edit"}),
}


def _first_subcommand(args: list[str], value_opts: frozenset[str]) -> tuple[str, int]:
    """Find a CLI subcommand after leading options and their values."""
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return (args[i + 1].lower(), i + 1) if i + 1 < len(args) else ("", i + 1)
        if arg.startswith("-"):
            option = arg.split("=", 1)[0]
            i += 2 if "=" not in arg and option in value_opts else 1
            continue
        if arg.startswith("+") and len(arg) > 1:  # cargo +toolchain
            i += 1
            continue
        return arg.lower(), i
    return "", len(args)


def _package_manager_subcommand(exe: str, args: list[str]) -> tuple[str, int]:
    options = _PACKAGE_MANAGER_VALUE_OPTS
    if exe == "pnpm":
        # pnpm's -r and -p are switches, while -F consumes a package selector.
        options = (options - {"-r", "-p"}) | {"-F"}
    sub, index = _first_subcommand(args, options)
    if exe == "yarn" and index < len(args):
        first = args[index]
        if first in {".", ".."} or "/" in first or "\\" in first:
            # Yarn also accepts a working directory before the command.
            offset = index + 1
            sub, index = _first_subcommand(args[offset:], _PACKAGE_MANAGER_VALUE_OPTS)
            index += offset
    return sub, index


def _check_registry_mutations(argv: list[str]) -> list[str]:
    """Prompt before package publication or registry/account mutations."""
    if not argv:
        return []
    exe = _base_exe(argv[0])
    args = argv[1:]
    if exe == "npm":
        sub, index = _first_subcommand(args, _NPM_SUBCOMMAND_VALUE_OPTS)
        sub = {"author": "owner", "dist-tags": "dist-tag"}.get(sub, sub)
        if sub in _NPM_REGISTRY_MUTATIONS:
            return [f"npm_registry_mutation:{sub}"]
        if sub in _NPM_MUTATING_SUBCOMMANDS and len(args) > index + 1:
            action = args[index + 1].lower()
            if action in _NPM_MUTATING_SUBCOMMANDS[sub]:
                return [f"npm_registry_mutation:{sub}_{action}"]
        if sub == "profile" and len(args) > index + 1 and args[index + 1].lower() in {
            "enable-2fa", "disable-2fa", "set",
        }:
            return [f"npm_registry_mutation:profile_{args[index + 1].lower()}"]
    elif exe == "cargo":
        sub, _ = _first_subcommand(args, frozenset({"--config", "--manifest-path", "--target-dir", "--color"}))
        if sub in _CARGO_REGISTRY_MUTATIONS and sub != "owner":
            return [f"cargo_registry_mutation:{sub}"]
        if sub == "owner" and any(arg.lower() in {"--add", "--remove"} for arg in args):
            return ["cargo_registry_mutation:owner"]
    elif exe == "uv":
        sub, _ = _first_subcommand(
            args, frozenset({"--config-file", "--directory", "--index", "--project"})
        )
        if sub == "publish":
            return ["uv_registry_mutation:publish"]
    elif exe in _PACKAGE_UPLOAD_COMMANDS:
        sub, index = _package_manager_subcommand(exe, args)
        if sub in _PACKAGE_UPLOAD_COMMANDS[exe]:
            return [f"registry_upload:{exe}_{sub}"]
        if exe == "yarn" and sub in {"npm", "tag"}:
            words = [arg.lower() for arg in args[index + 1:]]
            if sub == "tag":
                words.insert(0, "tag")
            if words and words[0] in {"publish", "unpublish", "deprecate", "login", "logout"}:
                return [f"registry_upload:yarn_npm_{words[0]}"]
            if len(words) > 1 and (words[0], words[1]) in {
                ("tag", "add"), ("tag", "remove"), ("stage", "approve"), ("stage", "reject"),
            }:
                return [f"registry_upload:yarn_npm_{words[0]}_{words[1]}"]
    elif exe == "docker":
        sub, index = _first_subcommand(
            args, frozenset({"--config", "--context", "--host", "--log-level", "-H"})
        )
        nested = args[index + 1].lower() if len(args) > index + 1 else ""
        if sub == "push":
            return ["registry_upload:docker_push"]
        if sub == "login":
            return ["registry_upload:docker_login"]
        if sub in {"image", "manifest"} and nested == "push":
            return [f"registry_upload:docker_{sub}_push"]
        if sub == "buildx" and nested == "build" and any(arg.lower() == "--push" for arg in args):
            return ["registry_upload:docker_buildx_push"]
    elif exe == "gh":
        sub, index = _first_subcommand(args, frozenset({"--repo", "--hostname", "-R"}))
        nested = args[index + 1].lower() if len(args) > index + 1 else ""
        if sub == "release" and nested in {"create", "new", "upload", "edit", "delete", "delete-asset"}:
            return [f"registry_upload:gh_release_{'create' if nested == 'new' else nested}"]
    return []


def _check_cargo_external_subcommand(argv: list[str]) -> list[str]:
    """Cargo resolves unknown subcommands as external cargo-* programs."""
    if not argv or _base_exe(argv[0]) != "cargo":
        return []
    sub, _ = _first_subcommand(
        argv[1:], frozenset({"--config", "--manifest-path", "--target-dir", "--color"})
    )
    if sub and sub not in _CARGO_BUILTIN_SUBCOMMANDS:
        return ["cargo_external_subcommand"]
    return []


_DOCKER_GLOBAL_VALUE_OPTS = frozenset({"--config", "--context", "--host", "--log-level", "-H"})
_DOCKER_RUNTIME_ACTIONS = frozenset({
    "build", "create", "exec", "kill", "restart", "rm", "run", "start", "stop", "update",
})
_DOCKER_COMPOSE_VALUE_OPTS = frozenset({
    "--ansi", "--env-file", "--file", "-f", "--parallel", "--profile",
    "--project-directory", "--project-name", "-p", "--progress", "--timeout",
})
_DOCKER_COMPOSE_READ_ONLY = frozenset({
    "config", "events", "help", "images", "logs", "ls", "port", "ps", "stats",
    "top", "version", "wait",
})
_DOCKER_BUILTIN_COMMANDS = frozenset({
    "attach", "bake", "build", "builder", "checkpoint", "commit", "config",
    "container", "context", "cp", "create", "diff", "events", "exec", "export",
    "history", "image", "images", "import", "info", "inspect", "kill", "load",
    "login", "logout", "logs", "manifest", "network", "node", "pause", "plugin",
    "port", "ps", "pull", "push", "rename", "restart", "rm", "rmi", "run", "save",
    "search", "secret", "service", "stack", "start", "stats", "stop",
    "swarm", "system", "tag", "top", "unpause", "update", "version", "volume", "wait",
})
_DOCKER_CLI_PLUGIN_COMMANDS = frozenset({
    "agent", "ai", "buildx", "compose", "debug", "desktop", "dhi", "extension",
    "init", "mcp", "model", "offload", "pass", "scout",
})
_DOCKER_GROUP_READ_ONLY = {
    "builder": frozenset({"du", "inspect", "ls"}),
    "config": frozenset({"inspect", "ls"}),
    "container": frozenset({"diff", "export", "inspect", "logs", "ls", "port", "stats", "top", "wait"}),
    "context": frozenset({"inspect", "ls"}),
    "image": frozenset({"history", "inspect", "ls", "save"}),
    "network": frozenset({"inspect", "ls"}),
    "node": frozenset({"inspect", "ls", "ps"}),
    "plugin": frozenset({"inspect", "ls"}),
    "secret": frozenset({"inspect", "ls"}),
    "service": frozenset({"inspect", "logs", "ls", "ps"}),
    "stack": frozenset({"ls", "ps", "services"}),
    "system": frozenset({"df"}),
    "volume": frozenset({"inspect", "ls"}),
}
_DOCKER_READ_ONLY_ROOT = frozenset({
    "diff", "events", "history", "images", "info", "inspect", "logs", "port", "ps",
    "search", "stats", "top", "version", "wait", "help",
})


def _check_docker_runtime(argv: list[str]) -> list[str]:
    """Prompt before Docker daemon commands that execute or mutate containers."""
    if not argv:
        return []
    exe = _base_exe(argv[0])
    args = argv[1:]
    if exe == "docker-compose":
        sub, index = _first_subcommand(args, _DOCKER_COMPOSE_VALUE_OPTS)
        if not sub:
            return []
        if index == 0 and sub in _DOCKER_COMPOSE_READ_ONLY:
            return []
        return ["docker_daemon_executes_or_mutates_containers"]
    if exe != "docker":
        return []

    sub, index = _first_subcommand(args, _DOCKER_GLOBAL_VALUE_OPTS)
    if not sub:
        if any(arg.lower() in {"--version", "-v"} for arg in args) and not any(
            arg.lower() in {"--help", "-h"} for arg in args
        ):
            return []
        # Root help/default usage validates discovered plugins by executing their
        # metadata command before displaying them.
        return ["docker_plugin_discovery_executes_metadata"]
    if sub in _DOCKER_CLI_PLUGIN_COMMANDS:
        return ["docker_external_cli_plugin"]
    if sub not in _DOCKER_BUILTIN_COMMANDS:
        # Docker resolves unknown top-level commands to user-installed CLI plugins.
        return ["docker_external_cli_plugin"]
    if sub in _DOCKER_RUNTIME_ACTIONS:
        return ["docker_daemon_executes_or_mutates_containers"]
    if sub == "context":
        context_sub, _ = _first_subcommand(args[index + 1:], frozenset())
        if context_sub in {"create", "remove", "rm", "update", "use"}:
            return ["docker_context_changes_daemon_target"]
    if sub in {"system", "volume", "image", "container", "network"}:
        nested, _ = _first_subcommand(args[index + 1:], _PACKAGE_MANAGER_VALUE_OPTS)
        if nested == "prune":
            return ["docker_daemon_prunes_resources"]
    if sub in _DOCKER_GROUP_READ_ONLY:
        nested, _ = _first_subcommand(args[index + 1:], _PACKAGE_MANAGER_VALUE_OPTS)
        if nested and nested not in _DOCKER_GROUP_READ_ONLY[sub]:
            return ["docker_daemon_executes_or_mutates_containers"]
    if sub not in _DOCKER_READ_ONLY_ROOT and sub not in _DOCKER_GROUP_READ_ONLY:
        return ["docker_daemon_executes_or_mutates_containers"]
    return []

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
    elif exe == "pipx" and args and args[0].lower() == "run":
        cands = _launch_candidates(args[1:], _PIPX_RUN_VALUE_OPTS)
    elif exe == "npx":
        cands = _launch_candidates(args, _NPX_VALUE_OPTS, _NPX_SHELL_OPTS)
    elif exe == "npm" and args and args[0].lower() in ("exec", "x"):
        cands = _launch_candidates(args[1:], _NPX_VALUE_OPTS, _NPX_SHELL_OPTS)
    elif exe in {"pnpx", "pnx"}:
        cands = _launch_candidates(args, (_PACKAGE_MANAGER_VALUE_OPTS - {"-r"}) | {"--package", "-F"})
    elif exe in {"yarn", "pnpm"}:
        sub, index = _package_manager_subcommand(exe, args)
        if sub in {"dlx", "exec"}:
            options = _PACKAGE_MANAGER_VALUE_OPTS | {"--package", "-F"}
            if exe == "pnpm":
                options -= {"-r"} if sub == "dlx" else {"-r", "-p"}
            cands = _launch_candidates(args[index + 1:], options)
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
    return _classify_command(argv, {}, [MAX_CLASSIFICATION_WORK], 0)


def _classification_limit(reason: str) -> ClassificationResult:
    # An analysis limit must never leave unexamined command positions overridable:
    # a deeper wrapper could hide a hard-denied executable from the scan.
    return ClassificationResult(
        category=CommandCategory.HARD_DENY,
        reason_codes=[f"classification_{reason}_limit"],
    )


def _classify_command(
    argv: list[str],
    cache: dict[tuple[str, ...], ClassificationResult],
    remaining_work: list[int],
    depth: int,
) -> ClassificationResult:
    if len(argv) > MAX_CLASSIFIER_ARGUMENTS:
        return _classification_limit("argument_count")
    if sum(len(arg) for arg in argv) > MAX_CLASSIFIER_CHARACTERS:
        return _classification_limit("input_size")
    if depth > MAX_CLASSIFICATION_DEPTH:
        return _classification_limit("depth")

    key = tuple(argv)
    cached = cache.get(key)
    if cached is not None:
        return cached
    if remaining_work[0] <= 0:
        return _classification_limit("work")
    remaining_work[0] -= 1

    positions = _command_positions(argv)
    outer = _classify_flat(argv, positions)
    if not argv:
        cache[key] = outer
        return outer
    # Everything that may start a command: a launcher's target (uv run X, npx X) and
    # each command position after a wrapper (env X, nohup X, timeout 5 X, xargs X,
    # find -exec X). Each is classified as a whole command, recursively.
    def candidates():
        yield from _launched_argvs(argv)
        for index in sorted(positions):
            if index > 0:
                yield argv[index:positions[index]]

    inner = outer
    for candidate in candidates():
        if remaining_work[0] <= 0:
            inner = _classification_limit("work")
            break
        remaining_work[0] -= 1
        nested = _classify_command(candidate, cache, remaining_work, depth + 1)
        if _SEVERITY[nested.category] > _SEVERITY[inner.category]:
            inner = nested
        elif nested.category == inner.category and nested.reason_codes:
            inner = ClassificationResult(
                category=inner.category,
                reason_codes=list(dict.fromkeys(inner.reason_codes + nested.reason_codes)),
                resolved_executable=inner.resolved_executable,
            )
    if inner.category == outer.category:
        reasons = list(dict.fromkeys(outer.reason_codes + inner.reason_codes))
        result = outer if reasons == outer.reason_codes else ClassificationResult(
            category=outer.category,
            reason_codes=reasons,
            resolved_executable=outer.resolved_executable,
        )
    else:
        result = ClassificationResult(
            category=inner.category,
            reason_codes=[f"launched_by:{_base_exe(argv[0])}", *inner.reason_codes],
            resolved_executable=outer.resolved_executable,
        )
    cache[key] = result
    return result


def _classify_flat(argv: list[str], positions: dict[int, int]) -> ClassificationResult:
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

    # Rule order is security-sensitive: the first matching category wins.
    for category, check in (
        (CommandCategory.HARD_DENY, _check_hard_deny),
        (CommandCategory.DANGEROUS, _check_dangerous_patterns),
    ):
        reasons = check(argv, positions)
        if reasons:
            return ClassificationResult(
                category=category,
                reason_codes=reasons,
                resolved_executable=resolved,
            )

    reasons = _check_allowlisted(argv)
    return ClassificationResult(
        category=CommandCategory.ALLOWLISTED if reasons else CommandCategory.UNKNOWN,
        reason_codes=reasons or ["not_in_allowlist"],
        resolved_executable=resolved,
    )
