"""Install the project hooks used by an explicitly attached Matters follow run."""

import copy
import json
import os
from pathlib import Path
import re
import shlex
import stat
import sys
import tempfile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


EVENT_TIMEOUTS = {"Stop": 10, "Interrupt": 3}


def _read_text(path):
    return path.read_bytes().decode("utf-8") if path.exists() else ""


def _validate_paths(root):
    if root.exists() and not root.is_dir():
        raise ValueError(f"Expected a workspace directory at {root}")
    directory = root / ".codex"
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError(f"Expected a project directory at {directory}")
    for name in ("hooks.json", "config.toml", ".gitignore"):
        path = directory / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular project file at {path}")


def _ours(handler, command):
    if not isinstance(handler, dict) or handler.get("type") != "command":
        return False
    previous = handler.get("command")
    if previous == command:
        return True
    if not isinstance(previous, str):
        return False
    try:
        return shlex.split(previous)[-3:] == ["-m", "matters.cli", "codex-stop"]
    except ValueError:
        return False


def _merge_event(groups, command, timeout, path, event):
    if not isinstance(groups, list):
        raise ValueError(f"Expected a list for hooks.{event} in {path}")
    merged = []
    installed = False
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
            raise ValueError(f"Expected hook-handler groups for hooks.{event} in {path}")
        result = copy.deepcopy(group)
        handlers = []
        for handler in result["hooks"]:
            if not isinstance(handler, dict):
                raise ValueError(f"Expected a hook-handler object for hooks.{event} in {path}")
            if not _ours(handler, command):
                handlers.append(handler)
            elif not installed:
                handler.update(type="command", command=command, timeout=timeout)
                # Stop must run synchronously in order to request continuation.
                handler.pop("async", None)
                handlers.append(handler)
                installed = True
        result["hooks"] = handlers
        # A duplicate group containing only our handler has no remaining work.
        # Preserve any independently supplied group metadata, even on an empty group.
        if handlers or set(result) - {"hooks", "matcher"}:
            merged.append(result)
    if not installed:
        merged.append({"hooks": [{"type": "command", "command": command, "timeout": timeout}]})
    return merged


def _hooks_text(text, path, command):
    def unique_keys(pairs):
        value = {}
        for key, child in pairs:
            if key in value:
                raise ValueError(f"Duplicate JSON key {key!r}")
            value[key] = child
        return value

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    try:
        document = json.loads(text, object_pairs_hook=unique_keys,
                              parse_constant=invalid_constant) if text.strip() else {}
    except ValueError as error:
        raise ValueError(f"Invalid Codex hook JSON at {path}: {error}") from error
    if not isinstance(document, dict) or not isinstance(document.get("hooks", {}), dict):
        raise ValueError(f"Expected a Codex hooks object at {path}")
    hooks = document.setdefault("hooks", {})
    for event, timeout in EVENT_TIMEOUTS.items():
        hooks[event] = _merge_event(hooks.get(event, []), command, timeout, path, event)
    # Keep a byte-identical existing file when no semantic change is needed.
    if text.strip() and json.loads(text) == document:
        return text
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _config_text(text, path):
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"Invalid Codex configuration at {path}: {error}") from error
    features = document.get("features", {})
    if not isinstance(features, dict):
        raise ValueError(f"Expected a features table in {path}")
    if "hooks" in features:
        if features["hooks"] is True:
            return text
        if features["hooks"] is False:
            raise ValueError(f"Codex hooks are explicitly disabled in {path}; enable them before following Matters.")
        raise ValueError(f"Expected a boolean features.hooks setting in {path}")

    expected = copy.deepcopy(document)
    expected.setdefault("features", {})["hooks"] = True
    newline = "\r\n" if "\r\n" in text else "\n"

    def valid(candidate):
        try:
            return tomllib.loads(candidate) == expected
        except tomllib.TOMLDecodeError:
            return False

    # Validate each minimal insertion against the parsed original. This also
    # avoids treating a table-like line inside a multiline string as a table.
    candidates = []
    if "features" not in document:
        prefix = text + (newline if text and not text.endswith("\n") else "")
        candidates.append(prefix + newline + "[features]" + newline + "hooks = true" + newline)
    table = re.compile(r"(?m)^[ \t]*\[[ \t]*(?:features|\"features\"|'features')[ \t]*\][ \t]*(?:#[^\r\n]*)?(?:\r?\n|$)")
    for match in table.finditer(text):
        header = match.group()
        separator = "" if header.endswith("\n") else newline
        candidates.append(text[:match.end()] + separator + "hooks = true" + newline + text[match.end():])
    inline = re.compile(r"(?m)^([ \t]*(?:features|\"features\"|'features')[ \t]*=[ \t]*\{)([^\r\n]*)(\}[ \t]*(?:#[^\r\n]*)?)$")
    for match in inline.finditer(text):
        value = "hooks = true" + (", " if match.group(2).strip() else "")
        candidates.append(text[:match.end(1)] + value + text[match.end(1):])
    candidates.append("features.hooks = true" + newline + text)
    for candidate in candidates:
        if valid(candidate):
            return candidate
    raise ValueError(f"Cannot safely enable Codex hooks while preserving the configuration at {path}")


def _ignore_text(text):
    own_rule = None
    for line in text.splitlines():
        if line.strip() == "matters-follow/":
            own_rule = True
        elif line.strip() == "!matters-follow/":
            own_rule = False
    if own_rule:
        return text
    return text + ("\n" if text and not text.endswith("\n") else "") + "matters-follow/\n"


def _plan(root, command):
    root = Path(root).expanduser().resolve()
    _validate_paths(root)
    if command is None:
        command = shlex.join([sys.executable, "-m", "matters.cli", "codex-stop"])
    if not isinstance(command, str) or not command.strip():
        raise ValueError("The Matters hook command must be nonempty text")
    directory = root / ".codex"
    paths = {name: directory / name for name in ("hooks.json", "config.toml", ".gitignore")}
    originals = {name: _read_text(path) for name, path in paths.items()}
    replacements = {
        "hooks.json": _hooks_text(originals["hooks.json"], paths["hooks.json"], command),
        "config.toml": _config_text(originals["config.toml"], paths["config.toml"]),
        ".gitignore": _ignore_text(originals[".gitignore"]),
    }
    return root, paths, originals, replacements, command


def validate_follow_hooks(root):
    """Check hook destinations and configuration without creating any files."""
    _plan(root, None)


def install_follow_hooks(root, command=None):
    """Merge follow hooks, preserving unrelated configuration and user disablement.

    Each changed file is staged completely and published atomically after all
    three inputs have been validated. Codex still requires its normal hook trust
    review; this function does not grant trust or activate a follow run.
    """
    root, paths, originals, replacements, command = _plan(root, command)
    changed = [name for name in paths if originals[name] != replacements[name]]
    staged = []
    try:
        if changed:
            (root / ".codex").mkdir(parents=True, exist_ok=True)
        for name in changed:
            path = paths[name]
            mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
            fd, temporary = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=path.parent)
            temporary = Path(temporary)
            staged.append((temporary, path))
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                stream.write(replacements[name])
                stream.flush()
                os.fsync(stream.fileno())
            temporary.chmod(mode)
        for temporary, path in staged:
            _validate_paths(root)
            os.replace(temporary, path)
    finally:
        for temporary, _path in staged:
            temporary.unlink(missing_ok=True)
    return {"hooks_file": str(paths["hooks.json"]), "events": list(EVENT_TIMEOUTS),
            "command": command, "changed": [str(paths[name]) for name in changed]}
