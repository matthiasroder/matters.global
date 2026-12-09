import json
import os
from pathlib import Path
import shlex

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from matters.codex_hooks import install_follow_hooks, validate_follow_hooks


COMMAND = shlex.join(["/tools/python with spaces", "-m", "matters.cli", "codex-stop"])


def handlers(document, event):
    return [handler for group in document["hooks"][event] for handler in group["hooks"]]


def test_install_adds_synchronous_hooks_without_starting_a_run(tmp_path):
    result = install_follow_hooks(tmp_path, COMMAND)
    assert result["hooks_file"] == str(tmp_path / ".codex/hooks.json")
    assert result["events"] == ["Stop", "Interrupt"]
    hooks = json.loads((tmp_path / ".codex/hooks.json").read_text())
    assert handlers(hooks, "Stop") == [{"type": "command", "command": COMMAND, "timeout": 10}]
    assert handlers(hooks, "Interrupt") == [{"type": "command", "command": COMMAND, "timeout": 3}]
    assert tomllib.loads((tmp_path / ".codex/config.toml").read_text())["features"]["hooks"] is True
    assert (tmp_path / ".codex/.gitignore").read_text() == "matters-follow/\n"
    assert not (tmp_path / ".codex/matters-follow").exists()
    assert not (tmp_path / ".matters").exists()


def test_installer_preserves_unrelated_handlers_settings_and_metadata(tmp_path):
    codex = tmp_path / ".codex"
    codex.mkdir()
    stop = {"type": "command", "command": "custom-stop-check", "timeout": 19}
    interrupt = {"type": "mcp_tool", "server": "audit", "tool": "interrupted"}
    prompt = {"matcher": "", "hooks": [{"type": "command", "command": "load-context"}]}
    document = {"description": "Project policies", "metadata": {"team": "test"}, "hooks": {
        "Stop": [{"matcher": "unused", "description": "Own policy", "hooks": [stop]}],
        "Interrupt": [{"hooks": [interrupt]}], "UserPromptSubmit": [prompt],
    }}
    (codex / "hooks.json").write_text(json.dumps(document))
    config = '# local preferences\nmodel = "a-model"\n[features] # retain this comment\nfoo = true\n[mcp_servers.demo]\ncommand = "demo"\n'
    (codex / "config.toml").write_text(config)
    (codex / ".gitignore").write_text("# existing\nprivate-cache/\n")

    install_follow_hooks(tmp_path, COMMAND)
    result = json.loads((codex / "hooks.json").read_text())
    assert result["description"] == document["description"]
    assert result["metadata"] == document["metadata"]
    assert result["hooks"]["Stop"][0] == document["hooks"]["Stop"][0]
    assert result["hooks"]["Interrupt"][0] == document["hooks"]["Interrupt"][0]
    assert result["hooks"]["UserPromptSubmit"] == [prompt]
    modified = (codex / "config.toml").read_text()
    assert modified.replace("hooks = true\n", "") == config
    assert tomllib.loads(modified)["mcp_servers"]["demo"]["command"] == "demo"
    assert (codex / ".gitignore").read_text() == "# existing\nprivate-cache/\nmatters-follow/\n"
    snapshot = {p.name: p.read_bytes() for p in codex.iterdir()}
    assert install_follow_hooks(tmp_path, COMMAND)["changed"] == []
    assert snapshot == {p.name: p.read_bytes() for p in codex.iterdir()}


def test_existing_matters_handlers_are_upgraded_once_and_deduplicated(tmp_path):
    codex = tmp_path / ".codex"
    codex.mkdir()
    previous = {"type": "command", "command": "/old/python -m matters.cli codex-stop",
                "timeout": 2, "async": True, "statusMessage": "Checking graph"}
    unrelated = {"type": "command", "command": "other-matters-tool"}
    hooks = {"hooks": {
        "Stop": [{"hooks": [previous, unrelated]}, {"hooks": [previous]}],
        "Interrupt": [{"hooks": [previous, previous, unrelated]}],
    }}
    (codex / "hooks.json").write_text(json.dumps(hooks))
    install_follow_hooks(tmp_path, COMMAND)
    result = json.loads((codex / "hooks.json").read_text())
    for event, timeout in [("Stop", 10), ("Interrupt", 3)]:
        event_handlers = handlers(result, event)
        own = [h for h in event_handlers if h.get("command") == COMMAND]
        assert own == [{"type": "command", "command": COMMAND, "timeout": timeout,
                        "statusMessage": "Checking graph"}]
        assert unrelated in event_handlers
        assert "async" not in own[0]


@pytest.mark.parametrize("config", [
    '# untouched\nmodel = "test"\n',
    '[features]\nfoo = true\n',
    '[ "features" ] # quoted\nfoo = true\n',
    "['features']\nfoo = true\n",
    'features = { foo = true } # inline\nmodel = "test"\n',
    'features = {}\n',
    'features.foo = true\nmodel = "test"\n',
    '# no newline\n[features]',
    '# windows\r\n[features]\r\nfoo = true\r\n',
    'description = """\n[features]\n"""\n[features]\nfoo = true\n',
])
def test_enabling_hooks_preserves_supported_toml_forms(tmp_path, config):
    codex = tmp_path / ".codex"
    codex.mkdir()
    path = codex / "config.toml"
    path.write_bytes(config.encode())
    before = tomllib.loads(config)
    install_follow_hooks(tmp_path, COMMAND)
    after = tomllib.loads(path.read_bytes().decode())
    after["features"].pop("hooks")
    if not after["features"] and "features" not in before:
        after.pop("features")
    assert after == before
    assert '# windows\r\n' not in config or '# windows\r\n' in path.read_bytes().decode()


@pytest.mark.parametrize("contents,expected", [
    ('[features]\nhooks = false\n', "explicitly disabled"),
    ('features = { hooks = false }\n', "explicitly disabled"),
    ('[features]\nhooks = "yes"\n', "boolean"),
    ('features = 4\n', "features table"),
    ('[features\n', "Invalid Codex configuration"),
])
def test_invalid_or_explicitly_disabled_config_is_rejected_before_writes(tmp_path, contents, expected):
    codex = tmp_path / ".codex"
    codex.mkdir()
    path = codex / "config.toml"
    path.write_text(contents)
    with pytest.raises(ValueError, match=expected):
        install_follow_hooks(tmp_path, COMMAND)
    assert path.read_text() == contents
    assert sorted(p.name for p in codex.iterdir()) == ["config.toml"]


@pytest.mark.parametrize("contents", ["not-json", "[]", '{"hooks": []}',
    '{"hooks": {"Stop": {}}}', '{"hooks": {"Stop": [{}]}}',
    '{"hooks": {"Interrupt": [{"hooks": [1]}]}}',
    '{"hooks": {}, "hooks": {}}', '{"description": NaN}'])
def test_invalid_hook_configuration_is_rejected_before_writes(tmp_path, contents):
    codex = tmp_path / ".codex"
    codex.mkdir()
    path = codex / "hooks.json"
    path.write_text(contents)
    with pytest.raises(ValueError):
        install_follow_hooks(tmp_path, COMMAND)
    assert path.read_text() == contents
    assert sorted(p.name for p in codex.iterdir()) == ["hooks.json"]


@pytest.mark.parametrize("name", [".codex", ".codex/hooks.json", ".codex/config.toml", ".codex/.gitignore"])
def test_installer_rejects_symlinks_without_touching_target(tmp_path, name):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside if name == ".codex" else outside / "data"
    if name != ".codex":
        (root / ".codex").mkdir()
        target.write_text("private")
    (root / name).symlink_to(target, target_is_directory=target.is_dir())
    with pytest.raises(ValueError, match="Expected"):
        install_follow_hooks(root, COMMAND)
    assert sorted(p.name for p in outside.iterdir()) == ([] if name == ".codex" else ["data"])
    if target.is_file():
        assert target.read_text() == "private"


def test_validation_is_read_only_and_existing_permissions_are_preserved(tmp_path):
    root = tmp_path / "new"
    validate_follow_hooks(root)
    assert not root.exists()
    install_follow_hooks(root, COMMAND)
    path = root / ".codex/hooks.json"
    path.chmod(0o600)
    install_follow_hooks(root, "/new/python -m matters.cli codex-stop")
    assert os.stat(path).st_mode & 0o777 == 0o600
    assert not list((root / ".codex").glob("*.tmp"))


def test_default_command_uses_the_current_python_interpreter(tmp_path):
    result = install_follow_hooks(tmp_path)
    assert shlex.split(result["command"])[-3:] == ["-m", "matters.cli", "codex-stop"]
    with pytest.raises(ValueError, match="nonempty"):
        install_follow_hooks(tmp_path, "")


def test_staging_failure_leaves_existing_configuration_untouched(tmp_path, monkeypatch):
    from matters import codex_hooks

    codex = tmp_path / ".codex"
    codex.mkdir()
    (codex / "hooks.json").write_text('{"description": "retain"}')
    (codex / "config.toml").write_text('model = "retain"\n')
    snapshot = {p.name: p.read_bytes() for p in codex.iterdir()}
    original = codex_hooks.tempfile.mkstemp
    calls = []

    def stage(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise OSError("disk full")
        return original(**kwargs)

    monkeypatch.setattr(codex_hooks.tempfile, "mkstemp", stage)
    with pytest.raises(OSError, match="disk full"):
        install_follow_hooks(tmp_path, COMMAND)
    assert snapshot == {p.name: p.read_bytes() for p in codex.iterdir()}


def test_run_state_ignore_rule_overrides_a_previous_explicit_negation(tmp_path):
    codex = tmp_path / ".codex"
    codex.mkdir()
    (codex / ".gitignore").write_text('matters-follow/\n!matters-follow/\n')
    install_follow_hooks(tmp_path, COMMAND)
    assert (codex / ".gitignore").read_text().endswith('!matters-follow/\nmatters-follow/\n')
    assert install_follow_hooks(tmp_path, COMMAND)["changed"] == []
