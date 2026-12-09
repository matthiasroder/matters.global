"""Install the Beads executable and set up tracking in a Matters code project."""

import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen


VERSION = "1.3.2"
# SHA-256 digests of the published gastownhall/beads v1.3.2 release assets.
ARCHIVES = {
    ("darwin", "amd64"): "255ac728729fdf431c3dd0d23ac03cce6d51998cc88a883ec8bc7be9323b0b05",
    ("darwin", "arm64"): "b29b44499d11944bb5cecdd60b49eaf1481f4c3fe031ab45a2df1a36dadb8445",
    ("linux", "amd64"): "c6ea3281f6ff82628351b2d0967c9eb85862c8a0ec0ebc24e63e645c8b02462e",
    ("linux", "arm64"): "39b34a1246b7216031a98ae838c785a7dbba29cf9f50f109114ac462a4b85e7c",
}


def beads_executable():
    installed = shutil.which("bd")
    if installed:
        return Path(installed).resolve()
    destination = Path.home() / ".local/bin/bd"
    if destination.exists() or destination.is_symlink():
        if destination.is_file() and os.access(destination, os.X_OK):
            return destination
        raise ValueError(f"Expected an executable at {destination}")
    system = platform.system().lower()
    machine = platform.machine().lower()
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(machine, machine)
    digest = ARCHIVES.get((system, arch))
    if digest is None:
        raise ValueError(f"Install Beads (bd) {VERSION} on {system}/{machine}, then rerun project init.")
    filename = f"beads_{VERSION}_{system}_{arch}.tar.gz"
    url = f"https://github.com/gastownhall/beads/releases/download/v{VERSION}/{filename}"
    print(f"Installing Beads {VERSION} at {destination}", file=sys.stderr)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / filename
        checksum = hashlib.sha256()
        try:
            with urlopen(url, timeout=60) as response, archive.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    checksum.update(chunk)
                    stream.write(chunk)
        except OSError as error:
            raise ValueError(f"Could not download Beads from {url}: {error}. Install bd or retry.") from error
        if checksum.hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {filename}. Install bd or retry.")
        binary = Path(tmp) / "bd"
        with tarfile.open(archive, "r:gz") as bundle:
            member = next(m for m in bundle if m.name in ("bd", "./bd") and m.isfile())
            with bundle.extractfile(member) as source, binary.open("wb") as output:
                shutil.copyfileobj(source, output)
        binary.chmod(0o755)
        try:
            os.link(binary, destination)
        except FileExistsError:
            # A simultaneous installer may have already published the executable.
            if not destination.is_file() or not os.access(destination, os.X_OK):
                raise
    return destination


def init_beads(root, executable):
    env = os.environ.copy()
    for key in ("BEADS_DB", "BEADS_DOLT_DATA_DIR", "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        env.pop(key, None)
    env["BEADS_DIR"] = str(root / ".beads")
    env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", "")
    if not shutil.which("bd"):
        print(f"Add {executable.parent} to PATH to use bd in your shell.", file=sys.stderr)
    args = [str(executable), "init", "--init-if-missing", "--non-interactive", "--skip-agents", "--quiet"]
    if not (root / ".beads/metadata.json").exists():
        prefix = re.sub(r"[^a-zA-Z0-9_-]+", "-", root.name).strip("-")
        if not re.match(r"[a-zA-Z_]", prefix):
            prefix = "project-" + prefix if prefix else "project"
        args.extend(["--prefix", prefix])

    # bd 1.3.2 stages files and commits the entire index during init. Give it
    # a locked, disposable index so setup cannot commit anyone's staged work.
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "index.lock").touch()
        subprocess.run(args, cwd=root, env={**env, "GIT_INDEX_FILE": str(Path(tmp) / "index")}, check=True)
    for agent in ("codex", "claude"):
        setup = [str(executable), "setup", agent]
        check = [*setup, "--check"]
        if subprocess.run(check, cwd=root, env=env, capture_output=True).returncode:
            subprocess.run(setup, cwd=root, env=env, check=True)
            subprocess.run(check, cwd=root, env=env, check=True)
    subprocess.run([executable, "ready", "--json"], cwd=root, env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "-I", "-m", "matters.beads_verify", "install"],
                   cwd=root, env=env, check=True)
