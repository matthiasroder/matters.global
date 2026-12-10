"""Share successful repository checks, never task acceptance or review decisions."""

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import sys
import time


VERSION = 1


def configuration(spec):
    cfg = spec.get("shared_checks")
    if cfg is None:
        return None
    if (not isinstance(cfg, dict) or set(cfg) - {"inputs", "epoch"}
            or not isinstance(cfg.get("inputs"), list) or not cfg["inputs"]
            or any(not isinstance(p, str) or not p.strip() for p in cfg["inputs"])
            or ("epoch" in cfg and (not isinstance(cfg["epoch"], str) or not cfg["epoch"].strip()))):
        raise ValueError("shared_checks needs nonempty inputs and an optional nonempty epoch")
    return cfg


def fingerprint(path):
    """Detect local input changes, including replaced files and symlink targets.

    Use inode, size, mode, mtime and ctime rather than rereading a virtualenv's
    large binaries. Access times do not affect reuse. Inputs must remain stable
    while checks execute; a changed post-run fingerprint prevents publication.
    """
    digest = hashlib.sha256()

    def visit(item, ancestors):
        info = item.lstat()
        digest.update(json.dumps([str(item), info.st_dev, info.st_ino, info.st_mode,
                                  info.st_size, info.st_mtime_ns, info.st_ctime_ns]).encode())
        if stat.S_ISLNK(info.st_mode):
            digest.update(os.readlink(item).encode())
            target = item.resolve(strict=True)
            visit(target, ancestors)
        elif stat.S_ISDIR(info.st_mode):
            ident = (info.st_dev, info.st_ino)
            if ident in ancestors:
                raise ValueError(f"Cycle in shared check input: {item}")
            for child in sorted(item.iterdir()):
                visit(child, ancestors | {ident})
        elif not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Shared check input must be an ordinary file or directory: {item}")

    visit(Path(path).absolute(), set())
    return digest.hexdigest()


def identity(job, env):
    spec = job["spec"]
    repo = Path(spec["path"]).resolve()
    cfg = configuration(spec)
    inputs = {str(repo / p) for p in cfg["inputs"]}
    inputs.add(sys.executable)
    for command in spec["checks"]:
        executable = command[0].replace("{repo}", str(repo)).replace("{python}", sys.executable)
        resolved = shutil.which(executable, path=env["PATH"])
        if resolved is None:
            raise ValueError(f"Repository check executable unavailable: {executable}")
        inputs.add(resolved)
    # These three paths are disposable per invocation, with the same semantics.
    environment = {**env, "HOME": "<fresh-home>", "TMPDIR": "<fresh-temp>",
                   "PYTHONPATH": "<submitted-checkout>/src"}
    return dict(version=VERSION, repo=str(repo), commit=job["commit"],
                checks=spec["checks"], timeout_seconds=spec.get("timeout_seconds", 1800),
                configuration=cfg, environment=environment,
                runtime=[sys.version, platform.platform(), platform.machine()],
                inputs={p: fingerprint(p) for p in sorted(inputs)})


def shared(job, env, execute, out):
    """Run common checks once; preserve their log in every task's own receipt."""
    from .beads_verify import lock, put, read, state

    details = identity(job, env)
    key = hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()
    folder = state(Path(job["workspace"])) / "repository-checks" / key
    with lock(folder):
        # A waiter must not reuse evidence if inputs changed while it waited.
        if identity(job, env) != details:
            print("Shared check inputs changed while waiting; running without reuse.", file=out)
            execute(out)
            return None
        receipt, log = folder / "result.json", folder / "checks.log"
        try:
            saved = read(receipt)
            valid = (saved["state"] == "passed" and saved["identity"] == details
                     and saved["log_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest())
        except (OSError, ValueError, KeyError, TypeError):
            valid = False
        if valid:
            print(f"Reused repository checks {key} from {log}", file=out)
            out.write(log.read_text())
            return dict(key=key, log=str(log), reused=True)
        # A failed, interrupted or corrupt attempt never supplies a passing receipt.
        receipt.unlink(missing_ok=True)
        try:
            with log.open("w") as stream:
                execute(stream)
        finally:
            if log.exists():
                out.write(log.read_text())
                out.flush()
        if identity(job, env) != details:
            print("Shared check inputs changed during execution; result was not cached.", file=out)
            return None
        put(receipt, dict(state="passed", identity=details, completed_at=time.time(),
                          log_sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
        return dict(key=key, log=str(log), reused=False)
