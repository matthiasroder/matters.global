"""Small stdio MCP service for a single disposable reviewer session."""
import asyncio
import fnmatch
import json
from pathlib import Path
import subprocess as sp
import sys
import uuid


def public_file(name):
    parts = Path(name).parts
    return (bool(parts) and not Path(name).is_absolute()
            and all(not p.startswith(".") and not fnmatch.fnmatchcase(p.lower(), "*private*key*") for p in parts)
            and not any(s in name.lower() for s in ("secret", "private_key", "private-key", "credential",
                                                     "token", "keychain", "privatekey", "private key"))
            and Path(name).suffix.lower() in {".py", ".js", ".cjs", ".mjs", ".ts", ".tsx", ".jsx", ".css",
                    ".html", ".go", ".rs", ".toml", ".md", ".java", ".sh", ".rb", ".sql", ".vue", ".svelte"})


class ReviewTools:
    def __init__(self, packet):
        self.p = packet
        self.checkout = Path(packet["checkout"])
        self.trace = Path(packet["trace"])
        self.names = [n for n in sp.check_output(["git","-C", str(self.checkout),"ls-files","-z"],
                      text=True).split("\0") if public_file(n)]
        self.count = 0

    def record(self, kind, action, text):
        self.count += 1
        if self.count > 80:
            raise ValueError("Review observation limit reached")
        data = {"id":"obs-" + uuid.uuid4().hex[:12], "kind":kind,
                "action":action[:10000], "observation":text[:10000]}
        with self.trace.open("a") as f:
            f.write(json.dumps(data) + "\n")
        return data

    def files(self, contains=""):
        return self.record("listing", "find files", "\n".join(n for n in self.names if contains.lower() in n.lower()))

    def source(self, path, start=1):
        f = self.checkout / path
        if path not in self.names or f.is_symlink() or not f.resolve().is_relative_to(self.checkout):
            raise ValueError("Choose a listed source file")
        if f.stat().st_size > 2_000_000 or start < 1:
            raise ValueError("File or range exceeds limit")
        lines = f.read_text().splitlines()[start-1:start+79]
        if not lines:
            raise ValueError("No lines in range")
        return self.record("source", f"{path}:{start}", "\n".join(lines))

    def experiment(self, name):
        if name not in self.p["commands"]:
            raise ValueError("Choose an enrolled experiment")
        proc = sp.run(self.p["commands"][name], cwd=self.checkout, env=self.p["environment"],
                      stdin=sp.DEVNULL, capture_output=True, text=True, timeout=90)
        return self.record("experiment", name, f"Exit {proc.returncode}\n" + (proc.stdout + proc.stderr)[-8000:])


def main():
    from mcp.server.fastmcp import FastMCP
    t = ReviewTools(json.loads(Path(sys.argv[1]).read_text()))

    m = FastMCP("review")

    @m.tool()
    def find_files(contains: str = "") -> dict:
        """List source filenames in the submitted revision. Narrow with a substring."""
        return t.files(contains)

    @m.tool()
    def inspect_source(path: str, start: int = 1) -> dict:
        """Read up to 80 lines of a tracked source file in the submitted revision."""
        return t.source(path,start)

    @m.tool()
    async def experiment(name: str) -> dict:
        """Execute a named, repository-enrolled experiment in the disposable checkout."""
        return await asyncio.to_thread(t.experiment, name)

    m.run(transport="stdio")


if __name__ == "__main__":
    main()
