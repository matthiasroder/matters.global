"""Read-only, revision-bound tools for documentation reviewers and writers."""

import json
import subprocess as sp
import sys
import threading
from pathlib import Path, PurePosixPath

PROSE = {".md", ".mdx", ".rst", ".adoc", ".txt"}
SOURCE = PROSE | {
    ".py",
    ".js",
    ".cjs",
    ".mjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".css",
    ".html",
    ".go",
    ".rs",
    ".toml",
    ".java",
    ".sh",
    ".rb",
    ".sql",
    ".vue",
    ".svelte",
    ".json",
    ".yaml",
    ".yml",
    ".c",
    ".h",
    ".cpp",
    ".swift",
    ".kt",
}


def safe(name):
    if not isinstance(name, str) or not name or len(name) > 1024:
        return False
    p = PurePosixPath(name)
    return (
        bool(p.parts)
        and p.as_posix() == name
        and not p.is_absolute()
        and not any(x.startswith((".", "-")) for x in p.parts)
        and not any(ord(c) < 32 or c in "\\:*?[]" for c in name)
        and not any(s in name.lower() for s in ("secret", "credential", "token", "keychain"))
        and not ("private" in name.lower() and "key" in name.lower())
    )


def doc_path(name, scopes):
    return (
        safe(name)
        and PurePosixPath(name).suffix.lower() in PROSE
        and any(name == scope or name.startswith(scope + "/") for scope in scopes)
    )


def git(repo, *args, **kw):
    p = sp.run(
        [
            "git",
            "--no-pager",
            "--literal-pathspecs",
            "-c",
            "core.hooksPath=/dev/null",
            "-C",
            str(repo),
            *args,
        ],
        capture_output=True,
        timeout=60,
        check=False,
        **kw,
    )
    if p.returncode:
        raise ValueError(f"Git {args[0]} failed: {p.stderr.decode(errors='replace')[:500]}")
    return p.stdout


def tree(repo, rev):
    items = {}
    for entry in git(repo, "ls-tree", "-rz", rev).split(b"\0"):
        if entry:
            meta, name = entry.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            name = name.decode(errors="replace")
            if kind == "blob" and mode in ("100644", "100755") and safe(name):
                items[name] = (mode, oid)
    return items


def content(repo, oid):
    if int(git(repo, "cat-file", "-s", oid)) > 2_000_000:
        raise ValueError("File exceeds the inspection limit")
    return git(repo, "cat-file", "blob", oid).decode()


class DocsTools:
    def __init__(self, packet):
        self.p = packet
        self.trees = {k: tree(packet[k]["repo"], packet[k]["rev"]) for k in ("code", "docs")}
        self.trace = Path(packet["trace"])
        self.guard = threading.Lock()
        self.count = len(self.trace.read_text().splitlines()) if self.trace.exists() else 0

    def record(self, action, scope, path, text):
        with self.guard:
            self.count += 1
            if self.count > 160:
                raise ValueError("Documentation observation limit reached")
            obs = {
                "id": f"doc-{self.count}",
                "action": action,
                "scope": scope,
                "path": path,
                "text": text[:14000],
            }
            with self.trace.open("a") as out:
                out.write(json.dumps(obs) + "\n")
        return obs

    def files(self, scope, contains="", offset=0):
        names = [
            p
            for p in self.trees[scope]
            if self.allowed(scope, p) and contains.casefold() in p.casefold()
        ]
        if offset < 0:
            raise ValueError("Offset must be nonnegative")
        return self.record(
            "files", scope, "", f"{len(names)} matches\n" + "\n".join(names[offset : offset + 100])
        )

    def allowed(self, scope, path):
        return (
            doc_path(path, self.p["paths"])
            if scope == "docs"
            else safe(path) and PurePosixPath(path).suffix.lower() in SOURCE
        )

    def read(self, scope, path, start=1):
        if not self.allowed(scope, path) or path not in self.trees[scope] or start < 1:
            raise ValueError("Choose a listed file and positive line number")
        lines = content(self.p[scope]["repo"], self.trees[scope][path][1]).splitlines()
        return self.record(
            "read",
            scope,
            path,
            f"From line {start} of {len(lines)}\n" + "\n".join(lines[start - 1 : start + 79]),
        )

    def search(self, text, offset=0):
        if not text.strip() or offset < 0:
            raise ValueError("Provide a search term and nonnegative offset")
        paths = [p for p in self.trees["docs"] if self.allowed("docs", p)]
        hits = []
        for path in paths:
            try:
                lines = content(self.p["docs"]["repo"], self.trees["docs"][path][1]).splitlines()
            except (UnicodeError, ValueError):
                continue
            for i, line in enumerate(lines, 1):
                if text.casefold() in line.casefold():
                    hits.append(f"{path}:{i} {line[:160]}")
                    if len(hits) >= offset + 51:
                        break
            if len(hits) >= offset + 51:
                break
        return self.record(
            "search",
            "docs",
            "",
            "\n".join(hits[offset : offset + 50])
            + ("\nMore matches available." if len(hits) > offset + 50 else ""),
        )

    def change(self, path, start=1):
        if not self.allowed("code", path) or start < 1:
            raise ValueError("Choose a safe source path and positive line number")
        data = (
            git(
                self.p["code"]["repo"],
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                self.p["base"],
                self.p["code"]["rev"],
                "--",
                path,
            )
            .decode(errors="replace")
            .splitlines()
        )
        return self.record(
            "change",
            "code",
            path,
            f"From line {start} of {len(data)}\n" + "\n".join(data[start - 1 : start + 79]),
        )


def main():
    from mcp.server.fastmcp import FastMCP

    t = DocsTools(json.loads(Path(sys.argv[1]).read_text()))
    m = FastMCP("documentation")

    @m.tool()
    def list_files(scope: str, contains: str = "", offset: int = 0) -> dict:
        """List approved code or authorized docs files. Scope is code or docs."""
        return t.files(scope, contains, offset)

    @m.tool()
    def read_file(scope: str, path: str, start: int = 1) -> dict:
        """Read a range of a tracked code or docs file at the assigned revision."""
        return t.read(scope, path, start)

    @m.tool()
    def search_docs(text: str, offset: int = 0) -> dict:
        """Find text across authorized documents. Results include paths and line numbers."""
        return t.search(text, offset)

    @m.tool()
    def read_change(path: str, start: int = 1) -> dict:
        """Read the actual baseline-to-submission diff for a code or docs path in the code repository."""
        return t.change(path, start)

    m.run(transport="stdio")


if __name__ == "__main__":
    main()
