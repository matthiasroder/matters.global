"""Small stdio MCP service for a single disposable reviewer session."""
import asyncio
import fnmatch
import json
from pathlib import Path
import subprocess as sp
import sys
import uuid
from urllib.parse import urlsplit, urljoin, unquote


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
        self.player = self.browser = self.context = self.page = None
        self.names = [n for n in sp.check_output(["git","-C", str(self.checkout),"ls-files","-z"],
                      text=True).split("\0") if public_file(n)]
        self.count = 0

    def clean(self, text):
        for value in self.p["inputs"].values():
            if value:
                text = text.replace(value, "[fixture]")
        return text[:10000]

    def record(self, kind, action, text):
        self.count += 1
        if self.count > 80:
            raise ValueError("Review observation limit reached")
        data = {"id":"obs-" + uuid.uuid4().hex[:12], "kind":kind,
                "action":self.clean(action), "observation":self.clean(text)}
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

    async def open(self, fresh=False):
        if not self.p["preview"]:
            raise ValueError("No browser preview enrolled")
        if self.browser is None:
            from playwright.async_api import async_playwright
            self.player = await async_playwright().start()
            self.browser = await self.player.chromium.launch()
        if fresh and self.context:
            await self.context.close()
            self.context = self.page = None
        if self.context is None:
            self.context = await self.browser.new_context(service_workers="block", accept_downloads=False)
            origin = urlsplit(self.p["preview"])
            def local(url):
                u = urlsplit(url)
                return ((u.scheme, u.netloc) == (origin.scheme, origin.netloc)
                        and not unquote(u.path).startswith(("/api/terminal", "/api/command")))
            async def allowed(route):
                if not local(route.request.url):
                    return await route.abort()
                response = await route.fetch(max_redirects=0, timeout=10000)
                try:
                    location = response.headers.get("location")
                    if location and not local(urljoin(route.request.url, location)):
                        return await route.abort()
                    await route.fulfill(response=response)
                finally:
                    await response.dispose()
            await self.context.route("**/*", allowed)
            await self.context.route_web_socket("**/*", lambda ws: ws.close())
            self.page = await self.context.new_page()
            self.page.set_default_timeout(4000)
            await self.page.goto(self.p["preview"], wait_until="domcontentloaded")

    async def browse(self, action, role="", name="", fixture=""):
        await self.open(fresh=action == "fresh_session")
        if action in ("click", "fill"):
            target = self.page.get_by_role(role, name=name, exact=True) if role else self.page.get_by_label(name, exact=True)
            if action == "click":
                await target.click()
            else:
                if fixture not in self.p["inputs"]:
                    raise ValueError("Choose a named disposable fixture value")
                await target.fill(self.p["inputs"][fixture])
        elif action not in ("observe", "fresh_session"):
            raise ValueError("Use observe, fresh_session, click, or fill")
        u = urlsplit(self.page.url)
        origin = urlsplit(self.p["preview"])
        if (u.scheme, u.netloc) != (origin.scheme,origin.netloc):
            raise ValueError("Left the disposable preview")
        snapshot = await self.page.locator("body").aria_snapshot(timeout=4000)
        return self.record("browser", " ".join((action,role,name)).strip(), f"Page {u.path}\n{snapshot}")

    async def stop(self):
        if self.browser:
            await self.browser.close()
        if self.player:
            await self.player.stop()


def main():
    from contextlib import asynccontextmanager
    from mcp.server.fastmcp import FastMCP
    t = ReviewTools(json.loads(Path(sys.argv[1]).read_text()))

    @asynccontextmanager
    async def lifespan(_server):
        try:
            yield {}
        finally:
            await t.stop()

    m = FastMCP("review", lifespan=lifespan)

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

    @m.tool()
    async def browser(action: str, role: str = "", name: str = "", fixture: str = "") -> dict:
        """Inspect the rendered preview (observe), click a named role, fill a labeled field
        using a named fixture, or open a fresh_session. Every result includes the visible page."""
        try:
            return await t.browse(action, role, name, fixture)
        except Exception as exc:
            # Browser diagnostics can echo a value being typed. Redact even on failure.
            return {"error": t.clean(str(exc))}

    m.run(transport="stdio")


if __name__ == "__main__":
    main()
