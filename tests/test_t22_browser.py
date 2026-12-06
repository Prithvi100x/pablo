"""T22: browse_web, the headless browser tool. A fake browser and httpx.MockTransport in the unit
tests; one end-to-end test uses the real Chrome/Brave/Edge on this computer when there is one."""

from __future__ import annotations

import asyncio
import http.server
import sys
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import httpx
import pytest

from pablo.harness import HarnessOptions, make_loop
from pablo.models.fake import FakeModelClient, text_response, tool_response
from pablo.platform.browsers import find_browser, headless_argv
from pablo.platform.procs import run_argv
from pablo.runtime.loop import ApprovalRequest
from pablo.safety.env import build_child_env
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext
from pablo.tools.browser import BrowseWeb, BrowseWebArgs, page_to_text
from pablo.tools.defaults import build_default_registry

PAGE = """<html><head><title>Docs [v2]</title><style>.x{color:red}</style>
<script>document.title='x'</script></head><body>
<nav><a href="/home">Home</a></nav><h1>Install</h1><p>Run <b>pip install pablo</b> first.</p>
<ul><li>one</li><li>two</li></ul><a href="https://example.org/more">More docs</a>
<a href="mailto:x@y.z">mail</a><p>key sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcd</p>
</body></html>"""

JS_PAGE = """<html><head><title>js</title></head><body><div id="out">waiting</div>
<script>document.getElementById('out').textContent = 'rendered by ' + 'javascript';</script>
</body></html>"""


def test_page_to_text_keeps_text_and_links_and_drops_scripts() -> None:
    text = page_to_text(PAGE, "https://docs.test/start")
    assert text.startswith("TITLE: Docs [v2]\nURL: https://docs.test/start")
    assert "# Install" in text and "Run pip install pablo first." in text
    assert "- one" in text and "color:red" not in text and "document.title" not in text
    assert "[1] Home -> https://docs.test/home" in text
    assert "[2] More docs -> https://example.org/more" in text and "mailto" not in text


async def test_fallback_fetch_with_mock_transport(ctx: ToolContext) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "docs.test"
        return httpx.Response(200, text=PAGE, headers={"content-type": "text/html"})

    tool = BrowseWeb(transport=httpx.MockTransport(handler))
    tool.browser = None
    import pablo.tools.browser as mod

    original = mod.find_browser
    mod.find_browser = lambda: None  # type: ignore[assignment]
    try:
        result = await tool.run(BrowseWebArgs(url="https://docs.test/start"), ctx)
    finally:
        mod.find_browser = original  # type: ignore[assignment]
    assert result.ok and "untrusted" in result.output and "plain HTTP" in result.output
    assert "scripts did not run" in result.output
    assert "pip install pablo" in result.output
    assert "sk-ant-api03" not in result.output  # keys on a page are redacted like command output


async def test_http_errors_and_bad_urls_are_tool_errors(ctx: ToolContext) -> None:
    tool = BrowseWeb(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    import pablo.tools.browser as mod

    original = mod.find_browser
    mod.find_browser = lambda: None  # type: ignore[assignment]
    try:
        missing = await tool.run(BrowseWebArgs(url="https://docs.test/nope"), ctx)
    finally:
        mod.find_browser = original  # type: ignore[assignment]
    assert not missing.ok and "404" in missing.output
    for url in ("file:///etc/passwd", "javascript:alert(1)", "docs.test", "ftp://x"):
        bad = await tool.run(BrowseWebArgs(url=url), ctx)
        assert not bad.ok and bad.error_code is not None and bad.hint


@pytest.mark.skipif(sys.platform == "win32", reason="fake browser uses a shebang")
async def test_headless_browser_is_called_with_a_fresh_profile(
    ctx: ToolContext, tmp_path: Path
) -> None:
    log = tmp_path / "argv.txt"
    fake = tmp_path / "chrome"
    fake.write_text(
        f"#!{sys.executable}\nimport sys\nopen({str(log)!r}, 'w').write('\\n'.join(sys.argv))\n"
        f"print({PAGE!r})\n"
    )
    fake.chmod(0o755)
    result = await BrowseWeb(browser=str(fake)).run(BrowseWebArgs(url="https://docs.test/a"), ctx)
    assert result.ok and "plain HTTP" not in result.output and "# Install" in result.output
    argv = log.read_text().splitlines()
    assert "--headless=new" in argv and "--dump-dom" in argv and argv[-1] == "https://docs.test/a"
    profile = next(a for a in argv if a.startswith("--user-data-dir="))
    assert "pablo-browser-" in profile and not Path(profile.split("=", 1)[1]).exists()


def test_headless_argv_shape() -> None:
    argv = headless_argv("/b", "https://x.test", Path("/tmp/p"), 1500)
    assert argv[0] == "/b" and "--virtual-time-budget=1500" in argv and argv[-1] == "https://x.test"


def test_browsing_needs_approval_per_site_and_is_refused_in_plan_mode(ctx: ToolContext) -> None:
    tool = BrowseWeb()
    perms = PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name)
    first = perms.check(tool, BrowseWebArgs(url="https://docs.test/a"))
    assert first.kind == "ask" and first.always_key == "browse_web:docs.test"
    assert "https://docs.test/a" in first.summary
    perms.always_allow("browse_web:docs.test")
    assert perms.check(tool, BrowseWebArgs(url="https://docs.test/b")).kind == "allow"
    assert perms.check(tool, BrowseWebArgs(url="https://other.test/")).kind == "ask"
    plan = PermissionEngine(Mode.PLAN, ctx.jail, ctx.shell.name)
    assert plan.check(tool, BrowseWebArgs(url="https://docs.test/a")).kind == "deny"


def test_browser_tool_is_off_by_default() -> None:
    assert "browse_web" not in build_default_registry().names()
    assert "browse_web" in build_default_registry(browser=True).names()


# ---------------------------------------------------------------- end to end, real browser
@pytest.fixture
def local_site(tmp_path: Path) -> Iterator[str]:
    root = tmp_path / "site"
    root.mkdir()
    (root / "index.html").write_text(JS_PAGE)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):  # type: ignore[no-untyped-def]
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/index.html"
    server.shutdown()


def browser_can_start() -> bool:
    """Some environments (an app sandbox around the test run) stop Chromium from starting."""
    found = find_browser()
    if found is None:
        return False
    with tempfile.TemporaryDirectory() as profile:
        argv = headless_argv(found, "data:text/html,<p>probe</p>", Path(profile), 0)
        result = run_argv(argv, cwd=Path(profile), env=build_child_env(), timeout=15)
    return "probe" in result.stdout.decode("utf-8", "replace")


async def test_agent_reads_a_javascript_page_with_the_real_browser(
    ctx: ToolContext, local_site: str
) -> None:
    """The model asks for a page; the real headless browser runs its script; the agent sees it."""
    if find_browser() is None or not await asyncio.to_thread(browser_can_start):
        pytest.skip("no Chrome/Brave/Edge/Chromium here, or it cannot start here")
    asked: list[ApprovalRequest] = []

    async def person(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req)
        return "yes"

    seen: list[str] = []

    def answer(messages: list) -> object:  # type: ignore[type-arg]
        seen.append(messages[-1].content)
        return text_response("The page says it was rendered by javascript.")

    client = FakeModelClient([tool_response("browse_web", {"url": local_site}, "b"), answer])
    loop = make_loop(
        client, ctx, options=HarnessOptions(mode=Mode.ASK, browser=True), approver=person
    )
    result = await loop.run("What does the page at the local site say?")
    assert result.status == "finished"
    assert asked and asked[0].tool_name == "browse_web" and asked[0].risk == "network"
    assert "rendered by javascript" in seen[0]  # only true if the browser ran the page's script
    assert "waiting" not in seen[0]


@pytest.mark.skipif(sys.platform == "win32", reason="fake browser uses a shebang")
async def test_a_browser_that_cannot_start_falls_back_to_http(
    ctx: ToolContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pablo.tools.browser as mod

    hang = tmp_path / "hang"
    hang.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    hang.chmod(0o755)
    monkeypatch.setattr(mod, "BROWSER_TIMEOUT", 1.0)
    monkeypatch.setattr(mod, "_BROKEN", set())
    tool = BrowseWeb(
        browser=str(hang),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=PAGE)),
    )
    first = await tool.run(BrowseWebArgs(url="https://docs.test/", wait_ms=0), ctx)
    assert first.ok and "could not start" in first.output and "# Install" in first.output
    assert str(hang) in mod._BROKEN  # the next call does not wait for it again
