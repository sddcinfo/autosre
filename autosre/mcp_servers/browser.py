"""Local Browser Run MCP server - drives the autosre-browser container.

The companion to ``autosre-fetch`` and ``autosre-search``: those are static
HTTP only, so anything JS-rendered, login-walled, or interactive is invisible
to the agent. This server exposes a tight set of Playwright-backed tools
that connect to a ``browserless/chromium`` container managed by
``autosre.services.browserless.BrowserlessService``.

Do **not** run ``playwright install`` - ``connect_over_cdp`` uses the
Chromium that browserless ships inside the container.

Recording is opt-in per ``browser_session_open(record=True)`` call. The
filename is chosen by browserless and dropped into the host-mounted
``RECORD_DIR``; on close the MCP locks, snapshots the directory, flushes
the recording (by closing the dedicated CDP connection), diffs the
directory, and renames the new ``.webm`` to ``{label}__{session_id}.webm``
with mode 0600. Recordings persist past ``autosre stop`` and are pruned
after 24h by the watchdog (or via ``browser_prune_recordings``).
"""

from __future__ import annotations

import base64
import contextlib
import os
import re
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from mcp.server.fastmcp import FastMCP

from autosre import paths
from autosre.services.browserless import BrowserlessService

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.sync_api import Browser, BrowserContext, Page, Playwright

# ---------------------------------------------------------------------------
# Module config
# ---------------------------------------------------------------------------

MAX_LENGTH = int(os.environ.get("AUTOSRE_BROWSER_MAX_LENGTH", "100000"))
SESSION_TTL_SECONDS = int(os.environ.get("AUTOSRE_BROWSER_SESSION_TTL", "600"))
WATCHDOG_INTERVAL_SECONDS = int(os.environ.get("AUTOSRE_BROWSER_WATCHDOG_INTERVAL", "60"))
RECORDING_FLUSH_TIMEOUT_SECONDS = float(
    os.environ.get("AUTOSRE_BROWSER_RECORDING_FLUSH_TIMEOUT", "10")
)
RECORDING_FLUSH_POLL_SECONDS = 0.5
SCREENSHOT_DIR_NAME = "browser-screenshots"
PDF_DIR_NAME = "browser-pdfs"

server = FastMCP("autosre-browser")
_service = BrowserlessService()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class BrowserSession:
    session_id: str
    context: BrowserContext
    page: Page
    last_used: float
    record: bool
    label: str
    record_browser: Browser | None = None
    extra_pages: list[Page] = field(default_factory=list)


_sessions: dict[str, BrowserSession] = {}
_sessions_lock = threading.Lock()
_recording_close_lock = threading.Lock()

_pw_lock = threading.Lock()
_pw: Playwright | None = None
_browser_default: Browser | None = None
_watchdog_started = False
_watchdog_lock = threading.Lock()


def _get_playwright() -> Playwright:
    """Lazy-init the Playwright handle (kept module-global for the process)."""
    global _pw
    with _pw_lock:
        if _pw is None:
            from playwright.sync_api import sync_playwright

            _pw = sync_playwright().start()
        return _pw


def _get_default_browser() -> Browser:
    """Lazy-init the long-lived non-record browser handle."""
    global _browser_default
    pw = _get_playwright()
    with _pw_lock:
        if _browser_default is None or not _browser_default.is_connected():
            _browser_default = pw.chromium.connect_over_cdp(_service.cdp_ws_url(record=False))
        return _browser_default


def _ensure_watchdog() -> None:
    """Start the session-TTL + recording-prune watchdog once per process."""
    global _watchdog_started
    with _watchdog_lock:
        if _watchdog_started:
            return
        thread = threading.Thread(
            target=_watchdog_loop, name="autosre-browser-watchdog", daemon=True
        )
        thread.start()
        _watchdog_started = True


def _watchdog_loop() -> None:
    while True:
        time.sleep(WATCHDOG_INTERVAL_SECONDS)
        with contextlib.suppress(Exception):
            _gc_idle_sessions()
        with contextlib.suppress(Exception):
            _service.prune_recordings()


def _gc_idle_sessions() -> None:
    cutoff = time.time() - SESSION_TTL_SECONDS
    stale: list[str] = []
    with _sessions_lock:
        for sid, sess in _sessions.items():
            if sess.last_used < cutoff:
                stale.append(sid)
    for sid in stale:
        with contextlib.suppress(Exception):
            _close_session_internal(sid)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sanitize_label(raw: str | None, fallback: str) -> str:
    """Strip filesystem-unsafe characters; cap length. Never empty."""
    candidate = raw or fallback
    cleaned = re.sub(r"[^\w.-]", "_", candidate)[:64]
    return cleaned or fallback[:64] or "session"


def _truncate(text: str) -> str:
    if len(text) > MAX_LENGTH:
        return text[:MAX_LENGTH] + "\n\n[Content truncated]"
    return text


def _html_to_markdown(html: str) -> str:
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()
    md = markdownify(str(soup), strip=["img"])
    while "\n\n\n" in md:
        md = md.replace("\n\n\n", "\n\n")
    return md.strip()


def _ensure_artifact_dir(name: str) -> Path:
    directory = paths.data_dir() / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _open_short_session(record: bool = False) -> tuple[Browser, BrowserContext, Page, bool]:
    """Open a non-recording short-lived session for one-shot URL tools.

    Returns ``(browser, context, page, owns_browser)``. ``owns_browser`` is
    True when the caller must close ``browser`` itself (record sessions
    have a dedicated CDP connection).
    """
    if record:
        pw = _get_playwright()
        browser = pw.chromium.connect_over_cdp(_service.cdp_ws_url(record=True))
        context = browser.contexts[0] if browser.contexts else browser.new_context()
        page = context.pages[0] if context.pages else context.new_page()
        return browser, context, page, True
    browser = _get_default_browser()
    context = browser.new_context()
    page = context.new_page()
    return browser, context, page, False


def _navigate(page: Page, url: str, *, wait_until: str, timeout_ms: int) -> None:
    page.goto(url, wait_until=cast("Any", wait_until), timeout=timeout_ms)


def _aria_snapshot(page: Page) -> str:
    """Best-effort accessibility snapshot for the active page."""
    try:
        snapshot = page.locator("body").aria_snapshot()
        if isinstance(snapshot, str) and snapshot.strip():
            return snapshot
    except Exception:
        pass
    try:
        title = page.title() or ""
    except Exception:
        title = ""
    try:
        url = page.url
    except Exception:
        url = ""
    return f"# {title}\n{url}\n(no aria snapshot available)"


def _close_session_internal(session_id: str) -> dict[str, Any]:
    """Close non-recording branch and return the disposed session.

    For recording branches, ``browser_session_close`` handles the
    snapshot+lock+rename dance - this helper is only used for
    non-record sessions and the watchdog GC.
    """
    with _sessions_lock:
        sess = _sessions.pop(session_id, None)
    if sess is None:
        return {"closed": False, "recording_path": None}
    if sess.record:
        return _close_record_session(sess)
    with contextlib.suppress(Exception):
        sess.context.close()
    return {"closed": True, "recording_path": None}


def _close_record_session(sess: BrowserSession) -> dict[str, Any]:
    """Lock-serialised snapshot → flush → diff → rename."""
    if sess.record_browser is None:
        with contextlib.suppress(Exception):
            sess.context.close()
        return {"closed": True, "recording_path": None}
    record_dir = _service.record_dir
    sanitized = _sanitize_label(sess.label, sess.session_id)
    target = record_dir / f"{sanitized}__{sess.session_id}.webm"

    with _recording_close_lock:
        record_dir.mkdir(parents=True, exist_ok=True)
        pre = set(record_dir.glob("*.webm"))
        with contextlib.suppress(Exception):
            sess.context.close()
        with contextlib.suppress(Exception):
            sess.record_browser.close()
        deadline = time.monotonic() + RECORDING_FLUSH_TIMEOUT_SECONDS
        new_files: set[Path] = set()
        while time.monotonic() < deadline:
            new_files = set(record_dir.glob("*.webm")) - pre
            if new_files:
                break
            time.sleep(RECORDING_FLUSH_POLL_SECONDS)
        if not new_files:
            return {"closed": True, "recording_path": "Error: recording flush timeout"}
        if len(new_files) > 1:
            return {"closed": True, "recording_path": "Error: ambiguous recording"}
        source = next(iter(new_files))
        try:
            source.replace(target)
            target.chmod(0o600)
        except OSError as exc:
            return {"closed": True, "recording_path": f"Error: rename failed: {exc}"}
    return {"closed": True, "recording_path": str(target)}


def _get_session(session_id: str) -> BrowserSession:
    with _sessions_lock:
        sess = _sessions.get(session_id)
    if sess is None:
        msg = f"unknown session_id: {session_id}"
        raise KeyError(msg)
    sess.last_used = time.time()
    return sess


def _track_extra_page(sess: BrowserSession, page: Page) -> None:
    if page is sess.page or page in sess.extra_pages:
        return
    sess.extra_pages.append(page)


def _all_pages(sess: BrowserSession) -> list[Page]:
    seen: list[Page] = []
    for page in [sess.page, *sess.extra_pages]:
        if page not in seen:
            seen.append(page)
    for page in sess.context.pages:
        if page not in seen:
            seen.append(page)
    return seen


# ---------------------------------------------------------------------------
# Tools - one-shot URL operations
# ---------------------------------------------------------------------------


@server.tool()
def browser_render_markdown(
    url: str,
    wait_until: str = "domcontentloaded",
    timeout_ms: int = 15000,
    wait_for_selector: str | None = None,
    wait_ms: int = 0,
) -> str:
    """Render a URL in headless Chromium and return clean markdown.

    Use when ``web_fetch`` returns near-empty / "Enable JavaScript" / SPA
    shell. Defaults to ``domcontentloaded`` because ``networkidle`` hangs
    on sites with persistent SSE/analytics. Pass ``wait_for_selector`` (a
    CSS selector) or ``wait_ms`` if a page needs extra settling.
    """
    _ensure_watchdog()
    browser, context, page, owns = _open_short_session(record=False)
    try:
        _navigate(page, url, wait_until=wait_until, timeout_ms=timeout_ms)
        if wait_for_selector:
            page.wait_for_selector(wait_for_selector, timeout=timeout_ms)
        if wait_ms > 0:
            page.wait_for_timeout(wait_ms)
        html = page.content()
        return _truncate(_html_to_markdown(html))
    except Exception as exc:
        return f"Error rendering {url}: {exc}"
    finally:
        with contextlib.suppress(Exception):
            context.close()
        if owns:
            with contextlib.suppress(Exception):
                browser.close()


@server.tool()
def browser_screenshot(
    url: str,
    full_page: bool = True,
    viewport: str = "1280x800",
    timeout_ms: int = 15000,
) -> dict[str, str]:
    """Capture a PNG of the page; return ``{path, thumbnail_b64}``."""
    _ensure_watchdog()
    try:
        width_str, _, height_str = viewport.partition("x")
        width = int(width_str)
        height = int(height_str)
    except ValueError:
        return {"error": f"invalid viewport {viewport!r}; expected WIDTHxHEIGHT"}
    browser, context, page, owns = _open_short_session(record=False)
    try:
        page.set_viewport_size({"width": width, "height": height})
        _navigate(page, url, wait_until="domcontentloaded", timeout_ms=timeout_ms)
        out_dir = _ensure_artifact_dir(SCREENSHOT_DIR_NAME)
        out_path = out_dir / f"{uuid.uuid4()}.png"
        png_bytes = page.screenshot(full_page=full_page, path=str(out_path))
        thumb_b64 = base64.b64encode(png_bytes[: min(len(png_bytes), 4096)]).decode()
        return {"path": str(out_path), "thumbnail_b64_head": thumb_b64}
    except Exception as exc:
        return {"error": f"screenshot failed for {url}: {exc}"}
    finally:
        with contextlib.suppress(Exception):
            context.close()
        if owns:
            with contextlib.suppress(Exception):
                browser.close()


@server.tool()
def browser_pdf(url: str, page_format: str = "Letter", timeout_ms: int = 30000) -> dict[str, str]:
    """Render the page to PDF; return ``{path}``.

    ``page_format`` matches Playwright's ``Page.pdf(format=...)`` (e.g.
    ``"Letter"``, ``"A4"``).
    """
    _ensure_watchdog()
    browser, context, page, owns = _open_short_session(record=False)
    try:
        _navigate(page, url, wait_until="domcontentloaded", timeout_ms=timeout_ms)
        out_dir = _ensure_artifact_dir(PDF_DIR_NAME)
        out_path = out_dir / f"{uuid.uuid4()}.pdf"
        page.pdf(path=str(out_path), format=page_format)
        return {"path": str(out_path)}
    except Exception as exc:
        return {"error": f"pdf failed for {url}: {exc}"}
    finally:
        with contextlib.suppress(Exception):
            context.close()
        if owns:
            with contextlib.suppress(Exception):
                browser.close()


@server.tool()
def browser_search(
    query: str, engine: str = "bing", max_results: int = 5
) -> list[dict[str, str]] | dict[str, str]:
    """JS-rendered SERP: complement to ``web_search`` (DDG) when DDG is
    rate-limited or returns garbage.
    """
    _ensure_watchdog()
    engine_lower = engine.lower()
    if engine_lower not in ("bing", "google"):
        return {"error": f"unsupported engine {engine!r}; choose 'bing' or 'google'"}
    qs = urllib.parse.quote_plus(query)
    url = (
        f"https://www.bing.com/search?q={qs}"
        if engine_lower == "bing"
        else f"https://www.google.com/search?q={qs}"
    )
    browser, context, page, owns = _open_short_session(record=False)
    try:
        _navigate(page, url, wait_until="domcontentloaded", timeout_ms=15000)
        if engine_lower == "bing":
            cards = page.query_selector_all("li.b_algo")
            results: list[dict[str, str]] = []
            for card in cards[:max_results]:
                link = card.query_selector("h2 a")
                snippet_el = card.query_selector(".b_caption p")
                if link is None:
                    continue
                href = link.get_attribute("href") or ""
                title = (link.text_content() or "").strip()
                snippet = (snippet_el.text_content() or "").strip() if snippet_el else ""
                if href and title:
                    results.append({"title": title, "url": href, "snippet": snippet})
            return results
        cards = page.query_selector_all(".MjjYud")
        results = []
        for card in cards[:max_results]:
            link = card.query_selector("a")
            title_el = card.query_selector(".LC20lb")
            snippet_el = card.query_selector(".VwiC3b")
            if link is None or title_el is None:
                continue
            href = link.get_attribute("href") or ""
            title = (title_el.text_content() or "").strip()
            snippet = (snippet_el.text_content() or "").strip() if snippet_el else ""
            if href and title:
                results.append({"title": title, "url": href, "snippet": snippet})
        return results
    except Exception as exc:
        return {"error": f"search failed for {query!r}: {exc}"}
    finally:
        with contextlib.suppress(Exception):
            context.close()
        if owns:
            with contextlib.suppress(Exception):
                browser.close()


# ---------------------------------------------------------------------------
# Tools - persistent sessions (multi-step interaction)
# ---------------------------------------------------------------------------


@server.tool()
def browser_session_open(
    start_url: str, record: bool = False, label: str | None = None
) -> dict[str, Any]:
    """Open a persistent browser session.

    ``record`` is opt-in. When True, opens a dedicated CDP connection with
    ``&record=true`` and reuses ``browser.contexts[0]`` (browserless's
    pre-created context, required for its recording flow). When False,
    uses the long-lived browser handle and ``new_context()`` for cookie
    isolation. ``label`` is sanitized and embedded in the recorded
    filename on close - it does not affect what browserless writes.
    """
    _ensure_watchdog()
    session_id = uuid.uuid4().hex
    sanitized_label = _sanitize_label(label, session_id)
    try:
        if record:
            pw = _get_playwright()
            record_browser = pw.chromium.connect_over_cdp(_service.cdp_ws_url(record=True))
            context = (
                record_browser.contexts[0]
                if record_browser.contexts
                else record_browser.new_context()
            )
            page = context.pages[0] if context.pages else context.new_page()
        else:
            record_browser = None
            browser = _get_default_browser()
            context = browser.new_context()
            page = context.new_page()
        context.on("page", lambda new_page: _attach_popup(session_id, new_page))
        _navigate(page, start_url, wait_until="domcontentloaded", timeout_ms=15000)
        sess = BrowserSession(
            session_id=session_id,
            context=context,
            page=page,
            last_used=time.time(),
            record=record,
            label=sanitized_label,
            record_browser=record_browser,
        )
        with _sessions_lock:
            _sessions[session_id] = sess
        snapshot = _aria_snapshot(page)
        return {"session_id": session_id, "snapshot": snapshot, "recording": record}
    except Exception as exc:
        return {"session_id": "", "snapshot": f"Error: {exc}", "recording": False}


def _attach_popup(session_id: str, new_page: Page) -> None:
    with _sessions_lock:
        sess = _sessions.get(session_id)
    if sess is not None:
        _track_extra_page(sess, new_page)


@server.tool()
def browser_snapshot(session_id: str) -> str:
    """Return the active page's accessibility snapshot."""
    try:
        sess = _get_session(session_id)
        return _aria_snapshot(sess.page)
    except KeyError as exc:
        return f"Error: {exc}"
    except Exception as exc:
        return f"Error: snapshot failed: {exc}"


@server.tool()
def browser_act(session_id: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Run a list of steps against the session's active page.

    Each step: ``{"action": "click"|"fill"|"goto"|"press"|"wait_for_selector"
    |"wait_ms"|"switch_tab", selector?, value?, url?, index?, ms?}``.
    ``switch_tab`` reassigns the active page to ``context.pages[index]``.
    """
    try:
        sess = _get_session(session_id)
    except KeyError as exc:
        return {"error": str(exc)}
    console_messages: list[str] = []
    sess.page.on("console", lambda msg: console_messages.append(f"[{msg.type}] {msg.text}"))
    screenshots: list[str] = []
    out_dir = _ensure_artifact_dir(SCREENSHOT_DIR_NAME)
    try:
        for step in steps:
            action = step.get("action")
            if action == "click":
                selector = step["selector"]
                sess.page.click(selector, timeout=step.get("timeout_ms", 10000))
            elif action == "fill":
                sess.page.fill(
                    step["selector"], step["value"], timeout=step.get("timeout_ms", 10000)
                )
            elif action == "goto":
                _navigate(
                    sess.page,
                    step["url"],
                    wait_until=step.get("wait_until", "domcontentloaded"),
                    timeout_ms=step.get("timeout_ms", 15000),
                )
            elif action == "press":
                sess.page.press(
                    step["selector"], step["value"], timeout=step.get("timeout_ms", 10000)
                )
            elif action == "wait_for_selector":
                sess.page.wait_for_selector(step["selector"], timeout=step.get("timeout_ms", 10000))
            elif action == "wait_ms":
                sess.page.wait_for_timeout(int(step.get("ms", 0)))
            elif action == "switch_tab":
                pages = _all_pages(sess)
                index = int(step.get("index", 0))
                if 0 <= index < len(pages):
                    sess.page = pages[index]
                else:
                    return {"error": f"switch_tab index {index} out of range (have {len(pages)})"}
            elif action == "screenshot":
                shot_path = out_dir / f"{uuid.uuid4()}.png"
                sess.page.screenshot(path=str(shot_path))
                screenshots.append(str(shot_path))
            else:
                return {"error": f"unknown action: {action!r}"}
        sess.last_used = time.time()
        snapshot = _aria_snapshot(sess.page)
        active_index = _all_pages(sess).index(sess.page) if sess.page in _all_pages(sess) else 0
        return {
            "snapshot": snapshot,
            "console": console_messages[-50:],
            "screenshots": screenshots,
            "active_tab": active_index,
        }
    except Exception as exc:
        return {"error": f"act failed: {exc}"}


@server.tool()
def browser_session_list_tabs(session_id: str) -> list[dict[str, Any]] | dict[str, str]:
    """List all pages in the session, including popups."""
    try:
        sess = _get_session(session_id)
    except KeyError as exc:
        return {"error": str(exc)}
    out: list[dict[str, Any]] = []
    pages = _all_pages(sess)
    for index, page in enumerate(pages):
        try:
            url = page.url
        except Exception:
            url = ""
        try:
            title = page.title()
        except Exception:
            title = ""
        out.append({"index": index, "url": url, "title": title, "is_active": page is sess.page})
    return out


@server.tool()
def browser_session_close(session_id: str) -> dict[str, Any]:
    """Close a session. For recording sessions, flush + claim + rename
    the ``.webm`` under ``_recording_close_lock``.
    """
    with _sessions_lock:
        sess = _sessions.pop(session_id, None)
    if sess is None:
        return {"closed": False, "recording_path": None}
    if sess.record:
        return _close_record_session(sess)
    with contextlib.suppress(Exception):
        sess.context.close()
    return {"closed": True, "recording_path": None}


@server.tool()
def browser_prune_recordings(max_age_seconds: int = 86400) -> dict[str, int]:
    """Delete ``.webm`` files older than ``max_age_seconds``."""
    deleted = _service.prune_recordings(max_age_seconds=max_age_seconds)
    return {"deleted": deleted}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point for ``autosre-mcp-browser``."""
    server.run()


if __name__ == "__main__":
    main()
