"""Tests for autosre.mcp_servers.browser - the Browser Run MCP server.

All tests use mocked Playwright + mocked BrowserlessService so they run
without docker. The matrix mirrors the test cases enumerated in the
approved plan.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest

from autosre.mcp_servers import browser as mod

if TYPE_CHECKING:
    from collections.abc import Iterator

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakePage:
    def __init__(self, url: str = "about:blank") -> None:
        self.url = url
        self.goto_calls: list[dict[str, Any]] = []
        self.click_calls: list[str] = []
        self.fill_calls: list[tuple[str, str]] = []
        self._console_handler = None
        self._title = "fake page"
        self._content = "<html><body><h1>fake</h1></body></html>"

    def goto(self, url: str, **kwargs: Any) -> None:
        self.url = url
        self.goto_calls.append({"url": url, **kwargs})

    def click(self, selector: str, **_kwargs: Any) -> None:
        self.click_calls.append(selector)

    def fill(self, selector: str, value: str, **_kwargs: Any) -> None:
        self.fill_calls.append((selector, value))

    def press(self, _selector: str, _value: str, **_kwargs: Any) -> None:
        pass

    def wait_for_selector(self, _selector: str, **_kwargs: Any) -> None:
        pass

    def wait_for_timeout(self, _ms: int) -> None:
        pass

    def title(self) -> str:
        return self._title

    def content(self) -> str:
        return self._content

    def screenshot(self, path: str | None = None, **_kwargs: Any) -> bytes:
        if path:
            Path(path).write_bytes(b"fakepng")
        return b"fakepng"

    def pdf(self, path: str | None = None, **_kwargs: Any) -> bytes:
        if path:
            Path(path).write_bytes(b"fakepdf")
        return b"fakepdf"

    def set_viewport_size(self, _size: dict[str, int]) -> None:
        pass

    def query_selector_all(self, _selector: str) -> list[Any]:
        return []

    def locator(self, _selector: str) -> FakeLocator:
        return FakeLocator()

    def on(self, event: str, handler: Any) -> None:
        if event == "console":
            self._console_handler = handler


class FakeLocator:
    def aria_snapshot(self) -> str:
        return "- heading: fake page"


class FakeContext:
    def __init__(self, pages: list[FakePage] | None = None) -> None:
        self.pages: list[FakePage] = pages or [FakePage()]
        self.closed = False
        self._page_handler = None

    def new_page(self) -> FakePage:
        page = FakePage()
        self.pages.append(page)
        return page

    def close(self) -> None:
        self.closed = True

    def on(self, event: str, handler: Any) -> None:
        if event == "page":
            self._page_handler = handler


class FakeBrowser:
    def __init__(self, contexts: list[FakeContext] | None = None) -> None:
        self.contexts: list[FakeContext] = contexts or []
        self._connected = True
        self.new_context_calls = 0
        self.closed = False

    def new_context(self) -> FakeContext:
        self.new_context_calls += 1
        ctx = FakeContext()
        self.contexts.append(ctx)
        return ctx

    def is_connected(self) -> bool:
        return self._connected

    def close(self) -> None:
        self.closed = True
        self._connected = False


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_module_state() -> Iterator[None]:
    """Clear module-level browser/session state between tests."""
    mod._sessions.clear()
    mod._pw = None
    mod._browser_default = None
    mod._watchdog_started = False
    yield
    mod._sessions.clear()
    mod._pw = None
    mod._browser_default = None


@pytest.fixture
def xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    # Speed up the recording flush poll loop in tests.
    monkeypatch.setattr(mod, "RECORDING_FLUSH_POLL_SECONDS", 0.01)
    monkeypatch.setattr(mod, "RECORDING_FLUSH_TIMEOUT_SECONDS", 1.0)
    return tmp_path


@pytest.fixture
def fake_service(xdg: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the module-level BrowserlessService with a controllable mock."""
    record_dir = xdg / "data" / "autosre" / "browser-recordings"
    record_dir.mkdir(parents=True, exist_ok=True)
    fake = MagicMock()
    fake.record_dir = record_dir
    fake.cdp_ws_url = MagicMock(
        side_effect=lambda *, record=False: f"ws://fake?record={'true' if record else 'false'}"
    )
    fake.prune_recordings = MagicMock(return_value=0)
    monkeypatch.setattr(mod, "_service", fake)
    return fake


@pytest.fixture
def patch_default_browser(monkeypatch: pytest.MonkeyPatch) -> FakeBrowser:
    """Have _get_default_browser return a single FakeBrowser shared across calls."""
    browser = FakeBrowser()
    monkeypatch.setattr(mod, "_get_default_browser", lambda: browser)
    return browser


@pytest.fixture
def patch_playwright_for_record(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MagicMock, FakeBrowser, FakeContext]:
    """Make _get_playwright().chromium.connect_over_cdp(...) yield a record browser."""
    record_ctx = FakeContext()
    record_browser = FakeBrowser(contexts=[record_ctx])
    pw = MagicMock()
    pw.chromium = MagicMock()
    pw.chromium.connect_over_cdp = MagicMock(return_value=record_browser)
    monkeypatch.setattr(mod, "_get_playwright", lambda: pw)
    return pw, record_browser, record_ctx


# ---------------------------------------------------------------------------
# Session model - codex P1 (require session_id, switch_tab, etc.)
# ---------------------------------------------------------------------------


class TestSessionModel:
    def test_snapshot_requires_session_id(
        self, fake_service: MagicMock, patch_default_browser: FakeBrowser
    ) -> None:
        # Calling with an unknown session_id returns "Error:" not raises
        result = mod.browser_snapshot(session_id="does-not-exist")
        assert result.startswith("Error:")

    def test_act_switch_tab_reassigns_active_page(
        self,
        fake_service: MagicMock,
        patch_default_browser: FakeBrowser,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        page1 = FakePage("about:blank")
        page2 = FakePage("https://second.example")
        ctx = FakeContext(pages=[page1, page2])
        sid = "sess-1"
        mod._sessions[sid] = mod.BrowserSession(
            session_id=sid,
            context=ctx,  # type: ignore[arg-type]
            page=page1,  # type: ignore[arg-type]
            last_used=time.time(),
            record=False,
            label="x",
        )
        result = mod.browser_act(session_id=sid, steps=[{"action": "switch_tab", "index": 1}])
        assert "error" not in result
        assert mod._sessions[sid].page is page2  # type: ignore[comparison-overlap]


# ---------------------------------------------------------------------------
# Render / wait defaults - codex P2
# ---------------------------------------------------------------------------


class TestRenderMarkdownDefault:
    def test_render_markdown_default_wait_until_is_domcontentloaded(
        self, fake_service: MagicMock, patch_default_browser: FakeBrowser
    ) -> None:
        result = mod.browser_render_markdown(url="https://example.com/")
        # Inspect the page's recorded goto call
        ctx = patch_default_browser.contexts[-1]
        page = ctx.pages[-1]
        assert page.goto_calls
        assert page.goto_calls[0]["wait_until"] == "domcontentloaded"
        # And the result is the markdown derived from FakePage._content
        assert "fake" in result.lower()


# ---------------------------------------------------------------------------
# Recording flow - codex P0/P1 iter-2 + iter-3
# ---------------------------------------------------------------------------


class TestRecordingOpenClose:
    def _open_record_session(
        self,
        fake_service: MagicMock,
        record_browser: FakeBrowser,
        record_ctx: FakeContext,
        label: str = "hn-test",
    ) -> tuple[str, mod.BrowserSession]:
        result = mod.browser_session_open(
            start_url="https://example.com/", record=True, label=label
        )
        sid = result["session_id"]
        sess = mod._sessions[sid]
        return sid, sess

    def test_session_open_record_false_uses_new_context(
        self,
        fake_service: MagicMock,
        patch_default_browser: FakeBrowser,
    ) -> None:
        result = mod.browser_session_open(start_url="https://example.com/", record=False)
        sid = result["session_id"]
        assert sid
        assert patch_default_browser.new_context_calls == 1
        assert mod._sessions[sid].record is False
        assert mod._sessions[sid].record_browser is None

    def test_session_open_record_true_uses_pre_created_context(
        self,
        fake_service: MagicMock,
        patch_playwright_for_record: tuple[MagicMock, FakeBrowser, FakeContext],
    ) -> None:
        pw, record_browser, record_ctx = patch_playwright_for_record
        result = mod.browser_session_open(start_url="https://example.com/", record=True, label="t")
        sid = result["session_id"]
        # Reused contexts[0]; new_context() was not called
        assert record_browser.new_context_calls == 0
        sess = mod._sessions[sid]
        assert sess.context is record_ctx  # type: ignore[comparison-overlap]
        assert any(
            "record=true" in str(call.args) for call in pw.chromium.connect_over_cdp.call_args_list
        )

    def test_session_close_record_true_renames_new_webm(
        self,
        fake_service: MagicMock,
        patch_playwright_for_record: tuple[MagicMock, FakeBrowser, FakeContext],
    ) -> None:
        _, record_browser, _ = patch_playwright_for_record
        sid, _sess = self._open_record_session(fake_service, record_browser, _)

        # Make record_browser.close() write a .webm to fake_service.record_dir
        webm = fake_service.record_dir / "auto-generated.webm"

        original_close = record_browser.close

        def write_then_close() -> None:
            webm.write_bytes(b"fakewebm")
            original_close()

        record_browser.close = write_then_close  # type: ignore[method-assign]
        result = mod.browser_session_close(session_id=sid)

        assert result["closed"] is True
        path = Path(result["recording_path"])
        assert path.exists()
        assert path.parent == fake_service.record_dir
        assert path.name.startswith("hn-test__")
        assert path.name.endswith(f"__{sid}.webm")
        # Mode 0600
        import stat as _stat

        assert _stat.S_IMODE(path.stat().st_mode) == 0o600
        # And the source file is gone
        assert not webm.exists()

    def test_session_close_record_true_label_sanitized(
        self,
        fake_service: MagicMock,
        patch_playwright_for_record: tuple[MagicMock, FakeBrowser, FakeContext],
    ) -> None:
        _, record_browser, _ = patch_playwright_for_record
        sid, _sess = self._open_record_session(
            fake_service, record_browser, _, label="../../etc/passwd"
        )
        webm = fake_service.record_dir / "x.webm"
        original_close = record_browser.close

        def write_then_close() -> None:
            webm.write_bytes(b"x")
            original_close()

        record_browser.close = write_then_close  # type: ignore[method-assign]
        result = mod.browser_session_close(session_id=sid)
        path = Path(result["recording_path"])
        # Must stay inside record_dir; no path traversal
        assert path.parent == fake_service.record_dir
        # The slashes/dots got replaced with underscores
        assert "/" not in path.name
        assert path.name.startswith(".._.._etc_passwd__")

    def test_session_close_record_true_flush_timeout_returns_error_string(
        self,
        fake_service: MagicMock,
        patch_playwright_for_record: tuple[MagicMock, FakeBrowser, FakeContext],
    ) -> None:
        _, record_browser, _ = patch_playwright_for_record
        sid, _sess = self._open_record_session(fake_service, record_browser, _)
        # record_browser.close() does NOT produce any new .webm
        result = mod.browser_session_close(session_id=sid)
        assert result["closed"] is True
        assert result["recording_path"].startswith("Error: recording flush timeout")
        # Session must be removed from _sessions
        assert sid not in mod._sessions
        # Lock must have been released
        assert mod._recording_close_lock.acquire(blocking=False)
        mod._recording_close_lock.release()

    def test_session_close_record_false_no_recording_path(
        self,
        fake_service: MagicMock,
        patch_default_browser: FakeBrowser,
    ) -> None:
        result_open = mod.browser_session_open(start_url="https://example.com/", record=False)
        sid = result_open["session_id"]
        # Snapshot record_dir contents before close to confirm nothing changes
        before = set(fake_service.record_dir.glob("*"))
        result = mod.browser_session_close(session_id=sid)
        assert result["closed"] is True
        assert result["recording_path"] is None
        after = set(fake_service.record_dir.glob("*"))
        assert before == after

    def test_session_close_record_true_filename_uniqueness_under_label_collision(
        self,
        fake_service: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Two record sessions sharing label="hn" must not collide.
        record_browsers: list[FakeBrowser] = []
        record_ctxs: list[FakeContext] = []

        def make_browser(*_args: Any, **_kwargs: Any) -> FakeBrowser:
            ctx = FakeContext()
            br = FakeBrowser(contexts=[ctx])
            record_ctxs.append(ctx)
            record_browsers.append(br)
            return br

        pw = MagicMock()
        pw.chromium = MagicMock()
        pw.chromium.connect_over_cdp = MagicMock(side_effect=make_browser)
        monkeypatch.setattr(mod, "_get_playwright", lambda: pw)

        sid_a = mod.browser_session_open(start_url="https://a/", record=True, label="hn")[
            "session_id"
        ]
        sid_b = mod.browser_session_open(start_url="https://b/", record=True, label="hn")[
            "session_id"
        ]
        assert sid_a != sid_b

        # Close A first: writes a.webm, gets renamed
        a_webm = fake_service.record_dir / "raw-a.webm"
        original_close_a = record_browsers[0].close

        def close_a() -> None:
            a_webm.write_bytes(b"a")
            original_close_a()

        record_browsers[0].close = close_a  # type: ignore[method-assign]
        result_a = mod.browser_session_close(session_id=sid_a)
        assert "Error" not in str(result_a["recording_path"])

        # Close B: writes b.webm, gets renamed; must NOT pick up A's renamed file
        b_webm = fake_service.record_dir / "raw-b.webm"
        original_close_b = record_browsers[1].close

        def close_b() -> None:
            b_webm.write_bytes(b"b")
            original_close_b()

        record_browsers[1].close = close_b  # type: ignore[method-assign]
        result_b = mod.browser_session_close(session_id=sid_b)
        assert "Error" not in str(result_b["recording_path"])

        path_a = Path(result_a["recording_path"])
        path_b = Path(result_b["recording_path"])
        assert path_a != path_b
        assert path_a.name.endswith(f"__{sid_a}.webm")
        assert path_b.name.endswith(f"__{sid_b}.webm")

    def test_session_close_record_true_lock_serializes_overlapping_closes(
        self,
        fake_service: MagicMock,
        patch_playwright_for_record: tuple[MagicMock, FakeBrowser, FakeContext],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Two record sessions; A's close blocks until we release a barrier,
        # while B.close() is invoked in another thread and must wait on the lock.
        # We assert B cannot acquire the lock during A's hold.
        _, record_browser_a, _ = patch_playwright_for_record
        sid_a = mod.browser_session_open(start_url="https://a/", record=True, label="a")[
            "session_id"
        ]

        record_ctx_b = FakeContext()
        record_browser_b = FakeBrowser(contexts=[record_ctx_b])
        pw = MagicMock()
        pw.chromium = MagicMock()
        pw.chromium.connect_over_cdp = MagicMock(return_value=record_browser_b)
        monkeypatch.setattr(mod, "_get_playwright", lambda: pw)
        sid_b = mod.browser_session_open(start_url="https://b/", record=True, label="b")[
            "session_id"
        ]

        barrier = threading.Event()
        b_could_acquire_during_a = threading.Event()

        def slow_close_a() -> None:
            # While A holds the lock, verify B cannot get it
            got = mod._recording_close_lock.acquire(blocking=False)
            if got:
                # Should never happen - we're already inside the locked branch
                mod._recording_close_lock.release()
                b_could_acquire_during_a.set()
            barrier.wait(timeout=2.0)
            # Write A's webm so its diff finds something
            (fake_service.record_dir / "a-raw.webm").write_bytes(b"a")

        record_browser_a.close = slow_close_a  # type: ignore[method-assign]

        def close_b_in_thread() -> dict[str, Any]:
            (fake_service.record_dir / "b-raw.webm").write_bytes(b"b")
            result: dict[str, Any] = mod.browser_session_close(session_id=sid_b)
            return result

        result_b_holder: dict[str, Any] = {}

        def runner_b() -> None:
            result_b_holder["v"] = close_b_in_thread()

        thread_a = threading.Thread(target=lambda: mod.browser_session_close(session_id=sid_a))
        thread_b = threading.Thread(target=runner_b)
        thread_a.start()
        # Give A a moment to enter the lock
        time.sleep(0.05)
        thread_b.start()
        time.sleep(0.05)
        # B should be blocked on the lock, having NOT yet completed
        assert "v" not in result_b_holder
        # Release A
        barrier.set()
        thread_a.join(timeout=3.0)
        thread_b.join(timeout=3.0)
        assert thread_a.is_alive() is False
        assert thread_b.is_alive() is False
        assert b_could_acquire_during_a.is_set() is False
        assert "v" in result_b_holder

    def test_session_close_ambiguous_recording_returns_error(
        self,
        fake_service: MagicMock,
        patch_playwright_for_record: tuple[MagicMock, FakeBrowser, FakeContext],
    ) -> None:
        _, record_browser, _ = patch_playwright_for_record
        sid, _sess = self._open_record_session(fake_service, record_browser, _)
        original_close = record_browser.close

        def write_two_then_close() -> None:
            (fake_service.record_dir / "rogue1.webm").write_bytes(b"1")
            (fake_service.record_dir / "rogue2.webm").write_bytes(b"2")
            original_close()

        record_browser.close = write_two_then_close  # type: ignore[method-assign]
        result = mod.browser_session_close(session_id=sid)
        assert result["closed"] is True
        assert result["recording_path"].startswith("Error: ambiguous recording")
        # Files left in place for triage
        assert (fake_service.record_dir / "rogue1.webm").exists()
        assert (fake_service.record_dir / "rogue2.webm").exists()
        # Lock released
        assert mod._recording_close_lock.acquire(blocking=False)
        mod._recording_close_lock.release()


# ---------------------------------------------------------------------------
# Label sanitization helper
# ---------------------------------------------------------------------------


class TestSanitizeLabel:
    def test_sanitizes_path_traversal(self) -> None:
        assert mod._sanitize_label("../../etc/passwd", fallback="fb") == ".._.._etc_passwd"

    def test_falls_back_when_empty(self) -> None:
        assert mod._sanitize_label(None, fallback="fallback") == "fallback"

    def test_caps_length(self) -> None:
        assert len(mod._sanitize_label("a" * 300, fallback="fb")) <= 64

    def test_only_unsafe_chars_falls_back(self) -> None:
        assert mod._sanitize_label("///", fallback="fb") == "___"
