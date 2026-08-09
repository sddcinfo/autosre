"""Tests for autosre.dropbox.proxy - HMAC sign/verify + helper parsing."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest

from autosre.dropbox import proxy
from autosre.dropbox.config import DropboxConfig

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def config_with_tmp_password(tmp_path: Path) -> DropboxConfig:
    """A DropboxConfig whose config_dir is a tmp path with a password file."""
    from autosre.dropbox.credentials import write_password_file

    cfg = DropboxConfig(
        data_dir=tmp_path,
        files_dir=tmp_path / "files",
        config_dir=tmp_path / "config",
        tls_dir=tmp_path / "tls",
        state_dir=tmp_path / "state",
    )
    (tmp_path / "config").mkdir(parents=True)
    write_password_file(cfg.password_file, "DropboxTest1234")
    return cfg


class TestHmacSignVerify:
    def test_round_trip(self) -> None:
        secret = b"a" * 32
        exp = int(time.time()) + 3600
        token = proxy._sign(secret, exp)
        assert proxy._verify(secret, token)

    def test_verify_rejects_wrong_secret(self) -> None:
        good = b"a" * 32
        bad = b"b" * 32
        exp = int(time.time()) + 3600
        token = proxy._sign(good, exp)
        assert not proxy._verify(bad, token)

    def test_verify_rejects_expired(self) -> None:
        secret = b"a" * 32
        token = proxy._sign(secret, int(time.time()) - 10)
        assert not proxy._verify(secret, token)

    def test_verify_rejects_tampered(self) -> None:
        secret = b"a" * 32
        exp = int(time.time()) + 3600
        token = proxy._sign(secret, exp)
        tampered = token[:-1] + ("0" if token[-1] != "0" else "1")
        assert not proxy._verify(secret, tampered)

    def test_verify_rejects_garbage(self) -> None:
        secret = b"a" * 32
        assert not proxy._verify(secret, "not-a-token")
        assert not proxy._verify(secret, "")
        assert not proxy._verify(secret, "12345")
        assert not proxy._verify(secret, ".")


class TestLoadPassword:
    def test_reads_admin_pw_line(self, config_with_tmp_password: DropboxConfig) -> None:
        assert proxy._load_password(config_with_tmp_password) == "DropboxTest1234"

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        cfg = DropboxConfig(
            data_dir=tmp_path,
            config_dir=tmp_path / "missing",
            files_dir=tmp_path / "files",
            tls_dir=tmp_path / "tls",
            state_dir=tmp_path / "state",
        )
        assert proxy._load_password(cfg) == ""


class TestLoadSecret:
    def test_seeds_on_first_call(self, tmp_path: Path) -> None:
        (tmp_path / "config").mkdir(parents=True)
        cfg = DropboxConfig(
            data_dir=tmp_path,
            config_dir=tmp_path / "config",
            files_dir=tmp_path / "files",
            tls_dir=tmp_path / "tls",
            state_dir=tmp_path / "state",
        )
        secret = proxy._load_secret(cfg)
        assert len(secret) == 32
        assert cfg.secret_file.exists()
        import stat as _stat

        assert _stat.S_IMODE(cfg.secret_file.stat().st_mode) == 0o600

    def test_reuses_on_subsequent_calls(self, tmp_path: Path) -> None:
        (tmp_path / "config").mkdir(parents=True)
        cfg = DropboxConfig(
            data_dir=tmp_path,
            config_dir=tmp_path / "config",
            files_dir=tmp_path / "files",
            tls_dir=tmp_path / "tls",
            state_dir=tmp_path / "state",
        )
        first = proxy._load_secret(cfg)
        second = proxy._load_secret(cfg)
        assert first == second

    def test_mode_is_0600_at_creation_not_via_chmod(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No write-then-chmod window: with umask 0 and chmod disabled the
        secret must still come out 0600, proving the mode is set at
        ``os.open`` time."""
        import os
        import stat as _stat
        from pathlib import Path as _Path

        (tmp_path / "config").mkdir(parents=True)
        cfg = DropboxConfig(
            data_dir=tmp_path,
            config_dir=tmp_path / "config",
            files_dir=tmp_path / "files",
            tls_dir=tmp_path / "tls",
            state_dir=tmp_path / "state",
        )
        monkeypatch.setattr(_Path, "chmod", lambda _self, _mode: None)
        monkeypatch.setattr(
            _Path,
            "write_bytes",
            lambda _self, _data: pytest.fail("secret written via umask-default write_bytes"),
        )
        old_umask = os.umask(0)
        try:
            secret = proxy._load_secret(cfg)
        finally:
            os.umask(old_umask)
        assert len(secret) == 32
        assert _stat.S_IMODE(cfg.secret_file.stat().st_mode) == 0o600


class TestBuildResponse:
    def test_includes_content_length(self) -> None:
        response = proxy._build_response("200 OK", b"hello")
        assert b"Content-Length: 5\r\n" in response

    def test_no_server_header(self) -> None:
        """Stealth: no Server: header, ever."""
        response = proxy._build_response("200 OK", b"hello")
        assert b"Server:" not in response

    def test_cache_control_no_store(self) -> None:
        response = proxy._build_response("200 OK", b"hello")
        assert b"Cache-Control: no-store\r\n" in response

    def test_extra_headers_appended(self) -> None:
        response = proxy._build_response(
            "303 See Other",
            b"",
            [("Location", "/"), ("Set-Cookie", "x=y")],
        )
        assert b"Location: /\r\n" in response
        assert b"Set-Cookie: x=y\r\n" in response


class TestParseCookies:
    def test_single_cookie(self) -> None:
        head = b"GET / HTTP/1.1\r\nHost: example\r\nCookie: dbx=token123\r\n"
        assert proxy._parse_cookies(head) == {"dbx": "token123"}

    def test_multiple_cookies_same_header(self) -> None:
        head = b"GET / HTTP/1.1\r\nCookie: a=1; b=2; c=3\r\n"
        cookies = proxy._parse_cookies(head)
        assert cookies == {"a": "1", "b": "2", "c": "3"}

    def test_no_cookies(self) -> None:
        head = b"GET / HTTP/1.1\r\nHost: example\r\n"
        assert proxy._parse_cookies(head) == {}


class TestLoginHtmlIsBare:
    def test_no_title(self) -> None:
        assert b"<title></title>" in proxy.LOGIN_HTML

    def test_no_css(self) -> None:
        assert b"<style" not in proxy.LOGIN_HTML
        assert b"class=" not in proxy.LOGIN_HTML

    def test_no_labels(self) -> None:
        assert b"<label" not in proxy.LOGIN_HTML

    def test_only_password_input(self) -> None:
        assert b"type=password" in proxy.LOGIN_HTML
        assert b"type=text" not in proxy.LOGIN_HTML
        assert b"type=email" not in proxy.LOGIN_HTML

    def test_has_autofocus_no_autocomplete(self) -> None:
        assert b"autofocus" in proxy.LOGIN_HTML
        assert b"autocomplete=off" in proxy.LOGIN_HTML

    def test_posts_to_auth_path(self) -> None:
        assert proxy.LOGIN_PATH.encode() in proxy.LOGIN_HTML


class _UpstreamServer:
    """Tiny one-shot asyncio TCP server used by the health-probe tests."""

    def __init__(self, *, respond: bool) -> None:
        self.respond = respond
        self.server: asyncio.base_events.Server | None = None
        self.port = 0

    async def start(self) -> None:
        async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            import contextlib

            with contextlib.suppress(asyncio.IncompleteReadError, OSError):
                await reader.readuntil(b"\r\n\r\n")
            if self.respond:
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                with contextlib.suppress(Exception):
                    await writer.drain()
            with contextlib.suppress(Exception):
                writer.close()

        self.server = await asyncio.start_server(handler, "127.0.0.1", 0)
        sockets = self.server.sockets or []
        assert sockets, "upstream server bound no sockets"
        self.port = sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()


class _CapturingWriter:
    """A drop-in replacement for asyncio.StreamWriter that captures bytes."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.buf.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _make_cfg(port: int) -> DropboxConfig:
    return DropboxConfig(upstream_port=port)


class TestHealthEndpoint:
    def test_returns_204_when_upstream_responds(self) -> None:
        async def run() -> bytes:
            upstream = _UpstreamServer(respond=True)
            await upstream.start()
            try:
                writer = _CapturingWriter()
                await proxy._handle_health(writer, _make_cfg(upstream.port))  # type: ignore[arg-type]
            finally:
                await upstream.stop()
            assert writer.closed
            return bytes(writer.buf)

        response = asyncio.run(run())
        assert response.startswith(b"HTTP/1.1 204 No Content\r\n")
        assert b"Content-Length: 0\r\n" in response

    def test_returns_503_when_upstream_silent(self) -> None:
        async def run() -> bytes:
            upstream = _UpstreamServer(respond=False)
            await upstream.start()
            try:
                writer = _CapturingWriter()
                await proxy._handle_health(writer, _make_cfg(upstream.port))  # type: ignore[arg-type]
            finally:
                await upstream.stop()
            return bytes(writer.buf)

        response = asyncio.run(run())
        assert response.startswith(b"HTTP/1.1 503 Service Unavailable\r\n")

    def test_returns_503_when_upstream_refuses(self) -> None:
        async def run() -> bytes:
            writer = _CapturingWriter()
            # No upstream server bound - connect must fail fast.
            await proxy._handle_health(writer, _make_cfg(1))  # type: ignore[arg-type]
            return bytes(writer.buf)

        response = asyncio.run(run())
        assert response.startswith(b"HTTP/1.1 503 Service Unavailable\r\n")


class TestReadHttpHead:
    def test_returns_before_body_arrives(self) -> None:
        """Regression: the old reader buffered the whole Content-Length
        body in RAM. The head reader must return as soon as the head is
        complete - here the declared 1 MiB body is never fed, so a
        full-body buffer would hang and trip the timeout."""

        async def run() -> None:
            reader = asyncio.StreamReader()
            head = b"PUT /up HTTP/1.1\r\nHost: x\r\nContent-Length: 1048576\r\n\r\n"
            reader.feed_data(head + b"first-bytes")
            result = await asyncio.wait_for(proxy._read_http_head(reader), timeout=1)
            assert result is not None
            got_head, surplus = result
            assert got_head.startswith(b"PUT /up HTTP/1.1")
            assert surplus == b"first-bytes"

        asyncio.run(run())

    def test_oversized_head_rejected(self) -> None:
        async def run() -> None:
            reader = asyncio.StreamReader()
            reader.feed_data(b"GET / HTTP/1.1\r\nX-Junk: " + b"a" * (proxy.MAX_REQUEST_BYTES + 10))
            assert await proxy._read_http_head(reader) is None

        asyncio.run(run())


class TestReadBoundedBody:
    def test_reads_surplus_plus_rest(self) -> None:
        async def run() -> None:
            reader = asyncio.StreamReader()
            reader.feed_data(b"def")
            reader.feed_eof()
            body = await proxy._read_bounded_body(reader, b"abc", 6)
            assert body == b"abcdef"

        asyncio.run(run())

    def test_oversized_body_returns_none(self) -> None:
        async def run() -> None:
            reader = asyncio.StreamReader()
            body = await proxy._read_bounded_body(reader, b"", proxy.MAX_REQUEST_BYTES + 1)
            assert body is None

        asyncio.run(run())


class _RecordingUpstream:
    """Asyncio TCP server that records the raw request bytes it receives.

    Reads the head, then the body per Content-Length (or to EOF when the
    request is chunked / has no Content-Length), answers with a minimal
    response, and closes.
    """

    def __init__(self) -> None:
        self.received = bytearray()
        self.server: asyncio.base_events.Server | None = None
        self.port = 0
        self.done = asyncio.Event()

    async def start(self) -> None:
        async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            import contextlib

            with contextlib.suppress(asyncio.IncompleteReadError, OSError):
                head = await reader.readuntil(b"\r\n\r\n")
                self.received.extend(head)
                content_length = proxy._content_length(head.rstrip(b"\r\n"))
                if content_length:
                    body = await reader.readexactly(content_length)
                else:
                    body = await reader.read(-1)
                self.received.extend(body)
                writer.write(
                    b"HTTP/1.1 201 Created\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                with contextlib.suppress(Exception):
                    await writer.drain()
            with contextlib.suppress(Exception):
                writer.close()
            self.done.set()

        self.server = await asyncio.start_server(handler, "127.0.0.1", 0)
        sockets = self.server.sockets or []
        assert sockets, "upstream bound no sockets"
        self.port = sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()


class TestProxyToUpstreamStreaming:
    """The proxy must stream request bodies to the upstream instead of
    buffering them: a large upload (the dropbox's whole purpose) must not
    sit in proxy memory, and chunked framing must survive the trip."""

    def test_large_body_streams_through(self) -> None:
        body = bytes(range(256)) * 4096  # 1 MiB
        head = (
            b"PUT /upload HTTP/1.1\r\nHost: x\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n"
            b"Cookie: dbx=t"
        )

        async def run() -> tuple[bytes, bytes]:
            upstream = _RecordingUpstream()
            await upstream.start()
            try:
                reader = asyncio.StreamReader()
                writer = _CapturingWriter()
                surplus = body[:1024]
                reader.feed_data(b"")
                task = asyncio.ensure_future(
                    proxy._proxy_to_upstream(
                        reader,
                        writer,  # type: ignore[arg-type]
                        head,
                        surplus,
                        _make_cfg(upstream.port),
                    )
                )
                # Feed the rest of the body in chunks while the proxy runs.
                for offset in range(1024, len(body), 65536):
                    reader.feed_data(body[offset : offset + 65536])
                    await asyncio.sleep(0)
                # Let the upstream finish + respond before the client side
                # signals EOF (a real client keeps its connection open
                # until the response arrives).
                await asyncio.wait_for(upstream.done.wait(), timeout=10)
                deadline = asyncio.get_running_loop().time() + 10
                while not writer.buf and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)
                reader.feed_eof()
                await asyncio.wait_for(task, timeout=10)
            finally:
                await upstream.stop()
            return bytes(upstream.received), bytes(writer.buf)

        received, response = asyncio.run(run())
        recv_head, _, recv_body = received.partition(b"\r\n\r\n")
        assert recv_body == body
        assert b"Connection: close" in recv_head
        # And the upstream's response made it back to the client.
        assert response.startswith(b"HTTP/1.1 201 Created")

    def test_chunked_body_keeps_te_header_and_frames(self) -> None:
        head = (
            b"POST /upload HTTP/1.1\r\nHost: x\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Proxy-Connection: keep-alive"
        )
        chunked = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"

        async def run() -> bytes:
            upstream = _RecordingUpstream()
            await upstream.start()
            try:
                reader = asyncio.StreamReader()
                writer = _CapturingWriter()
                reader.feed_data(chunked)
                reader.feed_eof()
                await asyncio.wait_for(
                    proxy._proxy_to_upstream(
                        reader,
                        writer,  # type: ignore[arg-type]
                        head,
                        b"",
                        _make_cfg(upstream.port),
                    ),
                    timeout=10,
                )
                await asyncio.wait_for(upstream.done.wait(), timeout=10)
            finally:
                await upstream.stop()
            return bytes(upstream.received)

        received = asyncio.run(run())
        recv_head, _, recv_body = received.partition(b"\r\n\r\n")
        # Transfer-Encoding is framing, not hop-by-hop: preserved end to end
        # so the upstream can de-chunk the verbatim frames.
        assert b"Transfer-Encoding: chunked" in recv_head
        assert recv_body == chunked
        # Genuine hop-by-hop headers are still stripped.
        assert b"Proxy-Connection" not in recv_head
