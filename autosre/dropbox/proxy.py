"""Dropbox stealth TLS / HTTP-redirect proxy.

Listens on a single port (default ``8443``). Peeks the first byte of every
accepted TCP connection:

- TLS (``0x16``): terminates TLS and reverse-proxies authenticated HTTP to
  the upstream filebrowser. Unauthenticated requests get a bare-bones
  ``<input type=password>`` login page; a successful POST to ``/__auth``
  sets an HMAC-signed cookie and redirects to ``/``.
- Plain HTTP (any other byte): responds with ``301 Moved Permanently`` to
  ``https://<host>:<listen_port>/<path>`` so users hitting the wrong
  scheme on the right port get redirected instead of a TLS handshake error.

Stealth choices: no ``Server`` header, no body on errors, login page is a
single password input with no labels / CSS / title.

Configuration is loaded via :class:`autosre.dropbox.config.DropboxConfig`;
no module-level constants other than the wire-protocol literals.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import secrets
import socket
import ssl
import time
import urllib.parse

from autosre.dropbox.config import DropboxConfig

# Wire-protocol literals (intentionally not configurable)
COOKIE_NAME = "dbx"
LOGIN_PATH = "/__auth"
HEALTH_PATH = "/_health"
HEALTH_PROBE_TIMEOUT = 1.0
LOGIN_HTML: bytes = (
    b"<!doctype html><title></title>"
    b"<form method=POST action=" + LOGIN_PATH.encode() + b">"
    b"<input type=password name=p autofocus autocomplete=off>"
    b"</form>"
)
# Transfer-Encoding is deliberately NOT in this list: it is message
# framing, not a droppable hop-by-hop header in this design. The proxy
# streams request bodies verbatim, so a chunked body must keep its
# Transfer-Encoding header end to end for the upstream (filebrowser's Go
# net/http server, which de-chunks natively) to parse the frames.
HOP_BY_HOP_HEADERS: tuple[bytes, ...] = (
    b"connection:",
    b"keep-alive:",
    b"proxy-connection:",
    b"te:",
    b"trailer:",
    b"upgrade:",
)
MAX_REQUEST_BYTES = 131072


# ---------------------------------------------------------------------------
# Credential + secret helpers
# ---------------------------------------------------------------------------


def _load_password(config: DropboxConfig) -> str:
    """Read the admin password file. Returns empty string if missing."""
    try:
        text = config.password_file.read_text()
    except FileNotFoundError:
        return ""
    for line in text.splitlines():
        if line.startswith("ADMIN_PW="):
            return line.split("=", 1)[1].strip()
        # Allow a bare-password file (one line, no key=value) for convenience.
        stripped = line.strip()
        if stripped and not line.startswith("#"):
            return stripped
    return ""


def _load_secret(config: DropboxConfig) -> bytes:
    """Read or initialize the HMAC signing secret (mode 0600).

    Creation goes through :func:`write_secret_bytes` so the mode is set
    at ``os.open`` time - never write-then-chmod, which leaves a window
    where any local user can read the secret and mint cookies.
    """
    from autosre.dropbox.state_init import write_secret_bytes

    secret_path = config.secret_file
    if not secret_path.exists():
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        write_secret_bytes(secret_path, secrets.token_bytes(32))
    return secret_path.read_bytes()


def _sign(secret: bytes, exp: int) -> str:
    sig = hmac.new(secret, str(exp).encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def _verify(secret: bytes, token: str) -> bool:
    try:
        exp_s, sig = token.split(".", 1)
        exp = int(exp_s)
    except ValueError, AttributeError:
        return False
    if exp < int(time.time()):
        return False
    want = hmac.new(secret, exp_s.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(want, sig)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _build_response(
    status: str,
    body: bytes = b"",
    extra_headers: list[tuple[str, str]] | None = None,
    content_type: str = "text/html; charset=utf-8",
) -> bytes:
    headers = [
        f"HTTP/1.1 {status}",
        f"Content-Length: {len(body)}",
        f"Content-Type: {content_type}",
        "Connection: close",
        "Cache-Control: no-store",
        "X-Content-Type-Options: nosniff",
    ]
    for key, value in extra_headers or []:
        headers.append(f"{key}: {value}")
    return ("\r\n".join(headers) + "\r\n\r\n").encode() + body


async def _read_http_head(reader: asyncio.StreamReader) -> tuple[bytes, bytes] | None:
    """Read the request head only; return ``(head, surplus)``.

    ``surplus`` is whatever body bytes arrived in the same reads as the
    head. The body itself is never buffered here: uploads are the whole
    point of the dropbox and can be multi-GB, so the proxy path streams
    them to the upstream instead (:func:`_proxy_to_upstream`).
    """
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = await reader.read(4096)
        if not chunk:
            return None
        buf.extend(chunk)
        if len(buf) > MAX_REQUEST_BYTES:
            return None
    head, _, rest = buf.partition(b"\r\n\r\n")
    return bytes(head), bytes(rest)


def _content_length(head: bytes) -> int:
    for line in head.split(b"\r\n")[1:]:
        if line.lower().startswith(b"content-length:"):
            try:
                return int(line.split(b":", 1)[1].strip())
            except ValueError:
                return 0
    return 0


async def _read_bounded_body(
    reader: asyncio.StreamReader,
    surplus: bytes,
    content_length: int,
) -> bytes | None:
    """Fully read a small request body (the login form).

    Returns ``None`` when the declared length exceeds
    :data:`MAX_REQUEST_BYTES` - only the authenticated streaming proxy
    path may carry large bodies, so an oversized pre-auth body can't be
    used to balloon proxy memory.
    """
    if content_length > MAX_REQUEST_BYTES:
        return None
    body = bytearray(surplus)
    while len(body) < content_length:
        chunk = await reader.read(content_length - len(body))
        if not chunk:
            break
        body.extend(chunk)
    return bytes(body[:content_length] if content_length else body)


def _parse_cookies(head: bytes) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for line in head.split(b"\r\n")[1:]:
        if line.lower().startswith(b"cookie:"):
            decoded = line.split(b":", 1)[1].decode("latin-1", "replace")
            for part in decoded.split(";"):
                if "=" in part:
                    key, value = part.strip().split("=", 1)
                    cookies[key] = value
    return cookies


# ---------------------------------------------------------------------------
# Connection plumbing
# ---------------------------------------------------------------------------


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except ConnectionError, asyncio.CancelledError, OSError:
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


async def _handle_tls_http(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    config: DropboxConfig,
    secret: bytes,
) -> None:
    request = await _read_http_head(reader)
    if request is None:
        writer.close()
        return
    head, surplus = request
    try:
        first_line = head.split(b"\r\n", 1)[0].decode("latin-1", "replace")
        method, path, _ = first_line.split(" ", 2)
    except UnicodeDecodeError, ValueError:
        writer.close()
        return

    if method == "POST" and path == LOGIN_PATH:
        body = await _read_bounded_body(reader, surplus, _content_length(head))
        if body is None:
            writer.write(_build_response("413 Payload Too Large"))
            await writer.drain()
            writer.close()
            return
        await _handle_login(writer, body, config, secret)
        return

    if method in ("GET", "HEAD") and path == HEALTH_PATH:
        await _handle_health(writer, config)
        return

    cookies = _parse_cookies(head)
    if _verify(secret, cookies.get(COOKIE_NAME, "")):
        await _proxy_to_upstream(reader, writer, head, surplus, config)
        return

    writer.write(_build_response("200 OK", LOGIN_HTML))
    await writer.drain()
    writer.close()


async def _handle_login(
    writer: asyncio.StreamWriter,
    body: bytes,
    config: DropboxConfig,
    secret: bytes,
) -> None:
    submitted = ""
    for pair in body.decode("latin-1", "replace").split("&"):
        if pair.startswith("p="):
            submitted = urllib.parse.unquote_plus(pair[2:])
            break
    password = _load_password(config)
    if password and hmac.compare_digest(submitted, password):
        token = _sign(secret, int(time.time()) + config.cookie_ttl_seconds)
        cookie_value = (
            f"{COOKIE_NAME}={token}; Path=/; HttpOnly; Secure; SameSite=Lax; "
            f"Max-Age={config.cookie_ttl_seconds}"
        )
        writer.write(
            _build_response(
                "303 See Other",
                b"",
                [("Location", "/"), ("Set-Cookie", cookie_value)],
            )
        )
    else:
        writer.write(_build_response("401 Unauthorized", LOGIN_HTML))
    await writer.drain()
    writer.close()


async def _handle_health(writer: asyncio.StreamWriter, config: DropboxConfig) -> None:
    """Unauthenticated end-to-end health probe.

    Issues a HEAD request to the upstream filebrowser. Returns 204 when the
    upstream answers, 503 otherwise. Kubelet exec probes drive readiness +
    liveness off this endpoint via ``https://127.0.0.1:8443/_health`` so a
    broken proxy listener, missing TLS material, or wedged upstream all
    surface as probe failures.
    """
    healthy = False
    try:
        upstream_reader, upstream_writer = await asyncio.wait_for(
            asyncio.open_connection(*config.upstream),
            timeout=HEALTH_PROBE_TIMEOUT,
        )
        try:
            upstream_writer.write(
                b"HEAD / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            await asyncio.wait_for(upstream_writer.drain(), timeout=HEALTH_PROBE_TIMEOUT)
            first_line = await asyncio.wait_for(
                upstream_reader.readline(), timeout=HEALTH_PROBE_TIMEOUT
            )
            healthy = first_line.startswith(b"HTTP/")
        finally:
            with contextlib.suppress(Exception):
                upstream_writer.close()
    except OSError, TimeoutError:
        healthy = False

    status = "204 No Content" if healthy else "503 Service Unavailable"
    writer.write(_build_response(status))
    with contextlib.suppress(Exception):
        await writer.drain()
    writer.close()


async def _proxy_to_upstream(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    head: bytes,
    initial_body: bytes,
    config: DropboxConfig,
) -> None:
    """Forward an authenticated request to the upstream filebrowser.

    ``initial_body`` is only the surplus that arrived alongside the head;
    the rest of the body is streamed client→upstream in 64 KiB chunks by
    :func:`_pipe`, so a multi-GB upload never sits in proxy memory.
    Transfer-Encoding (when present) is preserved end to end and the
    chunk frames pass through verbatim.
    """
    try:
        upstream_reader, upstream_writer = await asyncio.open_connection(*config.upstream)
    except OSError:
        writer.write(_build_response("502 Bad Gateway"))
        await writer.drain()
        writer.close()
        return

    lines = head.split(b"\r\n")
    kept = [lines[0]]
    for line in lines[1:]:
        if line.lower().startswith(HOP_BY_HOP_HEADERS):
            continue
        kept.append(line)
    kept.append(b"Connection: close")
    new_head = b"\r\n".join(kept)
    upstream_writer.write(new_head + b"\r\n\r\n" + initial_body)
    await upstream_writer.drain()
    await asyncio.gather(_pipe(reader, upstream_writer), _pipe(upstream_reader, writer))


async def _handle_plain_redirect(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    first_byte: bytes,
    config: DropboxConfig,
) -> None:
    buf = bytearray(first_byte)
    while b"\r\n\r\n" not in buf and len(buf) < 8192:
        chunk = await reader.read(1024)
        if not chunk:
            break
        buf.extend(chunk)
    header = buf.decode("latin-1", "replace")
    lines = header.split("\r\n")
    request_path = "/"
    host = "localhost"
    if lines:
        parts = lines[0].split(" ")
        if len(parts) >= 2:
            request_path = parts[1]
    for line in lines[1:]:
        if line.lower().startswith("host:"):
            host = line.split(":", 1)[1].strip().split(":")[0]
            break
    response = (
        f"HTTP/1.1 301 Moved Permanently\r\n"
        f"Location: https://{host}:{config.listen_port}{request_path}\r\n"
        f"Content-Length: 0\r\nConnection: close\r\n\r\n"
    ).encode()
    writer.write(response)
    await writer.drain()
    writer.close()


# ---------------------------------------------------------------------------
# Peek + dispatch
# ---------------------------------------------------------------------------


async def _peek_first_byte(sock: socket.socket) -> bytes:
    loop = asyncio.get_running_loop()
    sock.setblocking(False)  # noqa: FBT003 - socket API takes a positional bool
    fut: asyncio.Future[bytes] = loop.create_future()

    def _on_readable() -> None:
        try:
            data = sock.recv(1, socket.MSG_PEEK)
        except BlockingIOError, InterruptedError:
            return
        except OSError as exc:
            loop.remove_reader(sock.fileno())
            if not fut.done():
                fut.set_exception(exc)
            return
        loop.remove_reader(sock.fileno())
        if not fut.done():
            fut.set_result(data)

    loop.add_reader(sock.fileno(), _on_readable)
    try:
        return await asyncio.wait_for(fut, timeout=15)
    except TimeoutError, OSError:
        with contextlib.suppress(KeyError, OSError):
            loop.remove_reader(sock.fileno())
        raise


async def _accept_and_dispatch(
    ssl_ctx: ssl.SSLContext,
    client_sock: socket.socket,
    config: DropboxConfig,
    secret: bytes,
) -> None:
    loop = asyncio.get_running_loop()
    try:
        peek = await _peek_first_byte(client_sock)
        if not peek:
            client_sock.close()
            return
        if peek[0] == 0x16:
            try:
                reader = asyncio.StreamReader()
                protocol = asyncio.StreamReaderProtocol(reader)
                transport, _ = await loop.connect_accepted_socket(
                    lambda: protocol,
                    client_sock,
                    ssl=ssl_ctx,
                    ssl_handshake_timeout=10,
                )
                writer = asyncio.StreamWriter(transport, protocol, reader, loop)
                await _handle_tls_http(reader, writer, config, secret)
            except ssl.SSLError, OSError:
                with contextlib.suppress(OSError):
                    client_sock.close()
        else:
            try:
                reader = asyncio.StreamReader()
                protocol = asyncio.StreamReaderProtocol(reader)
                transport, _ = await loop.connect_accepted_socket(lambda: protocol, client_sock)
                writer = asyncio.StreamWriter(transport, protocol, reader, loop)
                first = await reader.read(1)
                await _handle_plain_redirect(reader, writer, first, config)
            except OSError:
                with contextlib.suppress(OSError):
                    client_sock.close()
    except TimeoutError, OSError:
        with contextlib.suppress(OSError):
            client_sock.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def main(config: DropboxConfig) -> None:
    """Run the dropbox proxy until cancelled."""
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(str(config.cert_file), str(config.key_file))

    secret = _load_secret(config)

    loop = asyncio.get_running_loop()
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((config.bind_addr, config.listen_port))
    server_sock.listen(256)
    server_sock.setblocking(False)  # noqa: FBT003 - socket API takes a positional bool

    # Each accept spawns a detached connection task. We deliberately don't
    # await or gc-track them - they self-terminate when the client closes,
    # and holding references would leak memory over the lifetime of the
    # server. The strong-ref guard that RUF006 asks for is unnecessary in
    # a forever-loop accept pattern.
    _pending: set[asyncio.Task[None]] = set()
    while True:
        client_sock, _addr = await loop.sock_accept(server_sock)
        task = loop.create_task(_accept_and_dispatch(ssl_ctx, client_sock, config, secret))
        _pending.add(task)
        task.add_done_callback(_pending.discard)


if __name__ == "__main__":
    asyncio.run(main(DropboxConfig.load()))
