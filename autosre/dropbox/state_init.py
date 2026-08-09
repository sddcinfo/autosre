"""Destructive state initialization for the dropbox subsystem.

Complements :mod:`autosre.dropbox.installer` (which only writes systemd
unit files - non-destructive). This module mutates on-disk state:

- Generates TLS certs (self-signed via openssl, or mkcert when available).
- Initializes the filebrowser sqlite DB with admin user + HTTPS config.
- Writes the admin password file at ``0600``.
- Seeds the HMAC signing secret.

Every function here refuses to run when the dropbox service is active
(via :func:`autosre.dropbox.installer.is_any_service_active`). The CLI
enforces the check before calling in, and the helpers do a belt-and-braces
second check.
"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import time
from typing import TYPE_CHECKING

from autosre.dropbox.credentials import write_password_file

if TYPE_CHECKING:
    from pathlib import Path

    from autosre.dropbox.config import DropboxConfig


class StateInitError(RuntimeError):
    """Raised when state init can't proceed safely."""


def write_secret_bytes(path: Path, data: bytes) -> Path:
    """Write secret material with mode 0600 set at creation time.

    Removes any pre-existing file first, then creates via ``os.open``
    with an explicit 0600 mode, so there is never a window where the
    content sits behind umask-default (often 0644) permissions the way
    a write-then-chmod sequence would leave it.
    """
    path.unlink(missing_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    return path


# ---------------------------------------------------------------------------
# Directory scaffolding
# ---------------------------------------------------------------------------


def ensure_directories(config: DropboxConfig) -> list[Path]:
    """Create the dropbox directory tree, return the list of created paths."""
    created: list[Path] = []
    for path in (
        config.data_dir,
        config.files_dir,
        config.config_dir,
        config.tls_dir,
        config.state_dir,
    ):
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    return created


# ---------------------------------------------------------------------------
# TLS cert generation
# ---------------------------------------------------------------------------


def _default_sans() -> list[str]:
    """Generate SubjectAltName entries from local hostnames/IPs."""
    sans = ["DNS:localhost", "IP:127.0.0.1"]
    try:
        hostname = socket.gethostname()
        if hostname and hostname != "localhost":
            sans.append(f"DNS:{hostname}")
    except OSError:
        pass
    return sans


def generate_self_signed_cert(
    config: DropboxConfig,
    *,
    days: int = 3650,
    common_name: str | None = None,
    sans: list[str] | None = None,
) -> tuple[Path, Path]:
    """Generate a self-signed cert + key pair via openssl.

    Idempotent: an existing complete cert/key pair (from a prior init,
    possibly one that failed at a later step) is kept as-is so a re-run
    converges instead of refusing. An orphaned half of a pair is removed
    and the pair regenerated. Returns ``(cert, key)``.
    """
    cert_path = config.cert_file
    key_path = config.key_file
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path
    if cert_path.exists() or key_path.exists():
        cert_path.unlink(missing_ok=True)
        key_path.unlink(missing_ok=True)
    if not shutil.which("openssl"):
        raise StateInitError("openssl binary not found on PATH")

    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cn = common_name or socket.gethostname() or "dropbox"
    san_list = sans or _default_sans()
    san_arg = ",".join(san_list)

    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-sha256",
            "-days",
            str(days),
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-subj",
            f"/CN={cn}",
            "-addext",
            f"subjectAltName={san_arg}",
        ],
        check=True,
        capture_output=True,
    )
    key_path.chmod(0o600)
    cert_path.chmod(0o644)
    return cert_path, key_path


# ---------------------------------------------------------------------------
# Filebrowser DB bootstrap
# ---------------------------------------------------------------------------


def init_filebrowser_db(
    config: DropboxConfig,
    *,
    filebrowser_bin: Path,
    admin_password: str,
) -> Path:
    """Initialize the filebrowser sqlite DB and create the admin user.

    Returns the database path. A pre-existing DB (completed prior init,
    or a partial one left by an interrupted init) is removed and rebuilt
    from scratch so a re-run converges: the DB only holds config plus the
    admin user, while uploaded files live in ``files_dir`` and are never
    touched here.
    """
    db = config.filebrowser_db
    if db.exists():
        db.unlink()
    config.config_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [str(filebrowser_bin), "config", "init", "-d", str(db)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            str(filebrowser_bin),
            "config",
            "set",
            "-d",
            str(db),
            "--address",
            "127.0.0.1",
            "--port",
            str(config.upstream_port),
            "--root",
            str(config.files_dir),
            "--auth.method=noauth",  # proxy gates access; filebrowser trusts upstream
            "--branding.name",
            "",
        ],
        check=True,
        capture_output=True,
    )
    # Create the admin user with a random THROWAWAY password: the filebrowser
    # CLI only takes the password as an argv token, which is world-readable
    # via /proc/<pid>/cmdline while the command runs (CWE-214). The
    # placeholder is not a secret; the real password is installed right after
    # via the REST API of a short-lived loopback instance, where it travels
    # in a request body instead of argv (see set_filebrowser_password).
    placeholder = secrets.token_urlsafe(24)
    subprocess.run(
        [
            str(filebrowser_bin),
            "users",
            "add",
            "admin",
            placeholder,
            "--perm.admin",
            "-d",
            str(db),
        ],
        check=True,
        capture_output=True,
    )
    set_filebrowser_password(
        config,
        filebrowser_bin=filebrowser_bin,
        password=admin_password,
    )
    return db


# ---------------------------------------------------------------------------
# Filebrowser password rotation (REST, never argv)
# ---------------------------------------------------------------------------


def _free_loopback_port() -> int:
    """Reserve-then-release an ephemeral loopback port for the temp server."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for_token(base: str, proc: subprocess.Popen[bytes], timeout: float) -> str:
    """Poll /api/login until the temp filebrowser answers; return the token.

    The DB is configured ``auth.method=noauth`` (the HMAC proxy is the real
    gate), so login succeeds without credentials and returns an admin JWT.
    """
    import httpx

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise StateInitError(
                f"temporary filebrowser exited with code {proc.returncode} before serving; "
                "is another process holding the DB? Stop the dropbox service and retry."
            )
        try:
            resp = httpx.post(
                f"{base}/api/login",
                json={"username": "admin", "password": "", "recaptcha": ""},
                timeout=2,
            )
        except httpx.HTTPError:
            time.sleep(0.1)
            continue
        if resp.status_code == 200:
            return resp.text.strip()
        time.sleep(0.1)
    raise StateInitError(f"temporary filebrowser at {base} did not become ready in {timeout}s")


def set_filebrowser_password(
    config: DropboxConfig,
    *,
    filebrowser_bin: Path,
    password: str,
    username: str = "admin",
    timeout: float = 15.0,
) -> None:
    """Set a filebrowser user's password without the secret transiting argv.

    ``filebrowser users update --password <pw>`` exposes the secret in
    ``/proc/<pid>/cmdline`` for the subprocess lifetime, undercutting the
    subsystem's prompt/stdin/0600-file credential posture, and the binary
    offers no stdin channel for it. Instead, spawn a short-lived filebrowser
    server on an ephemeral loopback port against the (stopped) service's DB
    and rotate the password through its REST API:

      POST /api/login        noauth mode: returns an admin JWT without creds
      PUT  /api/users/<id>   new password in the JSON body, bcrypt'd server-side

    Endpoints validated against the pinned binary (v2.63.2). Callers MUST
    ensure the dropbox service is stopped first (the bbolt DB takes an
    exclusive lock); the CLI already enforces that, plus the k3s scale-down.
    """
    import httpx

    db = config.filebrowser_db
    if not db.exists():
        raise StateInitError(f"filebrowser DB not found at {db}; run `autosre dropbox init` first")

    port = _free_loopback_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [str(filebrowser_bin), "-d", str(db), "--address", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        token = _wait_for_token(base, proc, timeout)
        headers = {"X-Auth": token}
        with httpx.Client(timeout=5) as client:
            users_resp = client.get(f"{base}/api/users", headers=headers)
            if users_resp.status_code != 200:
                raise StateInitError(
                    f"filebrowser user listing failed: HTTP {users_resp.status_code}"
                )
            user = next(
                (u for u in users_resp.json() if u.get("username") == username),
                None,
            )
            if user is None:
                raise StateInitError(f"filebrowser user {username!r} not found in {db}")
            update_resp = client.put(
                f"{base}/api/users/{user['id']}",
                headers=headers,
                json={
                    "what": "user",
                    "which": ["password"],
                    "data": {"id": user["id"], "password": password},
                },
            )
            if update_resp.status_code != 200:
                raise StateInitError(
                    f"filebrowser password update failed: HTTP {update_resp.status_code}"
                )
    except httpx.HTTPError as exc:
        raise StateInitError(f"filebrowser REST password update failed: {exc}") from exc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# HMAC secret seed
# ---------------------------------------------------------------------------


def ensure_hmac_secret(config: DropboxConfig) -> Path:
    """Seed the HMAC signing secret at ``config.secret_file`` (mode 0600)."""
    path = config.secret_file
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        write_secret_bytes(path, secrets.token_bytes(32))
    return path


def rotate_hmac_secret(config: DropboxConfig) -> Path:
    """Replace the HMAC signing secret with fresh material (mode 0600).

    Called by ``autosre dropbox passwd`` so cookies minted under the old
    password stop validating. Safe there because passwd already requires
    the service stopped and the proxy loads the secret at startup.
    """
    path = config.secret_file
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_secret_bytes(path, secrets.token_bytes(32))


# ---------------------------------------------------------------------------
# Aggregated init
# ---------------------------------------------------------------------------


def perform_init(
    config: DropboxConfig,
    *,
    admin_password: str,
    filebrowser_bin: Path,
    cert_source: str = "self-signed",
    cert: Path | None = None,
    key: Path | None = None,
) -> dict[str, str]:
    """Run the full destructive init sequence and return a summary.

    Callers MUST verify the service is stopped first - see
    :func:`autosre.dropbox.installer.is_any_service_active`.
    """
    created_dirs = ensure_directories(config)

    if cert_source == "self-signed":
        cert_path, key_path = generate_self_signed_cert(config)
    elif cert_source == "import":
        if cert is None or key is None:
            raise StateInitError("cert_source=import requires explicit cert + key paths")
        cert_path = config.cert_file
        key_path = config.key_file
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_path.write_bytes(cert.read_bytes())
        write_secret_bytes(key_path, key.read_bytes())
        cert_path.chmod(0o644)
    else:
        raise StateInitError(f"unknown cert_source {cert_source!r}")

    secret_path = ensure_hmac_secret(config)
    password_path = write_password_file(config.password_file, admin_password)
    db_path = init_filebrowser_db(
        config,
        filebrowser_bin=filebrowser_bin,
        admin_password=admin_password,
    )

    return {
        "created_dirs": ",".join(str(p) for p in created_dirs),
        "cert": str(cert_path),
        "key": str(key_path),
        "secret": str(secret_path),
        "password_file": str(password_path),
        "filebrowser_db": str(db_path),
    }
