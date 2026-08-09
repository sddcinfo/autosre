"""Tests for autosre.dropbox.state_init - idempotent re-init + secret hygiene.

Two regression surfaces:

- A partially-completed init (cert generated, then a later step failed)
  used to brick every re-run with "refusing to overwrite"; init must
  detect-and-complete instead.
- Secret material (HMAC secret, imported TLS key) used to be written with
  umask-default permissions and chmod'd afterwards, leaving a window where
  the content was world-readable.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autosre.dropbox import state_init
from autosre.dropbox.config import DropboxConfig

PASSWORD = "correct-horse-battery"


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DropboxConfig:
    monkeypatch.setenv("AUTOSRE_DROPBOX_DATA_DIR", str(tmp_path / "dropbox"))
    cfg = DropboxConfig.load()
    state_init.ensure_directories(cfg)
    return cfg


@pytest.fixture
def fake_openssl(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace subprocess.run with a dispatcher that emulates openssl
    (creates the -keyout/-out files with run-unique content) and accepts
    every filebrowser invocation."""
    captured: dict[str, Any] = {"openssl_runs": 0, "argvs": []}

    def _fake_run(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured["argvs"].append(list(args))
        if "-keyout" in args:
            captured["openssl_runs"] += 1
            marker = str(captured["openssl_runs"]).encode()
            Path(args[args.index("-keyout") + 1]).write_bytes(b"KEY-" + marker)
            Path(args[args.index("-out") + 1]).write_bytes(b"CERT-" + marker)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(state_init.subprocess, "run", _fake_run)
    monkeypatch.setattr(state_init.shutil, "which", lambda _name: "/usr/bin/openssl")
    return captured


class TestWriteSecretBytes:
    def test_mode_0600_at_creation(self, tmp_path: Path) -> None:
        path = tmp_path / "secret"
        old_umask = os.umask(0)
        try:
            state_init.write_secret_bytes(path, b"s" * 32)
        finally:
            os.umask(old_umask)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert path.read_bytes() == b"s" * 32

    def test_replaces_existing_looser_file(self, tmp_path: Path) -> None:
        path = tmp_path / "secret"
        path.write_bytes(b"old")
        path.chmod(0o644)
        state_init.write_secret_bytes(path, b"new")
        assert path.read_bytes() == b"new"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


class TestHmacSecret:
    def test_ensure_is_idempotent(self, config: DropboxConfig) -> None:
        first = state_init.ensure_hmac_secret(config).read_bytes()
        second = state_init.ensure_hmac_secret(config).read_bytes()
        assert first == second
        assert stat.S_IMODE(config.secret_file.stat().st_mode) == 0o600

    def test_rotate_replaces_secret(self, config: DropboxConfig) -> None:
        old = state_init.ensure_hmac_secret(config).read_bytes()
        new = state_init.rotate_hmac_secret(config).read_bytes()
        assert new != old
        assert len(new) == 32
        assert stat.S_IMODE(config.secret_file.stat().st_mode) == 0o600

    def test_rotation_invalidates_existing_cookies(self, config: DropboxConfig) -> None:
        import time

        from autosre.dropbox import proxy

        old_secret = state_init.ensure_hmac_secret(config).read_bytes()
        token = proxy._sign(old_secret, int(time.time()) + 3600)
        assert proxy._verify(old_secret, token)

        new_secret = state_init.rotate_hmac_secret(config).read_bytes()
        assert not proxy._verify(new_secret, token)


class TestCertGenerationIdempotent:
    def test_existing_pair_is_kept(self, config: DropboxConfig) -> None:
        """A complete pair (from a prior init that failed later) is reused;
        openssl must not even be needed."""
        config.cert_file.write_bytes(b"CERT-prior")
        config.key_file.write_bytes(b"KEY-prior")

        cert, key = state_init.generate_self_signed_cert(config)
        assert cert.read_bytes() == b"CERT-prior"
        assert key.read_bytes() == b"KEY-prior"

    def test_orphaned_half_is_regenerated(
        self, config: DropboxConfig, fake_openssl: dict[str, Any]
    ) -> None:
        config.key_file.write_bytes(b"KEY-orphan")  # cert missing

        cert, key = state_init.generate_self_signed_cert(config)
        assert fake_openssl["openssl_runs"] == 1
        assert cert.read_bytes() == b"CERT-1"
        assert key.read_bytes() == b"KEY-1"


class TestInitFilebrowserDbIdempotent:
    def test_existing_db_is_rebuilt(
        self, config: DropboxConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config.filebrowser_db.write_bytes(b"stale-partial-db")

        stale_seen_by_init: list[bool] = []

        def _fake_run(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            if "init" in args:
                # The stale DB must be gone before filebrowser re-creates it.
                stale_seen_by_init.append(config.filebrowser_db.exists())
            return subprocess.CompletedProcess(args, 0)

        monkeypatch.setattr(state_init.subprocess, "run", _fake_run)
        monkeypatch.setattr(state_init, "set_filebrowser_password", lambda *_a, **_kw: None)

        db = state_init.init_filebrowser_db(
            config, filebrowser_bin=Path("/bin/filebrowser"), admin_password=PASSWORD
        )
        assert db == config.filebrowser_db
        assert stale_seen_by_init == [False]


class TestPerformInitResumable:
    """A failure partway through perform_init must not brick the re-run:
    the second invocation converges instead of refusing."""

    def test_rerun_after_partial_failure_converges(
        self,
        config: DropboxConfig,
        fake_openssl: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # First run: the filebrowser step (the last one) blows up after the
        # cert, secret, and password file already landed on disk.
        def _boom(*_args: Any, **_kwargs: Any) -> None:
            raise state_init.StateInitError("temporary filebrowser exited")

        monkeypatch.setattr(state_init, "set_filebrowser_password", _boom)
        with pytest.raises(state_init.StateInitError, match="temporary filebrowser"):
            state_init.perform_init(
                config, admin_password=PASSWORD, filebrowser_bin=Path("/bin/filebrowser")
            )
        assert config.cert_file.exists()
        first_cert = config.cert_file.read_bytes()
        first_secret = config.secret_file.read_bytes()

        # Second run: the flaky step works now; init must complete, reusing
        # the already-generated cert pair and the seeded secret.
        monkeypatch.setattr(state_init, "set_filebrowser_password", lambda *_a, **_kw: None)
        summary = state_init.perform_init(
            config, admin_password=PASSWORD, filebrowser_bin=Path("/bin/filebrowser")
        )
        assert summary["cert"] == str(config.cert_file)
        assert config.cert_file.read_bytes() == first_cert
        assert config.secret_file.read_bytes() == first_secret
        assert fake_openssl["openssl_runs"] == 1

    def test_imported_key_lands_0600_without_chmod_window(
        self, config: DropboxConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        src_cert = tmp_path / "src-cert.pem"
        src_key = tmp_path / "src-key.pem"
        src_cert.write_bytes(b"CERT")
        src_key.write_bytes(b"KEY")
        monkeypatch.setattr(
            state_init.subprocess,
            "run",
            lambda args, **_kw: subprocess.CompletedProcess(args, 0),
        )
        monkeypatch.setattr(state_init, "set_filebrowser_password", lambda *_a, **_kw: None)

        old_umask = os.umask(0)
        try:
            state_init.perform_init(
                config,
                admin_password=PASSWORD,
                filebrowser_bin=Path("/bin/filebrowser"),
                cert_source="import",
                cert=src_cert,
                key=src_key,
            )
        finally:
            os.umask(old_umask)
        assert config.key_file.read_bytes() == b"KEY"
        assert stat.S_IMODE(config.key_file.stat().st_mode) == 0o600
