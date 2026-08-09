"""Tests for argv-free filebrowser password handling (CWE-214 regression net).

The dropbox admin password must NEVER appear as a subprocess argv token
(world-readable via ``/proc/<pid>/cmdline`` while the command runs). Both
``init`` and ``passwd`` now rotate the filebrowser user record through the
REST API of a short-lived loopback instance instead
(:func:`autosre.dropbox.state_init.set_filebrowser_password`).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from autosre.dropbox import state_init
from autosre.dropbox.config import DropboxConfig
from autosre.dropbox.state_init import StateInitError, set_filebrowser_password

NEW_PASSWORD = "correct-horse-battery"


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DropboxConfig:
    monkeypatch.setenv("AUTOSRE_DROPBOX_DATA_DIR", str(tmp_path / "dropbox"))
    cfg = DropboxConfig.load()
    cfg.config_dir.mkdir(parents=True)
    cfg.filebrowser_db.write_bytes(b"stub-db")
    return cfg


class _FakeProc:
    """Stand-in for the temporary filebrowser server process."""

    def __init__(self) -> None:
        self.terminated = False
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


@pytest.fixture
def fake_server(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Mock Popen + the httpx surface of the temporary filebrowser server.

    Returns a dict capturing the spawned argv, the PUT payloads, and the
    fake proc, so tests can assert on them.
    """
    captured: dict[str, Any] = {"argv": None, "puts": [], "proc": _FakeProc()}

    def _fake_popen(args: list[str], **kwargs: Any) -> _FakeProc:
        captured["argv"] = list(args)
        return captured["proc"]

    monkeypatch.setattr(state_init.subprocess, "Popen", _fake_popen)

    def _fake_post(url: str, **kwargs: Any) -> httpx.Response:
        assert url.endswith("/api/login")
        return httpx.Response(200, text="jwt-token", request=httpx.Request("POST", url))

    def _fake_get(self: Any, url: str, **kwargs: Any) -> httpx.Response:
        assert url.endswith("/api/users")
        assert kwargs["headers"]["X-Auth"] == "jwt-token"
        return httpx.Response(
            200,
            json=[{"id": 1, "username": "admin"}],
            request=httpx.Request("GET", url),
        )

    def _fake_put(self: Any, url: str, **kwargs: Any) -> httpx.Response:
        captured["puts"].append((url, kwargs["json"]))
        return httpx.Response(200, request=httpx.Request("PUT", url))

    monkeypatch.setattr(httpx, "post", _fake_post)
    monkeypatch.setattr(httpx.Client, "get", _fake_get, raising=False)
    monkeypatch.setattr(httpx.Client, "put", _fake_put, raising=False)
    return captured


class TestSetFilebrowserPassword:
    def test_success_keeps_secret_off_argv(
        self, config: DropboxConfig, fake_server: dict[str, Any]
    ) -> None:
        set_filebrowser_password(
            config, filebrowser_bin=Path("/bin/filebrowser"), password=NEW_PASSWORD
        )

        # The secret travels in the REST body, never on the spawned argv.
        assert NEW_PASSWORD not in fake_server["argv"]
        (url, payload) = fake_server["puts"][0]
        assert url.endswith("/api/users/1")
        assert payload == {
            "what": "user",
            "which": ["password"],
            "data": {"id": 1, "password": NEW_PASSWORD},
        }
        # The temporary server is torn down again.
        assert fake_server["proc"].terminated

    def test_missing_db_fails_closed(self, config: DropboxConfig) -> None:
        config.filebrowser_db.unlink()
        with pytest.raises(StateInitError, match="DB not found"):
            set_filebrowser_password(
                config, filebrowser_bin=Path("/bin/filebrowser"), password=NEW_PASSWORD
            )

    def test_server_never_ready_fails_closed(
        self,
        config: DropboxConfig,
        fake_server: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _refused(url: str, **kwargs: Any) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        monkeypatch.setattr(httpx, "post", _refused)

        with pytest.raises(StateInitError, match="did not become ready"):
            set_filebrowser_password(
                config,
                filebrowser_bin=Path("/bin/filebrowser"),
                password=NEW_PASSWORD,
                timeout=0.3,
            )
        assert fake_server["proc"].terminated

    def test_update_failure_fails_closed(
        self,
        config: DropboxConfig,
        fake_server: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _fake_put(self: Any, url: str, **kwargs: Any) -> httpx.Response:
            return httpx.Response(500, request=httpx.Request("PUT", url))

        monkeypatch.setattr(httpx.Client, "put", _fake_put, raising=False)

        with pytest.raises(StateInitError, match="password update failed"):
            set_filebrowser_password(
                config, filebrowser_bin=Path("/bin/filebrowser"), password=NEW_PASSWORD
            )
        assert fake_server["proc"].terminated


class TestInitFilebrowserDb:
    def test_admin_password_never_on_argv(
        self, config: DropboxConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """init creates the user with a throwaway placeholder, then installs
        the real password via the REST setter."""
        config.filebrowser_db.unlink()  # init refuses an existing DB

        run_argvs: list[list[str]] = []

        def _fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            run_argvs.append(list(args))
            return subprocess.CompletedProcess(args, 0)

        rest_calls: list[str] = []

        def _fake_set(cfg: DropboxConfig, *, filebrowser_bin: Path, password: str) -> None:
            rest_calls.append(password)

        monkeypatch.setattr(state_init.subprocess, "run", _fake_run)
        monkeypatch.setattr(state_init, "set_filebrowser_password", _fake_set)

        state_init.init_filebrowser_db(
            config,
            filebrowser_bin=Path("/bin/filebrowser"),
            admin_password=NEW_PASSWORD,
        )

        for argv in run_argvs:
            assert NEW_PASSWORD not in argv
        assert rest_calls == [NEW_PASSWORD]

        # The placeholder satisfies filebrowser's 12-char minimum.
        add_argv = next(a for a in run_argvs if "add" in a)
        placeholder = add_argv[add_argv.index("admin") + 1]
        assert len(placeholder) >= 12
        assert placeholder != NEW_PASSWORD


class TestPasswdCommand:
    def test_rest_failure_leaves_password_file_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`autosre dropbox passwd` must fail CLOSED: when the REST rotation
        fails, the proxy-gate password file is not rewritten."""
        from click.testing import CliRunner

        from autosre.commands.dropbox import dropbox
        from autosre.dropbox import credentials, filebrowser, installer, k3s_coord

        monkeypatch.setenv("AUTOSRE_DROPBOX_DATA_DIR", str(tmp_path / "dropbox"))
        monkeypatch.setattr(installer, "is_any_service_active", lambda: False)
        monkeypatch.setattr(k3s_coord, "check_consistency", lambda _d: None)
        monkeypatch.setattr(k3s_coord, "is_k3s_managed", lambda _d: False)
        monkeypatch.setattr(filebrowser, "find_or_download", lambda: Path("/bin/filebrowser"))
        monkeypatch.setattr(credentials, "resolve_password", lambda **_kw: NEW_PASSWORD)

        wrote: list[str] = []
        monkeypatch.setattr(credentials, "write_password_file", lambda _p, pw: wrote.append(pw))

        def _boom(cfg: Any, *, filebrowser_bin: Path, password: str) -> None:
            raise StateInitError("temporary filebrowser at stub did not become ready")

        monkeypatch.setattr(state_init, "set_filebrowser_password", _boom)

        result = CliRunner().invoke(dropbox, ["passwd", "--password-stdin"])
        assert result.exit_code == 1
        assert "nothing changed" in result.output
        assert wrote == []

    def test_success_rotates_rest_then_password_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from autosre.commands.dropbox import dropbox
        from autosre.dropbox import credentials, filebrowser, installer, k3s_coord

        monkeypatch.setenv("AUTOSRE_DROPBOX_DATA_DIR", str(tmp_path / "dropbox"))
        monkeypatch.setattr(installer, "is_any_service_active", lambda: False)
        monkeypatch.setattr(k3s_coord, "check_consistency", lambda _d: None)
        monkeypatch.setattr(k3s_coord, "is_k3s_managed", lambda _d: False)
        monkeypatch.setattr(filebrowser, "find_or_download", lambda: Path("/bin/filebrowser"))
        monkeypatch.setattr(credentials, "resolve_password", lambda **_kw: NEW_PASSWORD)

        calls: list[str] = []
        monkeypatch.setattr(
            state_init,
            "set_filebrowser_password",
            lambda cfg, *, filebrowser_bin, password: calls.append(f"rest:{password}"),
        )
        monkeypatch.setattr(
            credentials, "write_password_file", lambda _p, pw: calls.append(f"file:{pw}")
        )

        result = CliRunner().invoke(dropbox, ["passwd", "--password-stdin"])
        assert result.exit_code == 0, result.output
        # REST rotation first (fail-closed ordering), then the gate file.
        assert calls == [f"rest:{NEW_PASSWORD}", f"file:{NEW_PASSWORD}"]

    @staticmethod
    def _passwd_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
        from autosre.dropbox import credentials, filebrowser, installer, k3s_coord

        monkeypatch.setattr(installer, "is_any_service_active", lambda: False)
        monkeypatch.setattr(k3s_coord, "check_consistency", lambda _d: None)
        monkeypatch.setattr(k3s_coord, "is_k3s_managed", lambda _d: False)
        monkeypatch.setattr(filebrowser, "find_or_download", lambda: Path("/bin/filebrowser"))
        monkeypatch.setattr(credentials, "resolve_password", lambda **_kw: NEW_PASSWORD)

    def test_passwd_resolves_sidecar_recorded_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """passwd must rotate the SAME instance the installed service runs
        with: the installer records --config-file in the sidecar (and bakes
        it into the unit), so passwd has to resolve that TOML, not the
        operator shell's env/XDG defaults."""
        from click.testing import CliRunner

        from autosre.commands.dropbox import dropbox
        from autosre.dropbox import credentials, installer

        monkeypatch.delenv("AUTOSRE_DROPBOX_DATA_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))

        custom_data = tmp_path / "custom-instance"
        toml = tmp_path / "dropbox.toml"
        toml.write_text(f'[dropbox]\ndata_dir = "{custom_data}"\n')
        installer._save_sidecar(
            {
                "version": 1,
                "mode": "user",
                "service_user": "me",
                "config_file": str(toml),
                "config_data_dir": str(custom_data),
                "config_files_dir": str(custom_data / "files"),
                "units": [],
            }
        )

        self._passwd_mocks(monkeypatch)
        seen_dbs: list[Path] = []
        monkeypatch.setattr(
            state_init,
            "set_filebrowser_password",
            lambda cfg, *, filebrowser_bin, password: seen_dbs.append(cfg.filebrowser_db),
        )
        monkeypatch.setattr(state_init, "rotate_hmac_secret", lambda _cfg: Path("/x"))
        monkeypatch.setattr(credentials, "write_password_file", lambda _p, _pw: None)

        result = CliRunner().invoke(dropbox, ["passwd", "--password-stdin"])
        assert result.exit_code == 0, result.output
        assert seen_dbs == [custom_data / "config" / "filebrowser.db"]

    def test_passwd_explicit_config_file_wins_over_sidecar(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from autosre.commands.dropbox import dropbox
        from autosre.dropbox import credentials, installer

        monkeypatch.delenv("AUTOSRE_DROPBOX_DATA_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))

        sidecar_data = tmp_path / "sidecar-instance"
        explicit_data = tmp_path / "explicit-instance"
        sidecar_toml = tmp_path / "sidecar.toml"
        sidecar_toml.write_text(f'[dropbox]\ndata_dir = "{sidecar_data}"\n')
        explicit_toml = tmp_path / "explicit.toml"
        explicit_toml.write_text(f'[dropbox]\ndata_dir = "{explicit_data}"\n')
        installer._save_sidecar(
            {
                "version": 1,
                "mode": "user",
                "service_user": "me",
                "config_file": str(sidecar_toml),
                "config_data_dir": str(sidecar_data),
                "units": [],
            }
        )

        self._passwd_mocks(monkeypatch)
        seen_dbs: list[Path] = []
        monkeypatch.setattr(
            state_init,
            "set_filebrowser_password",
            lambda cfg, *, filebrowser_bin, password: seen_dbs.append(cfg.filebrowser_db),
        )
        monkeypatch.setattr(state_init, "rotate_hmac_secret", lambda _cfg: Path("/x"))
        monkeypatch.setattr(credentials, "write_password_file", lambda _p, _pw: None)

        result = CliRunner().invoke(
            dropbox,
            ["passwd", "--config-file", str(explicit_toml), "--password-stdin"],
        )
        assert result.exit_code == 0, result.output
        assert seen_dbs == [explicit_data / "config" / "filebrowser.db"]

    def test_init_resolves_sidecar_recorded_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bare `init` (no --config-file) must bootstrap state at the SAME
        instance the installed service runs with, not the default paths."""
        from click.testing import CliRunner

        from autosre.commands.dropbox import dropbox
        from autosre.dropbox import credentials, filebrowser, installer, k3s_coord

        monkeypatch.delenv("AUTOSRE_DROPBOX_DATA_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))

        custom_data = tmp_path / "custom-instance"
        toml = tmp_path / "dropbox.toml"
        toml.write_text(f'[dropbox]\ndata_dir = "{custom_data}"\n')
        installer._save_sidecar(
            {
                "version": 1,
                "mode": "user",
                "service_user": "me",
                "config_file": str(toml),
                "config_data_dir": str(custom_data),
                "units": [],
            }
        )

        monkeypatch.setattr(installer, "is_any_service_active", lambda: False)
        monkeypatch.setattr(k3s_coord, "check_consistency", lambda _d: None)
        monkeypatch.setattr(k3s_coord, "is_k3s_managed", lambda _d: False)
        monkeypatch.setattr(filebrowser, "find_or_download", lambda: Path("/bin/filebrowser"))
        monkeypatch.setattr(credentials, "resolve_password", lambda **_kw: NEW_PASSWORD)

        seen_data_dirs: list[Path] = []

        def fake_perform_init(config: Any, **_kw: Any) -> dict[str, str]:
            seen_data_dirs.append(config.data_dir)
            return {"status": "ok"}

        monkeypatch.setattr(state_init, "perform_init", fake_perform_init)

        result = CliRunner().invoke(dropbox, ["init", "--password-stdin"])
        assert result.exit_code == 0, result.output
        assert seen_data_dirs == [custom_data]

    def test_passwd_rotates_hmac_secret_killing_old_cookies(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cookie minted before the password change must fail validation
        afterwards: rotating a compromised password has to evict whoever
        holds a cookie from the old credential."""
        import time

        from click.testing import CliRunner

        from autosre.commands.dropbox import dropbox
        from autosre.dropbox import proxy

        monkeypatch.setenv("AUTOSRE_DROPBOX_DATA_DIR", str(tmp_path / "dropbox"))
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))

        config = DropboxConfig.load()
        config.config_dir.mkdir(parents=True)
        old_secret = state_init.ensure_hmac_secret(config).read_bytes()
        token = proxy._sign(old_secret, int(time.time()) + 3600)
        assert proxy._verify(old_secret, token)

        self._passwd_mocks(monkeypatch)
        monkeypatch.setattr(state_init, "set_filebrowser_password", lambda *_a, **_kw: None)

        result = CliRunner().invoke(dropbox, ["passwd", "--password-stdin"])
        assert result.exit_code == 0, result.output

        new_secret = config.secret_file.read_bytes()
        assert new_secret != old_secret
        assert not proxy._verify(new_secret, token)


def _find_real_filebrowser() -> Path | None:
    on_path = shutil.which("filebrowser")
    if on_path:
        return Path(on_path)
    return None


@pytest.mark.slow
@pytest.mark.skipif(_find_real_filebrowser() is None, reason="filebrowser binary not installed")
def test_set_filebrowser_password_against_real_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end against the real binary: the rotated password must verify
    under auth.method=json and the old one must be rejected."""
    fb = _find_real_filebrowser()
    assert fb is not None
    monkeypatch.setenv("AUTOSRE_DROPBOX_DATA_DIR", str(tmp_path / "dropbox"))
    config = DropboxConfig.load()
    config.config_dir.mkdir(parents=True)
    config.files_dir.mkdir(parents=True)
    db = config.filebrowser_db

    def _fb(*args: str) -> None:
        subprocess.run([str(fb), *args, "-d", str(db)], check=True, capture_output=True)

    _fb("config", "init")
    _fb("config", "set", "--root", str(config.files_dir), "--auth.method=noauth")
    _fb("users", "add", "admin", "old-placeholder-pw", "--perm.admin")

    set_filebrowser_password(config, filebrowser_bin=fb, password=NEW_PASSWORD)

    _fb("config", "set", "--auth.method=json")
    port = state_init._free_loopback_port()
    proc = subprocess.Popen(
        [str(fb), "-d", str(db), "--address", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        base = f"http://127.0.0.1:{port}"

        def _login(password: str) -> int:
            deadline_attempts = 50
            for _ in range(deadline_attempts):
                try:
                    resp = httpx.post(
                        f"{base}/api/login",
                        json={"username": "admin", "password": password, "recaptcha": ""},
                        timeout=2,
                    )
                except httpx.HTTPError:
                    import time

                    time.sleep(0.1)
                    continue
                return resp.status_code
            return -1

        assert _login(NEW_PASSWORD) == 200
        assert _login("old-placeholder-pw") == 403
    finally:
        proc.terminate()
        proc.wait(timeout=5)
