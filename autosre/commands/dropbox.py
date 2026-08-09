"""``autosre dropbox`` commands."""

from __future__ import annotations

import subprocess
from pathlib import Path

import click


@click.group("dropbox")
def dropbox() -> None:
    """Self-hosted file dropbox with a stealth password gate.

    Runs a ``filebrowser`` backend on ``127.0.0.1:<upstream_port>`` behind
    an autosre TLS+HTTP proxy on ``<listen_port>`` (default ``8443``).
    The proxy peek-dispatches TLS vs plain HTTP on the same port and
    guards access with an HMAC-signed cookie; there's a minimal
    password-only login page (no branding / CSS / username field).

    Three-step setup::

      autosre dropbox install --config-file ~/.config/autosre/dropbox.toml
      autosre dropbox init    --config-file ~/.config/autosre/dropbox.toml --password-stdin
      autosre dropbox start

    Install is non-destructive (unit files + binary only); init is
    destructive (certs + DB + password + secret) and refuses while the
    service is running.
    """
    pass


def _dropbox_load_config(config_file: str | None) -> DropboxConfigType:
    from autosre.dropbox.config import DropboxConfig

    path = Path(config_file).expanduser() if config_file else None
    return DropboxConfig.load(config_file=path)


def _dropbox_load_installed_config(config_file: str | None) -> DropboxConfigType:
    """Resolve config the way the installed service does.

    The installer bakes ``AUTOSRE_DROPBOX_CONFIG_FILE`` into the systemd
    unit and records the same path in its sidecar; the operator shell has
    neither. Commands that mutate the live installation (``passwd``) or
    inspect it (``status``) must resolve the sidecar-recorded TOML, or a
    custom-config install would be rotated/checked against the wrong
    paths. Precedence: explicit ``--config-file``, then the sidecar
    record, then the usual env/XDG fallback.
    """
    if config_file is None:
        from autosre.dropbox.installer import _load_sidecar

        sidecar = _load_sidecar()
        if sidecar is not None and sidecar.get("config_file"):
            config_file = str(sidecar["config_file"])
    return _dropbox_load_config(config_file)


# Type alias for type checker (lazy import pattern - mypy tolerates the string)
from typing import TYPE_CHECKING  # noqa: E402

if TYPE_CHECKING:
    from autosre.dropbox.config import DropboxConfig as DropboxConfigType


@dropbox.command("install", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--config-file", type=click.Path(), default=None, help="Path to a dropbox.toml config file."
)
@click.option(
    "--data-dir", type=click.Path(), default=None, help="Override dropbox data directory."
)
@click.option("--listen-port", type=int, default=None, help="Override public listen port.")
@click.option("--upstream-port", type=int, default=None, help="Override filebrowser upstream port.")
@click.option(
    "--system",
    "system_mode",
    is_flag=True,
    help="Install into /etc/systemd/system/ (requires sudo).",
)
@click.option(
    "--service-user", default=None, help="(system-mode only) account the service runs as."
)
@click.option(
    "--filebrowser-bin",
    type=click.Path(),
    default=None,
    help="Path to filebrowser binary (default: auto-download).",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite existing unit files that differ from the planned content.",
)
def dropbox_install(
    config_file: str | None,
    data_dir: str | None,
    listen_port: int | None,
    upstream_port: int | None,
    system_mode: bool,
    service_user: str | None,
    filebrowser_bin: str | None,
    force: bool,
) -> None:
    """Write unit files + ensure the filebrowser binary is present.

    Non-destructive: never touches certs, DB, or password files. Use
    ``autosre dropbox init`` for the destructive state bootstrap.
    """
    import os as _os

    from autosre.dropbox import filebrowser as fb_helper
    from autosre.dropbox.installer import (
        InstallMode,
        build_install_context,
        detect_init_system,
        install,
        probe_systemd_system_operable,
        probe_systemd_user_operable,
    )

    # CLI overrides flow through the env vars so DropboxConfig.load picks them up.
    if data_dir:
        _os.environ["AUTOSRE_DROPBOX_DATA_DIR"] = data_dir
    if listen_port is not None:
        _os.environ["AUTOSRE_DROPBOX_LISTEN_PORT"] = str(listen_port)
    if upstream_port is not None:
        _os.environ["AUTOSRE_DROPBOX_UPSTREAM_PORT"] = str(upstream_port)

    config = _dropbox_load_config(config_file)

    init_system = detect_init_system()
    if init_system.value != "systemd":
        click.secho(
            f"unsupported init system ({init_system.value}); run the proxy manually:",
            fg="red",
        )
        click.echo(
            f"  AUTOSRE_DROPBOX_DATA_DIR={config.data_dir} "
            f"AUTOSRE_DROPBOX_LISTEN_PORT={config.listen_port} "
            f"python -m autosre.dropbox.proxy"
        )
        raise SystemExit(1)

    mode = InstallMode.SYSTEM if system_mode else InstallMode.USER
    if mode is InstallMode.USER:
        ok, detail = probe_systemd_user_operable()
        if not ok:
            click.secho(f"systemd --user is not operable: {detail}", fg="red")
            click.echo("try --system (runs units from /etc/systemd/system, requires sudo)")
            raise SystemExit(1)
    else:
        ok, detail = probe_systemd_system_operable()
        if not ok:
            click.secho(f"systemd system manager unreachable: {detail}", fg="red")
            raise SystemExit(1)

    fb_path: Path | None = None
    if filebrowser_bin:
        fb_path = Path(filebrowser_bin).expanduser()
    else:
        fb_path = fb_helper.find_or_download()

    ctx = build_install_context(
        config=config,
        mode=mode,
        service_user=service_user,
        python_bin=None,
        filebrowser_bin=fb_path,
        repo_dir=None,
        config_file=Path(config_file).expanduser() if config_file else None,
    )

    try:
        result = install(ctx, force=force)
    except (RuntimeError, ValueError) as exc:
        click.secho(f"install failed: {exc}", fg="red")
        raise SystemExit(1) from exc

    click.secho(f"Installed dropbox units ({result['mode']} mode).", fg="green")
    click.echo(f"Service user: {result['service_user']}")
    click.echo(f"Target dir:   {result['target_dir']}")
    for path in result["written"]:
        click.echo(f"  [+] wrote    {path}")
    for path in result["skipped"]:
        click.echo(f"  [·] skipped  {path} (unchanged)")
    click.echo(f"Sidecar: {result['sidecar']}")
    click.echo()
    click.echo("Next step:")
    click.echo(
        f"  autosre dropbox init{(' --config-file ' + config_file) if config_file else ''} --password-stdin"
    )


@dropbox.command("init", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--config-file", type=click.Path(), default=None)
@click.option("--password-stdin", "from_stdin", is_flag=True, help="Read password from stdin.")
@click.option(
    "--password-file",
    "from_file",
    type=click.Path(),
    default=None,
    help="Read password from a 0600 file.",
)
@click.option("--cert-source", type=click.Choice(["self-signed", "import"]), default="self-signed")
@click.option(
    "--cert", type=click.Path(), default=None, help="(import only) path to existing cert PEM."
)
@click.option(
    "--key", type=click.Path(), default=None, help="(import only) path to existing key PEM."
)
def dropbox_init(
    config_file: str | None,
    from_stdin: bool,
    from_file: str | None,
    cert_source: str,
    cert: str | None,
    key: str | None,
) -> None:
    """Generate cert, init filebrowser DB, write password + HMAC secret.

    Destructive: writes to the configured ``tls_dir`` and ``config_dir``.
    Refuses while the dropbox service is active - stop it first. Password
    must be supplied via interactive prompt, ``--password-stdin``, or
    ``--password-file`` (no literal flag).
    """
    from autosre.dropbox import filebrowser as fb_helper
    from autosre.dropbox import k3s_coord
    from autosre.dropbox.credentials import PasswordError, resolve_password
    from autosre.dropbox.installer import is_any_service_active
    from autosre.dropbox.state_init import StateInitError, perform_init

    if is_any_service_active():
        click.secho(
            "dropbox service is running; stop it before init (`autosre dropbox stop`)",
            fg="red",
        )
        raise SystemExit(1)

    # init destructively bootstraps certs/DB/HMAC at config-derived paths, so it
    # must resolve the installed config the way the service does. Otherwise an
    # `install --config-file custom.toml` followed by a bare `init` would write
    # state at the DEFAULT paths while the unit reads the custom config (same
    # defect class as the fixed passwd-ignores-installed-config bug).
    config = _dropbox_load_installed_config(config_file)

    try:
        k3s_coord.check_consistency(config.data_dir)
    except k3s_coord.K3sCoordError as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1) from exc

    try:
        password = resolve_password(
            from_stdin=from_stdin,
            from_file=Path(from_file).expanduser() if from_file else None,
        )
    except PasswordError as exc:
        click.secho(f"password input error: {exc}", fg="red")
        raise SystemExit(1) from exc

    fb_path = fb_helper.find_or_download()

    import contextlib

    coord_ctx: contextlib.AbstractContextManager[None] = (
        k3s_coord.scoped_down()
        if k3s_coord.is_k3s_managed(config.data_dir)
        else contextlib.nullcontext()
    )
    with coord_ctx:
        try:
            result = perform_init(
                config,
                admin_password=password,
                filebrowser_bin=fb_path,
                cert_source=cert_source,
                cert=Path(cert).expanduser() if cert else None,
                key=Path(key).expanduser() if key else None,
            )
        except StateInitError as exc:
            click.secho(f"init failed: {exc}", fg="red")
            raise SystemExit(1) from exc

    click.secho("Dropbox state initialized.", fg="green")
    for label, value in result.items():
        click.echo(f"  {label}: {value}")
    click.echo()
    click.echo("Next step: `autosre dropbox start` (or `sddc k3s deploy --stack autosre`)")


@dropbox.command("start")
def dropbox_start() -> None:
    """Enable + start both dropbox units."""
    from autosre.dropbox.installer import enable_and_start

    try:
        result = enable_and_start()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        click.secho(f"start failed: {exc}", fg="red")
        raise SystemExit(1) from exc
    click.secho(f"Started: {', '.join(result['started'])} ({result['mode']})", fg="green")


@dropbox.command("stop")
def dropbox_stop() -> None:
    """Stop both dropbox units."""
    from autosre.dropbox.installer import systemctl_action

    result = systemctl_action("stop")
    for r in result["results"]:
        colour = "green" if r["returncode"] == 0 else "red"
        click.secho(f"  [{r['returncode']}] {r['unit']}", fg=colour)


@dropbox.command("restart")
def dropbox_restart() -> None:
    """Restart both dropbox units."""
    from autosre.dropbox.installer import systemctl_action

    result = systemctl_action("restart")
    for r in result["results"]:
        colour = "green" if r["returncode"] == 0 else "red"
        click.secho(f"  [{r['returncode']}] {r['unit']}", fg=colour)


@dropbox.command("status")
def dropbox_status() -> None:
    """Show dropbox installation + unit state."""
    from autosre.dropbox.credentials import verify_password_file_mode
    from autosre.dropbox.installer import status

    result = status()
    if not result["installed"]:
        click.secho("not installed", fg="yellow")
        return

    click.echo(f"mode:        {result['mode']}")
    click.echo(f"service user: {result['service_user']}")
    click.echo(f"config file: {result['config_file']}")
    click.echo(f"data dir:    {result['config_data_dir']}")
    click.echo(f"listen port: {result['config_listen_port']}")
    click.echo("units:")
    for unit in result["units"]:
        colour = "green" if unit["status"] == "active" else "yellow"
        click.secho(f"  [{unit['status']}] {unit['unit']}", fg=colour)
    if result["drift"]:
        click.secho("drift:", fg="red")
        for unit in result["drift"]:
            click.echo(f"  {unit['status']}: {unit['path']}")

    # Password file mode sanity check (against the installed config)
    config = _dropbox_load_installed_config(None)
    ok, detail = verify_password_file_mode(config.password_file)
    colour = "green" if ok else "red"
    click.secho(f"password file: {detail}", fg=colour)


@dropbox.command("logs", context_settings={"ignore_unknown_options": True})
@click.option("-f", "--follow", is_flag=True, help="Follow log output (journalctl -f).")
@click.option("-n", "--lines", type=int, default=100, help="Show the last N lines.")
def dropbox_logs(follow: bool, lines: int) -> None:
    """Tail journalctl for both dropbox units."""
    from autosre.dropbox.installer import _mode_from_sidecar, _unit_names_from_sidecar

    try:
        mode = _mode_from_sidecar()
        units = _unit_names_from_sidecar()
    except RuntimeError as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1) from exc

    cmd = ["journalctl"]
    if mode.value == "user":
        cmd.append("--user")
    else:
        cmd.insert(0, "sudo")
    for unit in units:
        cmd.extend(["-u", unit])
    cmd.extend(["-n", str(lines), "--no-pager"])
    if follow:
        cmd.append("-f")
    subprocess.run(cmd, check=False)


@dropbox.command("passwd")
@click.option("--config-file", type=click.Path(), default=None)
@click.option("--password-stdin", "from_stdin", is_flag=True)
@click.option("--password-file", "from_file", type=click.Path(), default=None)
def dropbox_passwd(config_file: str | None, from_stdin: bool, from_file: str | None) -> None:
    """Change the dropbox admin password.

    Refuses while the service is running. Uses the same credential input
    rules as ``init``: interactive prompt, ``--password-stdin``, or
    ``--password-file``. The filebrowser user record is rotated over the
    REST API of a short-lived loopback instance, so the secret never
    appears on a subprocess argv (where it would be world-readable via
    ``/proc/<pid>/cmdline``). Also reseeds the HMAC cookie secret so
    sessions minted under the old password stop validating.
    """
    import contextlib

    from autosre.dropbox import filebrowser as fb_helper
    from autosre.dropbox import k3s_coord
    from autosre.dropbox.credentials import (
        PasswordError,
        resolve_password,
        write_password_file,
    )
    from autosre.dropbox.installer import is_any_service_active
    from autosre.dropbox.state_init import (
        StateInitError,
        rotate_hmac_secret,
        set_filebrowser_password,
    )

    if is_any_service_active():
        click.secho(
            "dropbox service is running; stop it before changing the password",
            fg="red",
        )
        raise SystemExit(1)

    config = _dropbox_load_installed_config(config_file)

    try:
        k3s_coord.check_consistency(config.data_dir)
    except k3s_coord.K3sCoordError as exc:
        click.secho(str(exc), fg="red")
        raise SystemExit(1) from exc

    try:
        password = resolve_password(
            from_stdin=from_stdin,
            from_file=Path(from_file).expanduser() if from_file else None,
        )
    except PasswordError as exc:
        click.secho(f"password input error: {exc}", fg="red")
        raise SystemExit(1) from exc

    coord_ctx: contextlib.AbstractContextManager[None] = (
        k3s_coord.scoped_down()
        if k3s_coord.is_k3s_managed(config.data_dir)
        else contextlib.nullcontext()
    )
    fb_path = fb_helper.find_or_download()
    with coord_ctx:
        # Update filebrowser's own user record FIRST (so a failure changes
        # nothing), keeping its UI auth (if ever used) in sync. Goes through
        # the REST API of a temporary loopback instance: the secret travels
        # in a JSON body, never on argv.
        try:
            set_filebrowser_password(config, filebrowser_bin=fb_path, password=password)
        except StateInitError as exc:
            click.secho(f"passwd failed (nothing changed): {exc}", fg="red")
            raise SystemExit(1) from exc
        write_password_file(config.password_file, password)
        # Reseed the HMAC cookie secret: without this, cookies minted under
        # the old password stay valid for up to cookie_ttl_seconds, so
        # rotating a compromised password would not evict the holder.
        rotate_hmac_secret(config)
    click.secho("password updated; existing login cookies invalidated.", fg="green")
    click.echo(
        "Restart the service: `autosre dropbox start` (host) or "
        "the k3s deployment is already restored automatically."
    )


@dropbox.command("uninstall")
@click.option("--purge", is_flag=True, help="Also remove the data directory (NOT files_dir).")
@click.option(
    "--purge-files",
    is_flag=True,
    help="With --purge: also delete files_dir (every uploaded file). Irreversible.",
)
def dropbox_uninstall(purge: bool, purge_files: bool) -> None:
    """Stop + disable + remove unit files.

    ``--purge`` also removes the data dir, always preserving the uploaded
    user files (``files_dir``). Add ``--purge-files`` to delete those too.
    """
    from autosre.dropbox.installer import uninstall

    if purge_files and not purge:
        click.secho("--purge-files requires --purge", fg="red")
        raise SystemExit(1)
    result = uninstall(purge=purge, purge_files=purge_files)
    if "note" in result:
        click.secho(result["note"], fg="yellow")
        return
    for path in result.get("removed", []):
        click.echo(f"  [-] {path}")
    for path in result.get("purged", []):
        click.secho(f"  purged {path}", fg="yellow")
    for path in result.get("preserved", []):
        click.echo(f"  preserved {path} (user files; use --purge-files to delete)")
    click.secho("Uninstalled.", fg="green")


@dropbox.group("config")
def dropbox_config() -> None:
    """Inspect dropbox configuration."""
    pass


@dropbox_config.command("show")
@click.option("--config-file", type=click.Path(), default=None)
def dropbox_config_show(config_file: str | None) -> None:
    """Print the resolved dropbox config (never includes password material)."""
    from dataclasses import asdict

    config = _dropbox_load_config(config_file)
    data = asdict(config)
    for key, value in sorted(data.items()):
        click.echo(f"  {key}: {value}")
    click.echo(f"  cert_file (derived): {config.cert_file}")
    click.echo(f"  key_file  (derived): {config.key_file}")
    click.echo(f"  filebrowser_db (derived): {config.filebrowser_db}")
