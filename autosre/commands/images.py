"""``autosre images`` - build / load / publish the autosre proxy images.

The two custom proxy images build entirely from this repo's ``docker/`` tree, so
anyone with the public repo can produce them - no private monorepo needed:

* ``autosre-proxy`` - Anthropic Messages API -> vLLM bridge
* ``autosre-codex-proxy`` - OpenAI Responses API (Codex) -> vLLM bridge

Built with **rootless buildah** (daemonless): the box is k3s/containerd-only and
runs no docker daemon, so there is nothing to unmask or start. ``build`` produces
them tagged ``ghcr.io/sddcinfo/<name>:<tag>``; ``load`` imports them into k3s
containerd via a docker-archive + ``k3s ctr images import`` (offline deploy - the
chart's ``pullPolicy: IfNotPresent`` finds them locally); ``push`` publishes them
to the public registry (online deploy - a fresh box pulls them). The same
ghcr-qualified tag serves both paths, so ``helm/autosre`` references
``ghcr.io/sddcinfo/<name>`` with no dependency on how the image got there. (vLLM /
browserless / filebrowser are upstream images - not built or published here.)
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import click

REGISTRY = "ghcr.io/sddcinfo"

# Image short-name -> Dockerfile (relative to the repo root). The build CONTEXT
# is always the repo root (the Dockerfiles do ``COPY . .`` + ``pip install -e .``).
# Short names match helm/autosre/values.yaml (images.*.repository, sans registry).
_IMAGES: dict[str, str] = {
    "autosre-proxy": "docker/Dockerfile.proxy",
    "autosre-codex-proxy": "docker/Dockerfile.codex-proxy",
}

# Flat floor when the image size can't be queried; otherwise free space must cover
# the archive (~image size) plus headroom for the concurrent ctr import read.
_MIN_FREE_BYTES = 10 * 1024**3
_GHCR_USER = os.environ.get("GHCR_USER", "sddcinfo")


def _repo_root() -> Path:
    """Source-tree root (commands/ -> autosre/ -> repo root). Build is dev/CI
    only - never on the appliance - so require the source checkout."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "pyproject.toml").exists():
        raise click.ClickException(
            f"image build needs the autosre source tree (no pyproject.toml at {root}); "
            "run from a source checkout, not an installed wheel"
        )
    return root


def _default_tag() -> str:
    """Tag images with the release version so they track releases reproducibly.

    The repo's ``pyproject.toml`` version is the source of truth - it survives a
    stale venv install (a non-refreshed editable/wheel can report an OLD version
    via importlib.metadata, which then mis-tags the built image). Fall back to the
    installed metadata, then ``latest``.
    """
    import tomllib

    try:
        data = tomllib.loads((_repo_root() / "pyproject.toml").read_text())
        if v := data.get("project", {}).get("version"):
            return str(v)
    except OSError, tomllib.TOMLDecodeError, click.ClickException:
        pass
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("autosre")
    except PackageNotFoundError:
        return "latest"


def _ref(name: str, tag: str) -> str:
    return f"{REGISTRY}/{name}:{tag}"


def _ensure_builder() -> None:
    """Require rootless buildah on PATH, without a daemon, sudo, or unmask -
    buildah builds straight from the user's containers storage. This replaces
    the old ``_ensure_docker`` dockerd-on-demand dance (the k3s-only box runs
    no docker)."""
    if shutil.which("buildah") is None:
        raise click.ClickException(
            "buildah not found on PATH - the build path is daemonless rootless "
            "buildah (no docker on this k3s/containerd box). Install buildah."
        )


def _selected(only: tuple[str, ...]) -> list[str]:
    if not only:
        return list(_IMAGES)
    unknown = [n for n in only if n not in _IMAGES]
    if unknown:
        raise click.ClickException(
            f"unknown image(s): {', '.join(unknown)}; known: {', '.join(_IMAGES)}"
        )
    return list(only)


def _archive_dir() -> Path:
    """Roomy directory for the transient docker-archive tarball.

    Never ``/tmp`` (often a small tmpfs; the ML images are tens of GB). Prefer an
    operator override, then ``/data/tmp`` on the big appliance disk, else the
    system temp dir. The caller does a free-space preflight on whatever this picks.
    """
    override = os.environ.get("AUTOSRE_IMAGE_ARCHIVE_DIR")
    if override:
        d = Path(override)
        d.mkdir(parents=True, exist_ok=True)
        return d
    data = Path("/data")
    if data.is_dir() and os.access(data, os.W_OK):
        d = data / "tmp"
        with contextlib.suppress(OSError):
            d.mkdir(parents=True, exist_ok=True)
            if os.access(d, os.W_OK):
                return d
    return Path(tempfile.gettempdir())


_SIZE_UNITS = {
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "TB": 10**12,
    "KIB": 1024,
    "MIB": 1024**2,
    "GIB": 1024**3,
    "TIB": 1024**4,
}


def _parse_size(raw: object) -> int | None:
    """buildah's `size` is version-dependent: a raw byte int on some builds, a human
    string like '2.14 GB' on buildah 1.33. Handle both; None on anything unparseable
    so the caller falls back to the conservative _MIN_FREE_BYTES."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return int(raw)
    if isinstance(raw, str):
        parts = raw.split()
        with contextlib.suppress(ValueError, KeyError, IndexError):
            if len(parts) == 2:
                return int(float(parts[0]) * _SIZE_UNITS[parts[1].upper()])
            return int(parts[0])
    return None


def _image_size_bytes(ref: str) -> int | None:
    """Best-effort built-image size (bytes) for the free-space preflight."""
    r = subprocess.run(["buildah", "images", "--json", ref], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    with contextlib.suppress(json.JSONDecodeError, KeyError, IndexError, TypeError):
        entry = json.loads(r.stdout)[0]
        return _parse_size(entry.get("size"))
    return None


def _preflight_space(archive_dir: Path, ref: str) -> None:
    size = _image_size_bytes(ref)
    need = int(size * 1.5) + 2 * 1024**3 if size else _MIN_FREE_BYTES
    free = shutil.disk_usage(archive_dir).free
    if free < need:
        raise click.ClickException(
            f"insufficient space in {archive_dir} for {ref}: "
            f"need ~{need // 1024**3} GiB, have {free // 1024**3} GiB "
            "(set AUTOSRE_IMAGE_ARCHIVE_DIR to a roomier path)"
        )


def _load_one(ref: str, name: str, tag: str) -> None:
    """buildah push -> docker-archive -> ``sudo k3s ctr images import``.

    The archive is written under a predictable name and removed in a ``finally``
    on success OR failure, so a failed import never leaves a multi-GB tar behind
    (which would recreate the disk-pressure problem this whole change avoids).
    """
    archive_dir = _archive_dir()
    _preflight_space(archive_dir, ref)
    archive = archive_dir / f"{name}-{tag}.tar"
    try:
        push = subprocess.run(["buildah", "push", ref, f"docker-archive:{archive}:{ref}"])
        if push.returncode != 0:
            raise click.ClickException(f"buildah push to archive failed for {ref} (built it yet?)")
        imp = subprocess.run(["sudo", "k3s", "ctr", "images", "import", str(archive)])
        if imp.returncode != 0:
            raise click.ClickException(f"k3s ctr images import failed for {ref}")
    finally:
        with contextlib.suppress(OSError):
            archive.unlink()


def _buildah_login_if_token() -> None:
    """Log in to ghcr.io with GH_TOKEN over stdin (no shell, never on a command
    line). No-op if the token is absent - buildah then uses any existing auth."""
    token = (os.environ.get("GH_TOKEN") or "").strip()
    if not token:
        return
    r = subprocess.run(
        ["buildah", "login", "ghcr.io", "-u", _GHCR_USER, "--password-stdin"],
        input=token,
        text=True,
        capture_output=True,
    )
    if r.returncode != 0:
        # stderr only - never echo the token; it was passed via stdin.
        raise click.ClickException(f"buildah login ghcr.io failed: {r.stderr.strip()[:200]}")


@click.group()
def images() -> None:
    """Build / load / publish the autosre proxy container images (rootless buildah)."""


@images.command()
@click.option("--tag", default=None, help="Image tag (default: the package version).")
@click.option("--image", "only", multiple=True, help="Build only these (default: all).")
def build(tag: str | None, only: tuple[str, ...]) -> None:
    """Build the proxy images as ghcr.io/sddcinfo/<name>:<tag> with buildah."""
    tag = tag or _default_tag()
    names = _selected(only)  # validate selection before touching the builder
    _ensure_builder()
    root = _repo_root()
    for name in names:
        dockerfile = root / _IMAGES[name]
        ref = _ref(name, tag)
        click.echo(f"==> building {ref}  (-f {dockerfile}, context: {root})")
        r = subprocess.run(
            ["buildah", "bud", "--isolation", "chroot", "-f", str(dockerfile), "-t", ref, str(root)]
        )
        if r.returncode != 0:
            raise click.ClickException(f"buildah build failed for {ref}")
    click.secho(f"built {len(names)} image(s) at tag {tag}", fg="green")


@images.command()
@click.option("--tag", default=None, help="Image tag (default: the package version).")
@click.option("--image", "only", multiple=True, help="Load only these (default: all).")
def load(tag: str | None, only: tuple[str, ...]) -> None:
    """Load built images into k3s containerd (offline deploy).

    buildah lands images in the user's rootless containers storage; k3s uses its
    own embedded containerd, so each image is exported to a docker-archive and
    `sudo k3s ctr images import`ed (needs sudo - a deploy step, not a runtime).
    """
    tag = tag or _default_tag()
    _ensure_builder()
    names = _selected(only)
    for name in names:
        ref = _ref(name, tag)
        click.echo(f"==> loading {ref} into k3s containerd")
        _load_one(ref, name, tag)
    click.secho("loaded into k3s containerd", fg="green")


@images.command()
@click.option("--tag", default=None, help="Image tag (default: the package version).")
@click.option("--image", "only", multiple=True, help="Push only these (default: all).")
def push(tag: str | None, only: tuple[str, ...]) -> None:
    """Publish images to ghcr.io/sddcinfo with buildah.

    Auth: set GH_TOKEN (a token carrying `write:packages`); this logs in over
    stdin automatically. Otherwise any existing `buildah login` auth is used.
    """
    tag = tag or _default_tag()
    if tag == "latest":
        raise click.ClickException(
            "refusing to push the moving tag 'latest' - pass --tag <version> "
            "(images must be published at an immutable version tag)"
        )
    _ensure_builder()
    names = _selected(only)
    _buildah_login_if_token()
    for name in names:
        ref = _ref(name, tag)
        click.echo(f"==> pushing {ref}")
        r = subprocess.run(["buildah", "push", ref])
        if r.returncode != 0:
            raise click.ClickException(f"buildah push failed for {ref} (logged in to ghcr.io?)")
    click.secho(f"published {len(names)} image(s) to {REGISTRY}", fg="green")
