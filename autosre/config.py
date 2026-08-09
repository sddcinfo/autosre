"""autosre runtime URL configuration: statically pinned k3s ClusterIPs.

In host/docker mode all URLs default to localhost. In k3s mode the getters
return the K3S_* constants below: the ClusterIPs are pinned in the helm
charts (helm/autosre/values.yaml here, the meeting-scribe chart for the
cross-namespace backends), so there is no kubectl resolution, no cache, and
nothing to go stale across helm reinstall / redeploy.

Static IP registry (appliance-wide contract, mirrored by the charts):

    meeting-scribe-pyannote   10.96.0.21:8001
    meeting-scribe-tts        10.96.0.22:8002
    meeting-scribe-vllm-asr   10.96.0.23:8003
    meeting-scribe-tts-trial  10.96.0.29:8012
    autosre-vllm-local        10.96.0.30:8010
    autosre-proxy             10.96.0.31:8011
    autosre-codex-proxy       10.96.0.32:8012
    autosre-browser           10.96.0.33:3010
    autosre-dropbox           10.96.0.34:8443

Why static pins are safe: the k3s service-cidr is 10.96.0.0/12 and these pins
sit in the KEP-3070 lower band (10.96.0.0/24), which the allocator prefers
NOT to use for dynamic assignment (it allocates upper-band-first). Collision
risk with dynamically allocated ClusterIPs is therefore low, though not a
hard guarantee. 10.96.0.1 is the kubernetes apiserver VIP and 10.96.0.10 is
kube-dns; the registry avoids both.

``config_dir() / "k3s.yaml"`` carries only ``managed_by: k3s``. Stale URL
keys left behind by older releases are simply ignored.

Usage::

    from autosre.config import get_vllm_url, get_proxy_url, get_codex_url

    vllm_url = get_vllm_url()   # "http://10.96.0.30:8010" in k3s, "http://localhost:8010" otherwise
    proxy_url = get_proxy_url() # "http://10.96.0.31:8011" in k3s, "http://localhost:8011" otherwise
    codex_url = get_codex_url() # "http://10.96.0.32:8012" in k3s, "http://localhost:8012" otherwise
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

_DEFAULT_VLLM_PORT = 8010
_DEFAULT_PROXY_PORT = 8011
_DEFAULT_CODEX_PORT = 8012
# meeting-scribe backends (cross-namespace, pinned in the meeting-scribe chart).
_DEFAULT_ASR_PORT = 8003
_DEFAULT_TTS_PORT = 8002
_DEFAULT_DIARIZE_PORT = 8001

# Pinned ClusterIP endpoints (see the registry in the module docstring).
K3S_VLLM_URL = "http://10.96.0.30:8010"
K3S_PROXY_URL = "http://10.96.0.31:8011"
K3S_CODEX_URL = "http://10.96.0.32:8012"
K3S_BROWSER_URL = "http://10.96.0.33:3010"
# Cross-namespace meeting-scribe backends used by bench/demo and the TUI.
K3S_ASR_URL = "http://10.96.0.23:8003"
K3S_TTS_URL = "http://10.96.0.22:8002"
K3S_DIARIZE_URL = "http://10.96.0.21:8001"

_K3S_CONFIG_FILENAME = "k3s.yaml"


def _k3s_config_path() -> Path:
    from autosre.paths import config_dir

    return config_dir() / _K3S_CONFIG_FILENAME


def load_k3s_config() -> dict[str, Any]:
    """Return the k3s config dict, or {} if not in k3s mode."""
    import yaml

    path = _k3s_config_path()
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text()) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_k3s_config(cfg: dict[str, Any]) -> None:
    """Write the k3s config dict atomically."""
    import yaml

    path = _k3s_config_path()
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(cfg, default_flow_style=False))
    tmp.replace(path)


def is_k3s_mode() -> bool:
    """k3s is the only runtime mode. Retained as a True shim for legacy callers."""
    return True


def get_vllm_url(proxy_port: int | None = None) -> str:  # noqa: ARG001 - kept for call-site compatibility
    """Return the vLLM backend URL (pinned ClusterIP)."""
    return K3S_VLLM_URL


def get_proxy_url(proxy_port: int = _DEFAULT_PROXY_PORT) -> str:  # noqa: ARG001 - kept for compatibility
    """Return the Anthropic proxy URL (pinned ClusterIP)."""
    return K3S_PROXY_URL


def get_codex_url(proxy_port: int = _DEFAULT_CODEX_PORT) -> str:  # noqa: ARG001 - kept for compatibility
    """Return the Codex/Responses proxy URL (pinned ClusterIP)."""
    return K3S_CODEX_URL


def get_browser_url() -> str:
    """Return the browserless pod URL (pinned ClusterIP)."""
    return K3S_BROWSER_URL


# ── meeting-scribe backends (cross-namespace) ──────────────────────────
#
# Pinned in the meeting-scribe chart, so the getter always returns the
# registry endpoint even when a backend isn't deployed. A connect to a
# pinned ClusterIP with no Service behind it times out rather than refuses
# (k3s installs no DNAT rule for an absent Service); callers already use
# short timeouts and treat the backend as down.


def get_asr_url() -> str | None:
    """ASR backend URL (pinned ClusterIP)."""
    return K3S_ASR_URL


def get_tts_url() -> str | None:
    """TTS backend URL (pinned ClusterIP)."""
    return K3S_TTS_URL


def get_diarize_url() -> str | None:
    """Diarize backend URL (pinned ClusterIP)."""
    return K3S_DIARIZE_URL
