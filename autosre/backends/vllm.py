"""vLLM backend: a thin client for the vLLM pod running in k3s.

The stack is k3s-only. vLLM runs as the ``autosre-vllm-local`` Deployment and
is reached at the pinned ClusterIP (``config.get_vllm_url()``); Claude Code talks
to the ``autosre-proxy`` pod (``config.get_proxy_url()``), which translates the
Anthropic Messages API to vLLM's OpenAI Chat Completions. This class only
resolves URLs, checks health, and discovers the proxy's model label - it does
not start or stop anything (deploy with ``autosre k3s up``, scale with
``autosre start`` / ``autosre stop``).
"""

from __future__ import annotations

import logging
import os
from typing import Any, ClassVar

import httpx

from autosre.config import get_codex_url, get_proxy_url, get_vllm_url

from . import vllm_serve
from .base import Backend

logger = logging.getLogger(__name__)


class VllmBackend(Backend):
    """vLLM-in-k3s client (URL + health + model-label discovery)."""

    name: ClassVar[str] = "vllm"
    description: ClassVar[str] = "vLLM on GB10 (k3s pod, NVFP4)"
    api_port: ClassVar[int] = 8010
    proxy_port: ClassVar[int] = 8011  # Anthropic API proxy port (for Claude Code)
    codex_proxy_port: ClassVar[int] = 8012  # OpenAI Responses-API proxy port (for Codex CLI)

    # Single canonical recipe served by the k3s pod (see helm/autosre/values.yaml,
    # the runtime source of truth). The multimodal recipe is selected by editing
    # helm values + `autosre k3s up`, not a live model swap.
    models: ClassVar[dict[str, str]] = {
        "qwen3.6-nvfp4": "nvidia/Qwen3.6-35B-A3B-NVFP4",
        "qwen3.6-fp8": "Qwen/Qwen3.6-35B-A3B-FP8",
        "qwen3-vl-32b-fp8": "Qwen/Qwen3-VL-32B-Instruct-FP8",
    }
    default_model: ClassVar[str] = "qwen3.6-nvfp4"

    def get_api_url(self) -> str:
        """Return the vLLM pod URL (pinned ClusterIP)."""
        return get_vllm_url()

    def check_requirements(self) -> tuple[bool, list[str]]:
        """k3s-only: the requirement is a reachable vLLM pod."""
        if self.is_healthy():
            return True, []
        return False, [
            "vLLM pod not reachable. Deploy with 'autosre k3s up', then 'autosre start'."
        ]

    def setup(self, force: bool = False, **_kwargs: object) -> bool:  # noqa: ARG002
        """No host setup in k3s mode; the stack is deployed via helm."""
        import click

        click.echo("k3s-only: deploy the stack with 'autosre k3s up', then 'autosre start'.")
        return True

    def status(self) -> dict[str, object]:
        """Report vLLM status by probing the pinned ClusterIP endpoints."""
        api_url = get_vllm_url()
        result: dict[str, object] = {
            "backend": self.name,
            "api_url": api_url,
            "api_port": self.api_port,
            "head_ip": "k3s",
            "nodes": 1,
        }
        try:
            resp = httpx.get(f"{api_url}/v1/models", timeout=3)
            result["server_running"] = resp.status_code == 200
            if resp.status_code == 200:
                models = resp.json().get("data", [])
                result["model"] = models[0]["id"] if models else "unknown"
        except Exception:
            result["server_running"] = False
        result["containers"] = "k3s pod"
        return result

    def get_claude_env(self) -> dict[str, str]:
        """Env for Claude Code: point at the Anthropic proxy pod, not vLLM directly."""
        return {
            "ANTHROPIC_BASE_URL": get_proxy_url(),
            "ANTHROPIC_AUTH_TOKEN": "vllm",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        }

    def get_claude_model_arg(self, model: str) -> str:  # noqa: ARG002 - label is proxy-discovered
        """Return the Claude-Code-recognized label the proxy advertises.

        Claude Code validates ``--model`` against its built-in registry, so the
        raw recipe key (e.g. ``qwen3.6-fp8``) is rejected. The proxy advertises a
        ``claude-*`` id that passes validation; actual inference always routes to
        ANTHROPIC_BASE_URL (= the proxy pod) so every token stays on the box.

        Resolution order:
          1. ``AUTOSRE_CLAUDE_LABEL`` env var (operator override)
          2. Proxy ``/v1/models`` first ``id`` if it looks like ``claude-…``
          3. RuntimeError - proxy is unreachable; never fall back to a cloud model.
        """
        label = os.environ.get("AUTOSRE_CLAUDE_LABEL")
        if label:
            return label

        try:
            with httpx.Client(timeout=2) as client:
                r = client.get(f"{get_proxy_url()}/v1/models")
                if r.status_code == 200:
                    data = r.json().get("data") or []
                    if data:
                        advertised = str(data[0].get("id") or "")
                        if advertised.startswith("claude-"):
                            return advertised
        except Exception:
            pass

        raise RuntimeError(
            "autosre proxy is unreachable - cannot determine Claude model label. "
            "Ensure the autosre proxy pod is running (autosre k3s up) before invoking "
            "`autosre claude`."
        )

    def is_healthy(self) -> bool:
        """Healthy when the proxy reports its vLLM backend is up.

        The proxy pod answers /health even when vLLM is scaled to 0 (it reports
        ``backend: loading|error`` then), so a bare 200 is not enough: a healthy
        proxy with a down backend must read as down. We require ``backend == ok``
        (older proxies without the field are treated as healthy on 200), and
        fall back to a direct vLLM probe otherwise.
        """
        try:
            with httpx.Client(timeout=5) as client:
                resp = client.get(f"{get_proxy_url()}/health")
                if resp.status_code == 200:
                    backend = str(resp.json().get("backend", "")).lower()
                    if backend in ("", "ok"):
                        return True
        except Exception:
            pass
        try:
            with httpx.Client(timeout=5) as client:
                resp = client.get(f"{get_vllm_url()}/health")
                return resp.status_code == 200
        except Exception:
            return False

    def get_codex_proxy_port(self) -> int:
        """Return the configured Codex (Responses-API) proxy port."""
        return self.codex_proxy_port

    def get_codex_env(self) -> dict[str, str]:
        """Env that points Codex at the Responses proxy pod (pinned ClusterIP)."""
        return {
            "AUTOSRE_CODEX_BASE_URL": f"{get_codex_url()}/v1",
            "OPENAI_API_KEY": "local-vllm",
        }

    # ── Recipe ↔ live-pod parity (used by the drift test / CI) ──────────────

    @staticmethod
    def assert_running_vllm_matches_recipe(
        recipe: dict[str, Any],
        api_port: int = 8010,
        head_node: Any = None,
    ) -> list[str]:
        """Compare the live ``vllm serve`` cmdline to what the recipe would
        generate. Returns human-readable mismatch descriptions (empty if
        aligned). Delegates to ``vllm_serve.assert_running_vllm_matches_recipe``."""
        return vllm_serve.assert_running_vllm_matches_recipe(
            recipe, api_port=api_port, head_node=head_node
        )

    @staticmethod
    def warn_on_recipe_drift(
        recipe: dict[str, Any], api_port: int = 8010, head_node: Any = None
    ) -> None:
        """Emit a WARNING per recipe ↔ live-cmdline mismatch. Never raises."""
        try:
            mismatches = VllmBackend.assert_running_vllm_matches_recipe(
                recipe, api_port=api_port, head_node=head_node
            )
        except Exception as exc:
            logger.warning("autosre recipe-parity check raised %s: %s", type(exc).__name__, exc)
            return
        for m in mismatches:
            logger.warning("autosre recipe drift: %s", m)
