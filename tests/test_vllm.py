"""Tests for the vLLM-in-k3s backend client.

k3s-only: the backend resolves URLs, checks health, and discovers the proxy's
model label - it does not start/stop containers. The recipe<->live-cmdline
parity helpers (used by the drift gate) and the runtime-env builder are pure and
tested here too.
"""

from unittest.mock import MagicMock, patch

from autosre.backends import vllm_serve
from autosre.backends.vllm import VllmBackend
from autosre.config import K3S_PROXY_URL, K3S_VLLM_URL


class TestVllmBackendBasics:
    def test_name(self) -> None:
        assert VllmBackend().name == "vllm"

    def test_api_port(self) -> None:
        assert VllmBackend().api_port == 8010

    def test_default_model(self) -> None:
        assert VllmBackend().default_model == "qwen3.6-nvfp4"

    def test_models_defined(self) -> None:
        assert "qwen3.6-fp8" in VllmBackend().models

    def test_model_ids_are_hf_paths(self) -> None:
        for model_id in VllmBackend().models.values():
            assert "/" in model_id

    def test_api_url_is_pinned_clusterip(self) -> None:
        assert VllmBackend().get_api_url() == K3S_VLLM_URL


class TestVllmClaudeEnv:
    def test_env_keys(self) -> None:
        env = VllmBackend().get_claude_env()
        assert set(env) == {
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_AUTH_TOKEN",
            "CLAUDE_CODE_ATTRIBUTION_HEADER",
        }

    def test_base_url_uses_proxy_clusterip(self) -> None:
        assert VllmBackend().get_claude_env()["ANTHROPIC_BASE_URL"] == K3S_PROXY_URL

    def test_auth_token(self) -> None:
        assert VllmBackend().get_claude_env()["ANTHROPIC_AUTH_TOKEN"] == "vllm"


class TestVllmHealth:
    @patch("autosre.backends.vllm.httpx.Client")
    def test_is_healthy_true(self, mock_client_cls: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.get.return_value = mock_resp
        mock_client_cls.return_value = mock_client

        assert VllmBackend().is_healthy() is True

    @patch("autosre.backends.vllm.httpx.Client")
    def test_is_healthy_false(self, mock_client_cls: MagicMock) -> None:
        mock_client_cls.side_effect = Exception("connection refused")
        assert VllmBackend().is_healthy() is False


class TestRecipeParityCheck:
    """Boot-time recipe-parity helper: surfaces drift between the recipe yaml
    and the live ``vllm serve ...`` cmdline. Each test crafts a fake ``ps``
    output via monkeypatch to stay hermetic - no real vllm process required."""

    @staticmethod
    def _patch_ps_output(monkeypatch, output: str) -> None:
        import subprocess as _subprocess
        from unittest.mock import MagicMock

        def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
            res = MagicMock()
            res.stdout = output
            res.returncode = 0
            return res

        monkeypatch.setattr(_subprocess, "run", fake_run)

    def test_no_mismatch_when_aligned(self, monkeypatch) -> None:
        recipe = {
            "model_id": "Qwen/Qwen3.6-35B-A3B-FP8",
            "max_model_len": 262144,
            "gpu_memory_utilization": 0.70,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 4096,
            "quantization": "fp8",
            "attention_backend": "flashinfer",
            "extra_args": ["--enable-prefix-caching", "--enable-chunked-prefill"],
        }
        ps_output = (
            "/usr/bin/python3 /usr/local/bin/vllm serve Qwen/Qwen3.6-35B-A3B-FP8 "
            "--max-model-len=262144 --gpu-memory-utilization=0.70 --max-num-seqs=8 "
            "--max-num-batched-tokens=4096 --quantization=fp8 "
            "--attention-backend=flashinfer --port=8010 "
            "--enable-prefix-caching --enable-chunked-prefill\n"
        )
        self._patch_ps_output(monkeypatch, ps_output)

        mismatches = VllmBackend.assert_running_vllm_matches_recipe(recipe, api_port=8010)
        assert mismatches == [], f"unexpected mismatches: {mismatches}"

    def test_detects_missing_attention_backend(self, monkeypatch) -> None:
        recipe = {
            "model_id": "Qwen/Qwen3.6-35B-A3B-FP8",
            "attention_backend": "flashinfer",
            "extra_args": [],
        }
        ps_output = (
            "/usr/bin/python3 /usr/local/bin/vllm serve Qwen/Qwen3.6-35B-A3B-FP8 --port=8010\n"
        )
        self._patch_ps_output(monkeypatch, ps_output)

        mismatches = VllmBackend.assert_running_vllm_matches_recipe(recipe, api_port=8010)
        assert any("attention-backend" in m and "flashinfer" in m for m in mismatches), mismatches

    def test_detects_value_drift(self, monkeypatch) -> None:
        recipe = {
            "model_id": "Qwen/Qwen3.6-35B-A3B-FP8",
            "max_model_len": 262144,
            "extra_args": [],
        }
        ps_output = (
            "/usr/bin/python3 /usr/local/bin/vllm serve Qwen/Qwen3.6-35B-A3B-FP8 "
            "--max-model-len=131072 --port=8010\n"
        )
        self._patch_ps_output(monkeypatch, ps_output)

        mismatches = VllmBackend.assert_running_vllm_matches_recipe(recipe, api_port=8010)
        assert any("max-model-len" in m and "131072" in m and "262144" in m for m in mismatches), (
            mismatches
        )

    def test_detects_missing_extra_arg(self, monkeypatch) -> None:
        recipe = {
            "model_id": "Qwen/Qwen3.6-35B-A3B-FP8",
            "extra_args": ["--enable-prefix-caching", "--enable-chunked-prefill"],
        }
        ps_output = (
            "/usr/bin/python3 /usr/local/bin/vllm serve Qwen/Qwen3.6-35B-A3B-FP8 "
            "--port=8010 --enable-prefix-caching\n"
        )
        self._patch_ps_output(monkeypatch, ps_output)

        mismatches = VllmBackend.assert_running_vllm_matches_recipe(recipe, api_port=8010)
        assert any(
            "missing live extra_arg" in m and "enable-chunked-prefill" in m for m in mismatches
        ), mismatches

    def test_returns_empty_when_no_live_process(self, monkeypatch) -> None:
        recipe = {"model_id": "Qwen/Qwen3.6-35B-A3B-FP8", "extra_args": []}
        self._patch_ps_output(monkeypatch, "/usr/bin/some-other-process\n")

        mismatches = VllmBackend.assert_running_vllm_matches_recipe(recipe, api_port=8010)
        assert mismatches == []

    def test_warn_helper_emits_warning_per_mismatch(self, monkeypatch, caplog) -> None:
        import logging as _logging

        recipe = {
            "model_id": "Qwen/Qwen3.6-35B-A3B-FP8",
            "attention_backend": "flashinfer",
            "extra_args": [],
        }
        ps_output = (
            "/usr/bin/python3 /usr/local/bin/vllm serve Qwen/Qwen3.6-35B-A3B-FP8 --port=8010\n"
        )
        self._patch_ps_output(monkeypatch, ps_output)

        import autosre.backends.vllm as vllm_module

        with caplog.at_level(_logging.WARNING, logger=vllm_module.logger.name):
            VllmBackend.warn_on_recipe_drift(recipe, api_port=8010)

        warns = [r for r in caplog.records if "autosre recipe drift" in r.message]
        assert len(warns) >= 1, [r.message for r in caplog.records]

    def test_remote_head_node_probes_via_ssh_not_local_ps(self, monkeypatch) -> None:
        from unittest.mock import MagicMock

        from autosre.infra.types import GB10Node, NodeRole

        recipe = {
            "model_id": "Qwen/Qwen3.6-35B-A3B-FP8",
            "attention_backend": "flashinfer",
            "extra_args": [],
        }
        head = GB10Node(hostname="gb10-1", ip="192.168.1.101", role=NodeRole.HEAD)
        remote_ps = (
            "/usr/bin/python3 /usr/local/bin/vllm serve Qwen/Qwen3.6-35B-A3B-FP8 --port=8010\n"
        )

        ran_via_ssh = MagicMock()

        def fake_run(self, cmd, timeout=30, check=True):  # type: ignore[no-untyped-def]
            ran_via_ssh(cmd)
            res = MagicMock()
            res.stdout = remote_ps
            res.returncode = 0
            return res

        import autosre.infra.ssh as ssh_module

        monkeypatch.setattr(ssh_module.SSHRunner, "run", fake_run)
        import subprocess as _subprocess

        def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("local ps must not run on the remote head_node path")

        monkeypatch.setattr(_subprocess, "run", boom)

        mismatches = VllmBackend.assert_running_vllm_matches_recipe(
            recipe, api_port=8010, head_node=head
        )
        ran_via_ssh.assert_called_once()
        assert ran_via_ssh.call_args[0][0] == ["ps", "-eo", "cmd"]
        assert any("attention-backend" in m and "flashinfer" in m for m in mismatches), mismatches

    def test_remote_ps_failure_surfaces_clear_note(self, monkeypatch) -> None:
        from unittest.mock import MagicMock

        from autosre.infra.types import GB10Node

        recipe = {"model_id": "Qwen/Qwen3.6-35B-A3B-FP8", "extra_args": []}
        head = GB10Node(hostname="gb10-1", ip="192.168.1.101")

        def fake_run(self, cmd, timeout=30, check=True):  # type: ignore[no-untyped-def]
            res = MagicMock()
            res.returncode = 255
            res.stdout = ""
            return res

        import autosre.infra.ssh as ssh_module

        monkeypatch.setattr(ssh_module.SSHRunner, "run", fake_run)
        mismatches = VllmBackend.assert_running_vllm_matches_recipe(
            recipe, api_port=8010, head_node=head
        )
        assert len(mismatches) == 1
        assert "192.168.1.101" in mismatches[0]


class TestBuildRuntimeEnv:
    """``vllm_serve.build_runtime_env`` is the single source of truth for the env
    vars the chart passes to the vLLM container; the recipe-parity gate checks
    the live pod against it."""

    def test_default_env_includes_offline_and_cache(self) -> None:
        env = vllm_serve.build_runtime_env({})
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["TRANSFORMERS_OFFLINE"] == "1"
        assert env["HF_HUB_CACHE"] == "/data/huggingface/hub"
        assert env["NVIDIA_DISABLE_REQUIRE"] == "1"

    def test_recipe_env_overrides_defaults(self) -> None:
        env = vllm_serve.build_runtime_env({"env": {"HF_HUB_OFFLINE": "0", "VLLM_FOO": "bar"}})
        assert env["HF_HUB_OFFLINE"] == "0"
        assert env["VLLM_FOO"] == "bar"
        assert env["HF_HUB_CACHE"] == "/data/huggingface/hub"

    def test_hf_token_picked_up_from_environ(self, monkeypatch) -> None:
        monkeypatch.setenv("HF_TOKEN", "hf_test_token_12345")
        env = vllm_serve.build_runtime_env({})
        assert env["HF_TOKEN"] == "hf_test_token_12345"

    def test_hf_token_absent_when_not_in_environ(self, monkeypatch) -> None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        env = vllm_serve.build_runtime_env({})
        assert "HF_TOKEN" not in env

    def test_recipe_cublas_hardening_passes_through(self) -> None:
        recipe_env = {
            "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "VLLM_MARLIN_USE_ATOMIC_ADD": "1",
        }
        env = vllm_serve.build_runtime_env({"env": recipe_env})
        for key, val in recipe_env.items():
            assert env[key] == val, f"missing/wrong {key}: {env.get(key)!r}"
