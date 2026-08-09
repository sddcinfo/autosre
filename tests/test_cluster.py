"""Tests for autosre.cluster module."""

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from autosre.backends.vllm_config import VllmConfig
from autosre.cluster.manager import K3S_VERSION, ClusterManager
from autosre.cluster.status import ClusterStatus, NodeStatus
from autosre.infra.types import GB10Node, NodeRole

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def config(tmp_path: Path) -> VllmConfig:
    c = VllmConfig(
        nodes=[
            GB10Node(hostname="gb10-1", ip="192.168.1.101", role=NodeRole.HEAD),
            GB10Node(hostname="gb10-2", ip="192.168.1.102", role=NodeRole.WORKER),
        ],
    )
    c.save(tmp_path / "vllm.yaml")
    return c


@pytest.fixture
def manager(config: VllmConfig) -> ClusterManager:
    return ClusterManager(config)


class TestClusterStatus:
    def test_node_status_defaults(self) -> None:
        ns = NodeStatus(hostname="gb10-1", ip="192.168.1.101", ready=True)
        assert ns.ready is True
        assert ns.roles == []
        assert ns.k3s_version is None
        assert ns.gpu_detected is False

    def test_cluster_status_defaults(self) -> None:
        cs = ClusterStatus(cluster_ready=False, k3s_server_running=False)
        assert cs.nodes == []
        assert cs.gpu_operator_ready is False
        assert cs.error is None


class TestClusterManagerInit:
    def test_stores_config(self, manager: ClusterManager) -> None:
        assert manager.config.head_node.ip == "192.168.1.101"


class TestInstallK3sServer:
    @patch("autosre.cluster.manager.SSHRunner")
    def test_install_success(self, mock_ssh_cls: MagicMock, config: VllmConfig) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        assert mgr.install_k3s_server() is True

        # Verify the staged-verify-skip install: the binary is fetched resumably
        # and sha256-checked, then the installer runs with SKIP_DOWNLOAD (never a
        # `curl get.k3s.io | sh` that re-downloads the binary from byte 0).
        call_args = mock_runner.run.call_args[0][0]
        script = call_args[-1]  # the bash -c script body
        assert "get.k3s.io" in script
        assert "--docker" in script
        assert "INSTALL_K3S_SKIP_DOWNLOAD=true" in script
        assert "sha256sum -c" in script
        assert "--retry-all-errors" in script
        # not the old `curl get.k3s.io | INSTALL_K3S_... sh -` pipe-to-shell form
        assert "| INSTALL_K3S" not in script
        assert "sh -" not in script

    @patch("autosre.cluster.manager.SSHRunner")
    def test_install_failure(self, mock_ssh_cls: MagicMock, config: VllmConfig) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "install error"
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        assert mgr.install_k3s_server() is False


class TestGetJoinToken:
    @patch("autosre.cluster.manager.SSHRunner")
    def test_get_token(self, mock_ssh_cls: MagicMock, config: VllmConfig) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "K10abc123token456::server:xyz"
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        token = mgr.get_join_token()
        assert token == "K10abc123token456::server:xyz"

    @patch("autosre.cluster.manager.SSHRunner")
    def test_token_read_goes_through_sudo(
        self, mock_ssh_cls: MagicMock, config: VllmConfig
    ) -> None:
        """node-token is 0600 root-owned: a non-root ssh_user can only read
        it via sudo (same NOPASSWD assumption as the install script)."""
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "tok"
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        mgr.get_join_token()

        cmd = mock_runner.run.call_args[0][0]
        assert cmd[:2] == ["sudo", "cat"]
        assert cmd[-1] == "/var/lib/rancher/k3s/server/node-token"

    @patch("autosre.cluster.manager.SSHRunner")
    def test_token_read_failure_returns_none(
        self, mock_ssh_cls: MagicMock, config: VllmConfig
    ) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        assert mgr.get_join_token() is None


class TestTeardown:
    @patch("autosre.cluster.manager.SSHRunner")
    def test_teardown(self, mock_ssh_cls: MagicMock, config: VllmConfig) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        assert mgr.teardown() is True

        # Should run uninstall on both nodes
        assert mock_runner.run.call_count >= 2


class TestValidateNccl:
    @patch("autosre.cluster.manager.SSHRunner")
    def test_nccl_success(self, mock_ssh_cls: MagicMock, config: VllmConfig) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "# Out of bounds values: ...\nAvg bus bandwidth: 12.5 GB/s"
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        assert mgr.validate_nccl() is True

    @patch("autosre.cluster.manager.SSHRunner")
    def test_nccl_failure(self, mock_ssh_cls: MagicMock, config: VllmConfig) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "nccl error"
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        assert mgr.validate_nccl() is False


class TestValidateRdma:
    @patch("autosre.cluster.manager.SSHRunner")
    def test_rdma_available(self, mock_ssh_cls: MagicMock, config: VllmConfig) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "link mlx5_0/1 state ACTIVE\nlink mlx5_1/1 state ACTIVE"
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        assert mgr.validate_rdma() is True


class TestStatusReadyParsing:
    """`kubectl get nodes` STATUS parsing: "Ready" is a substring of
    "NotReady", so the parser must compare the first comma-separated
    status token exactly, never substring-match."""

    @staticmethod
    def _status_with_nodes(config: VllmConfig, nodes_stdout: str) -> ClusterStatus:
        mock_runner = MagicMock()

        def fake_run(cmd: list, **_kwargs: object) -> MagicMock:
            result = MagicMock()
            result.returncode = 0
            result.stdout = nodes_stdout if "nodes" in cmd else "Running"
            return result

        mock_runner.run.side_effect = fake_run
        mgr = ClusterManager(config)
        mgr._head_ssh = mock_runner
        return mgr.status()

    def test_notready_node_makes_all_ready_false(self, config: VllmConfig) -> None:
        out = (
            "gb10-1   Ready      control-plane,master   5d   v1.31.0+k3s1   192.168.1.101\n"
            "gb10-2   NotReady   <none>                 5d   v1.31.0+k3s1   192.168.1.102\n"
        )
        status = self._status_with_nodes(config, out)
        assert [n.ready for n in status.nodes] == [True, False]
        assert status.cluster_ready is False

    def test_scheduling_disabled_node_stays_ready(self, config: VllmConfig) -> None:
        out = (
            "gb10-1   Ready,SchedulingDisabled   control-plane   5d   v1.31.0+k3s1   "
            "192.168.1.101\n"
        )
        status = self._status_with_nodes(config, out)
        assert status.nodes[0].ready is True
        assert status.cluster_ready is True


class TestConstants:
    def test_k3s_version(self) -> None:
        assert K3S_VERSION.startswith("v1.")
