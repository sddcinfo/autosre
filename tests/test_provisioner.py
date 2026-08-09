"""Tests for autosre.provision.provisioner module."""

from unittest.mock import MagicMock, patch

import pytest

from autosre.infra.types import GB10Node, NodeRole
from autosre.provision.provisioner import DATA_DIRS, DATA_MOUNT, Provisioner


@pytest.fixture
def node() -> GB10Node:
    return GB10Node(hostname="gb10-1", ip="192.168.1.101", role=NodeRole.HEAD)


@pytest.fixture
def nonroot_node() -> GB10Node:
    return GB10Node(hostname="gb10-1", ip="192.168.1.101", role=NodeRole.HEAD, ssh_user="ops")


def _result(rc: int = 0, stdout: str = "", stderr: str = "") -> MagicMock:
    result = MagicMock()
    result.returncode = rc
    result.stdout = stdout
    result.stderr = stderr
    return result


def _calls(mock_runner: MagicMock) -> list[list[str]]:
    return [list(c.args[0]) for c in mock_runner.run.call_args_list]


@pytest.fixture
def provisioner(node: GB10Node) -> Provisioner:
    return Provisioner(node)


class TestProvisionerInit:
    def test_stores_node(self, provisioner: Provisioner) -> None:
        assert provisioner.node.ip == "192.168.1.101"

    def test_stores_hf_token(self, node: GB10Node) -> None:
        p = Provisioner(node, hf_token="hf_test123")
        assert p.hf_token == "hf_test123"


class TestVerifyConnectivity:
    @patch("autosre.provision.provisioner.SSHRunner")
    def test_all_ok(self, mock_ssh_cls: MagicMock, node: GB10Node) -> None:
        mock_runner = MagicMock()
        mock_runner.is_reachable.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "NVIDIA GB10 GPU, 128 GB"
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        assert p.verify_connectivity() is True

    @patch("autosre.provision.provisioner.SSHRunner")
    def test_ssh_unreachable(self, mock_ssh_cls: MagicMock, node: GB10Node) -> None:
        mock_runner = MagicMock()
        mock_runner.is_reachable.return_value = False
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        assert p.verify_connectivity() is False


class TestSetupDataPartition:
    def _mock_runner_with(self, root_source: str) -> MagicMock:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = root_source + "\n"
        mock_runner.run.return_value = mock_result
        return mock_runner

    @patch("autosre.provision.provisioner.SSHRunner")
    def test_already_mounted(self, mock_ssh_cls: MagicMock, node: GB10Node) -> None:
        # Separate-partition layout: root is a different device than
        # DATA_PARTITION, and mountpoint -q returns 0 (already mounted).
        mock_runner = self._mock_runner_with("/dev/nvme1n1p1")
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        assert p.setup_data_partition() is True

        calls = [str(c) for c in mock_runner.run.call_args_list]
        assert any("mkdir" in c for c in calls)

    @patch("autosre.provision.provisioner.SSHRunner")
    def test_data_partition_is_root(
        self,
        mock_ssh_cls: MagicMock,
        node: GB10Node,
    ) -> None:
        """Single-partition installs (GB10 DGX OS default): root == DATA_PARTITION.

        Provisioner must NOT try to mount root over /data - just create
        the directory on the root filesystem.
        """
        from autosre.provision.provisioner import DATA_PARTITION

        mock_runner = self._mock_runner_with(DATA_PARTITION)
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        assert p.setup_data_partition() is True

        # No mount of DATA_PARTITION as a separate device should happen.
        commands = [c.args[0] if c.args else [] for c in mock_runner.run.call_args_list]
        for cmd in commands:
            joined = " ".join(cmd) if isinstance(cmd, list) else str(cmd)
            assert not (joined.startswith("mount ") and DATA_PARTITION in joined), (
                f"single-partition layout should not issue a mount: {joined!r}"
            )


class TestDataPartitionFormatGuard:
    """The blkid filesystem probe must run under sudo and fail CLOSED:
    a probe failure must never fall through to mkfs (regression: an
    unprivileged blkid printed nothing, which looked like "no filesystem"
    and reformatted a populated /data)."""

    @staticmethod
    def _unmounted_runner(probe_rc: int, probe_stdout: str) -> MagicMock:
        """Separate-partition layout, /data not mounted, partition present."""
        runner = MagicMock()

        def fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
            joined = " ".join(cmd)
            if "findmnt" in joined:
                return _result(0, "/dev/nvme1n1p1\n")  # root != DATA_PARTITION
            if "mountpoint" in joined:
                return _result(1)
            if "lsblk" in joined:
                return _result(0, "nvme0n1p3\n")
            if "blkid" in joined:
                return _result(probe_rc, probe_stdout)
            if "grep" in joined:
                return _result(0)  # fstab entry already present
            return _result(0)

        runner.run.side_effect = fake_run
        return runner

    @staticmethod
    def _mkfs_calls(runner: MagicMock) -> list[str]:
        return [" ".join(c) for c in _calls(runner) if "mkfs.ext4" in " ".join(c)]

    def test_probe_failure_aborts_without_mkfs(self, nonroot_node: GB10Node) -> None:
        runner = self._unmounted_runner(probe_rc=1, probe_stdout="")
        p = Provisioner(nonroot_node)
        p.ssh = runner
        assert p.setup_data_partition() is False
        assert self._mkfs_calls(runner) == []

    def test_probe_ok_and_empty_formats(self, node: GB10Node) -> None:
        runner = self._unmounted_runner(probe_rc=0, probe_stdout="")
        p = Provisioner(node)
        p.ssh = runner
        assert p.setup_data_partition() is True
        assert len(self._mkfs_calls(runner)) == 1

    def test_probe_ok_with_ext4_skips_format(self, node: GB10Node) -> None:
        runner = self._unmounted_runner(probe_rc=0, probe_stdout="ext4\n")
        p = Provisioner(node)
        p.ssh = runner
        assert p.setup_data_partition() is True
        assert self._mkfs_calls(runner) == []

    def test_probe_is_sudo_wrapped_for_nonroot(self, nonroot_node: GB10Node) -> None:
        runner = self._unmounted_runner(probe_rc=0, probe_stdout="ext4\n")
        p = Provisioner(nonroot_node)
        p.ssh = runner
        assert p.setup_data_partition() is True
        probe_cmds = [c for c in _calls(runner) if "blkid" in " ".join(c)]
        assert probe_cmds, "blkid probe never ran"
        for cmd in probe_cmds:
            assert cmd[:2] == ["sudo", "-n"], f"blkid probe not sudo-wrapped: {cmd!r}"


class TestSetupHfCache:
    """The HF token must never land in world-readable /etc/profile.d; it
    goes to $HF_HOME/token, created 0600 (umask 077) and overwritten, not
    appended."""

    @staticmethod
    def _runner() -> MagicMock:
        runner = MagicMock()
        runner.run.return_value = _result(1)  # grep: HF_HOME line missing
        return runner

    def test_token_written_0600_to_hf_home(self, node: GB10Node) -> None:
        runner = self._runner()
        p = Provisioner(node, hf_token="hf_secret123")
        p.ssh = runner
        assert p.setup_hf_cache() is True

        joined_calls = [" ".join(c) for c in _calls(runner)]
        token_writes = [c for c in joined_calls if f"{DATA_MOUNT}/huggingface/token" in c]
        assert token_writes, "token file write never ran"
        write_cmd = token_writes[0]
        # 0600 at creation (umask), fresh file (rm -f), overwrite (>) not append.
        assert "umask 077" in write_cmd
        assert "rm -f" in write_cmd
        assert ">>" not in write_cmd

    def test_token_never_appears_in_remote_argv(self, node: GB10Node) -> None:
        """The secret must travel via stdin, never argv: an interpolated token
        is visible in the remote process table (ps / /proc/<pid>/cmdline)."""
        runner = self._runner()
        p = Provisioner(node, hf_token="hf_secret123")
        p.ssh = runner
        assert p.setup_hf_cache() is True

        # The token must not appear in ANY command argv.
        for cmd in _calls(runner):
            assert "hf_secret123" not in " ".join(cmd), f"token leaked to argv: {cmd!r}"
        # ...and it must be fed to the write command via input_text (stdin).
        token_write = next(
            c
            for c in runner.run.call_args_list
            if any(f"{DATA_MOUNT}/huggingface/token" in str(a) for a in c.args[0])
        )
        assert token_write.kwargs.get("input_text") == "hf_secret123\n"

    def test_token_never_written_to_profile_d(self, node: GB10Node) -> None:
        runner = self._runner()
        p = Provisioner(node, hf_token="hf_secret123")
        p.ssh = runner
        assert p.setup_hf_cache() is True

        for cmd in _calls(runner):
            joined = " ".join(cmd)
            if "profile.d" in joined and "sed" not in joined:
                assert "HF_TOKEN" not in joined, f"token leaked to profile.d: {joined!r}"

    def test_old_profile_d_token_export_is_scrubbed(self, node: GB10Node) -> None:
        runner = self._runner()
        p = Provisioner(node, hf_token="hf_secret123")
        p.ssh = runner
        assert p.setup_hf_cache() is True

        scrubs = [c for c in _calls(runner) if "sed" in c and any("HF_TOKEN" in part for part in c)]
        assert scrubs, "stale profile.d HF_TOKEN export not scrubbed"

    def test_nonroot_token_file_chowned_to_ssh_user(self, nonroot_node: GB10Node) -> None:
        runner = self._runner()
        p = Provisioner(nonroot_node, hf_token="hf_secret123")
        p.ssh = runner
        assert p.setup_hf_cache() is True

        chowns = [
            " ".join(c)
            for c in _calls(runner)
            if "chown" in c and f"{DATA_MOUNT}/huggingface/token" in " ".join(c)
        ]
        assert chowns
        assert "ops:ops" in chowns[0]

    def test_no_token_skips_token_write(self, node: GB10Node) -> None:
        runner = self._runner()
        p = Provisioner(node)
        p.ssh = runner
        assert p.setup_hf_cache() is True
        for cmd in _calls(runner):
            assert f"{DATA_MOUNT}/huggingface/token" not in " ".join(cmd)


class TestConfigureFirewall:
    """ufw calls must be sudo-wrapped (unprivileged ufw errors with empty
    stdout, silently no-opping the whole step) and failures must be loud."""

    @staticmethod
    def _runner(status: MagicMock, allow: MagicMock | None = None) -> MagicMock:
        runner = MagicMock()

        def fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
            if "status" in cmd:
                return status
            return allow if allow is not None else _result(0)

        runner.run.side_effect = fake_run
        return runner

    def test_ufw_calls_sudo_wrapped_for_nonroot(self, nonroot_node: GB10Node) -> None:
        runner = self._runner(_result(0, "Status: active\n"))
        p = Provisioner(nonroot_node)
        p.ssh = runner
        assert p.configure_firewall() is True
        ufw_cmds = [c for c in _calls(runner) if "ufw" in c]
        assert ufw_cmds
        for cmd in ufw_cmds:
            assert cmd[:2] == ["sudo", "-n"], f"ufw call not sudo-wrapped: {cmd!r}"

    def test_status_failure_is_loud(self, nonroot_node: GB10Node) -> None:
        runner = self._runner(_result(1, "", "ERROR: You need to be root to run this script\n"))
        p = Provisioner(nonroot_node)
        p.ssh = runner
        assert p.configure_firewall() is False

    def test_ufw_not_installed_is_a_clean_skip(self, node: GB10Node) -> None:
        runner = self._runner(_result(127, "", "bash: ufw: command not found\n"))
        p = Provisioner(node)
        p.ssh = runner
        assert p.configure_firewall() is True
        # No allow rules attempted when ufw isn't there at all.
        assert all("allow" not in c for c in _calls(runner))

    def test_inactive_firewall_skips_allows(self, node: GB10Node) -> None:
        runner = self._runner(_result(0, "Status: inactive\n"))
        p = Provisioner(node)
        p.ssh = runner
        assert p.configure_firewall() is True
        assert all("allow" not in c for c in _calls(runner))

    def test_failed_allow_fails_the_step(self, node: GB10Node) -> None:
        runner = self._runner(
            _result(0, "Status: active\n"),
            allow=_result(1, "", "ERROR: could not insert rule\n"),
        )
        p = Provisioner(node)
        p.ssh = runner
        assert p.configure_firewall() is False


class TestConfigureDocker:
    @patch("autosre.provision.provisioner.SSHRunner")
    def test_already_configured(self, mock_ssh_cls: MagicMock, node: GB10Node) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = '{"default-runtime": "nvidia", "runtimes": {"nvidia": {}}}'
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        assert p.configure_docker() is True


class TestSetupSshKeysReload:
    def test_disabling_password_auth_reloads_sshd(self, node: GB10Node) -> None:
        """sshd holds its config in memory: without a reload, disabling
        password auth in sshd_config does not take effect on the live daemon."""
        runner = MagicMock()
        runner.run.return_value = _result(0)
        p = Provisioner(node)
        p.ssh = runner
        p.setup_ssh_keys()
        joined = [" ".join(c) for c in _calls(runner)]
        assert any("reload" in c and "sshd" in c for c in joined), "sshd was never reloaded"


class TestProvisionerSudoAndPipes:
    def test_usermod_routes_through_sudo_helper_nonroot(self, nonroot_node: GB10Node) -> None:
        runner = MagicMock()
        runner.run.return_value = _result(0, stdout="{}")  # not already configured
        p = Provisioner(nonroot_node)
        p.ssh = runner
        p.configure_docker()
        usermod = next(c for c in _calls(runner) if "usermod" in " ".join(c))
        # _sudo for a non-root user adds the non-interactive `-n` contract.
        assert usermod[0] == "sudo" and "-n" in usermod

    def test_docker_save_and_load_set_pipefail(self, node: GB10Node) -> None:
        runner = MagicMock()
        # save path: one image listed; load path: one archive listed.
        runner.run.side_effect = lambda cmd, **_k: (
            _result(0, "img:tag\n")
            if "docker images" in " ".join(cmd)
            else _result(0, f"{DATA_MOUNT}/docker-images/a.tar.gz\n")
            if "ls " in " ".join(cmd)
            else _result(0)
        )
        p = Provisioner(node)
        p.ssh = runner
        p.save_docker_images(["img:tag"])
        p.load_docker_images()
        pipes = [" ".join(c) for c in _calls(runner) if "|" in " ".join(c)]
        assert pipes, "no pipeline commands ran"
        for cmd in pipes:
            assert "set -o pipefail" in cmd, f"pipeline without pipefail: {cmd!r}"


class TestValidate:
    @patch("autosre.provision.provisioner.SSHRunner")
    def test_all_pass(self, mock_ssh_cls: MagicMock, node: GB10Node) -> None:
        mock_runner = MagicMock()
        mock_runner.is_reachable.return_value = True
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "nvidia\nGPU OK"
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        ok, issues = p.validate()
        assert ok is True
        assert issues == []

    @patch("autosre.provision.provisioner.SSHRunner")
    def test_ssh_unreachable(self, mock_ssh_cls: MagicMock, node: GB10Node) -> None:
        mock_runner = MagicMock()
        mock_runner.is_reachable.return_value = False
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        ok, issues = p.validate()
        assert ok is False
        assert any("SSH" in i for i in issues)


class TestPreWipeBackup:
    @patch("autosre.provision.provisioner.SSHRunner")
    def test_backup_runs_commands(self, mock_ssh_cls: MagicMock, node: GB10Node) -> None:
        mock_runner = MagicMock()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_runner.run.return_value = mock_result
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        assert p.pre_wipe_backup() is True

        # Should have run mkdir, cp, docker images
        assert mock_runner.run.call_count >= 3


class TestProvisionPipeline:
    """``Provisioner.provision()`` is the public entry point - covers
    only the generic prep steps (no operator-specific dotfiles /
    repo / hooks). The ``OperatorProvisioner`` subclass in private
    sddc-cli adds those parity steps; their unit tests live there."""

    @patch("autosre.provision.provisioner.SSHRunner")
    def test_provision_pipeline_runs_only_generic_steps(
        self,
        mock_ssh_cls: MagicMock,
        node: GB10Node,
    ) -> None:
        mock_runner = MagicMock()
        mock_ssh_cls.return_value = mock_runner

        p = Provisioner(node)
        p.ssh = mock_runner
        # Stub every step to True so the pipeline runs end-to-end.
        for name in (
            "verify_connectivity",
            "setup_ssh_keys",
            "configure_network",
            "setup_data_partition",
            "configure_docker",
            "setup_hf_cache",
            "set_performance_mode",
            "configure_firewall",
        ):
            setattr(p, name, MagicMock(return_value=True))

        assert p.provision() is True

        for name in (
            "verify_connectivity",
            "setup_ssh_keys",
            "configure_network",
            "setup_data_partition",
            "configure_docker",
            "setup_hf_cache",
            "set_performance_mode",
            "configure_firewall",
        ):
            getattr(p, name).assert_called_once()

        # Operator-specific methods must NOT exist on the public class.
        for name in (
            "sync_tmux_config",
            "_local_sddcinfo_root",
            "_rsync_tree_to_target",
            "clone_sddcinfo_repo",
            "push_age_key",
            "run_bootstrap",
            "install_claude_hooks",
        ):
            assert not hasattr(p, name), (
                f"{name!r} leaked into the public Provisioner - it must "
                f"only live on OperatorProvisioner in private sddc-cli."
            )


class TestConstants:
    def test_data_mount(self) -> None:
        assert DATA_MOUNT == "/data"

    def test_data_dirs(self) -> None:
        assert "huggingface" in DATA_DIRS
        assert "docker-images" in DATA_DIRS
        assert "ssh-keys" in DATA_DIRS
        assert "configs" in DATA_DIRS
        assert "backups" in DATA_DIRS
