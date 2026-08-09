# Deployment examples

Reference config for the optional dropbox subsystem.

## Boot / lifecycle

k3s-only: there is no autosre systemd unit. The stack runs as k3s
Deployments (vLLM + proxy + codex-proxy + browser), and `k3s.service` restarts
them on boot. Deploy with `autosre k3s up`; after a reboot, `autosre start`
scales vLLM back up and warms it.

## Dropbox

The dropbox subsystem ships a first-class installer - there's no
template to render by hand. Use the CLI instead:

```sh
cp deploy/example/dropbox.toml ~/.config/autosre/dropbox.toml
$EDITOR ~/.config/autosre/dropbox.toml # set data_dir + ports to taste

autosre dropbox install --config-file ~/.config/autosre/dropbox.toml
autosre dropbox init --config-file ~/.config/autosre/dropbox.toml --password-stdin
autosre dropbox start
```

See the main README for the full `autosre dropbox` command reference.

## GPU clock lock (perf gate)

`autosre perf run` pins the GPU graphics clock (floor == ceiling) around the
measured phases so boost/thermal drift doesn't inflate run-to-run spread, which
makes the committed baselines trustworthy. Privileged writes go through one
root-owned wrapper (never direct `nvidia-smi` sudo). Install it once:

```sh
sudo install -o root -g root -m 0755 deploy/example/autosre-gpu-clock \
    /usr/local/sbin/autosre-gpu-clock
sudo install -o root -g root -m 0440 deploy/example/autosre-gpu-clock.sudoers \
    /etc/sudoers.d/autosre-gpu-clock
sudo visudo -cf /etc/sudoers.d/autosre-gpu-clock   # validate before trusting it
```

Without it, `autosre perf run` still works: it records `gpu_clock_locked=false`
and benchmarks unlocked (and `compare()` warns when a run's lock state differs
from the baseline's). Disable locking for a single run with `--no-lock-clocks`.

GB10 note: the Grace-Blackwell part reports `Supported Clocks : N/A`, so the max
lockable clock is read from `Max Clocks / Graphics` in `nvidia-smi -q -d CLOCK`
(3003 MHz on the current box) rather than a discrete supported-clocks list.
