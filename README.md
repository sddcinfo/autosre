# Auto-SRE

> **Disclaimer: unofficial and unsupported.** Provided for testing and
> evaluation only, on an "AS IS" basis, with no warranty and no support. Not
> affiliated with or endorsed by Dell. See [DISCLAIMER.md](DISCLAIMER.md).

Wiki: https://sddcinfo.github.io/autosre/


Local LLM server management for Claude Code. Runs vLLM in k3s behind a
native Anthropic Messages API proxy (also in k3s), no LiteLLM needed, no
cloud API keys required.

Ships with local MCP servers for web search/fetch and an optional stealth
file-sharing dropbox for pushing artefacts to the box over HTTPS. Hooks and
plan review are delegated to the
[claude-code-recipes](https://github.com/bradlay/claude-code-recipes)
marketplace plugins for bare `claude` sessions; `autosre claude` (offline
mode) runs a clean session with no plugins or hooks.

## Requirements

- **Python 3.14+**
- **k3s** with the autosre stack deployed (vLLM + proxy + codex-proxy +
  browser as pods, on an NVIDIA GB10). Deploy with `autosre k3s up`.

## Quick start

```bash
git clone https://github.com/sddcinfo/autosre.git
cd autosre
pip install -e '.[dev]'
autosre k3s up    # deploy the stack into k3s (helm)
autosre start     # scale vLLM up + warm it
autosre test
autosre claude # launches Claude Code against the local stack
autosre codex # launches Codex CLI against the local stack
```

`autosre claude` injects the environment and settings that make Claude
Code talk to the local backend instead of the Anthropic API - see
[How it works](#how-it-works) for details.

`autosre codex` does the same job for OpenAI Codex CLI. It points Codex at
the codex-proxy pod (`autosre-codex-proxy`, pinned ClusterIP
`10.96.0.32:8012`), which translates Codex's Responses API into
`/v1/chat/completions` calls against the same vLLM, writes an isolated
`CODEX_HOME` so the user's real `~/.codex/` is untouched, and forwards any
trailing args:

```bash
autosre codex --auto-start
autosre codex -- --search # forward Codex flags via --
```

## Backend

k3s-only: vLLM is the single backend. It runs as the `autosre-vllm-local`
Deployment (pinned ClusterIP `10.96.0.30:8010`) and is recipe-driven: recipes
live in `autosre/backends/recipes/*.yaml` and pin the model, quantization,
context length, and concurrency knobs. The runtime source of truth is the helm
chart, `helm/autosre/values.yaml`.

```bash
autosre models list   # recipes the stack can serve + the deployed model
```

Change the served model by editing `helm/autosre/values.yaml` and running
`autosre k3s up`. There is no live model swap (the model is the helm/k3s
source of truth).

## Commands

Run `autosre --help` for the full list. The most-used ones:

| Command | Purpose |
|---------|---------|
| `autosre k3s up` / `down` / `status` | Deploy / tear down / inspect the stack in k3s |
| `autosre start` | Scale vLLM up, wait for rollout, warm it (refuses in imagegen mode) |
| `autosre stop` | Scale vLLM to 0 and wait for the pod to terminate (frees the GPU) |
| `autosre status` | Pod status + pinned-endpoint health |
| `autosre test` | Send a probe message via the proxy |
| `autosre claude` | Launch Claude Code against the local proxy (clean offline session) |
| `autosre backends` | Show the vLLM backend + its health |
| `autosre models list` | List the recipes the stack can serve |
| `autosre bench` | Latency + throughput benchmarks |
| `autosre metrics` | vLLM Prometheus metrics + proxy request analytics |
| `autosre ui` | Terminal dashboard (Rich TUI) |
| `autosre mcp setup` / `status` / `remove` | Local web search + fetch MCP servers |
| `autosre dropbox install` / `init` / `start` / `status` | Self-hosted HTTPS file dropbox |
| `autosre ssh exec <host> -- <cmd>` | Routed SSH wrapper (required by the Bash guard) |
| `autosre precommit` | Scan working tree for sensitive data (credentials, keys, LAN identity) before commit |

## Plan review

Plan review is owned by the [`plan-review-loop@claude-code-recipes`](https://github.com/bradlay/claude-code-recipes) marketplace plugin. All Claude Code hook behavior (bash guard, audit, session checks, plan review) lives in that plugin set; autosre no longer ships hook install commands of its own. Enable it for bare `claude` via `/plugin marketplace add bradlay/claude-code-recipes` and `/plugin install plan-review-loop@claude-code-recipes`.

`autosre claude` (offline mode) runs a clean session: no marketplace plugins / hooks / plan-review chain (the per-launch settings file explicitly disables every recipes plugin). To use plan review against the local backend, run bare `claude` and export the plugin's env vars yourself:

- `CLAUDE_PLAN_REVIEW_CHAIN=local,codex,...` - full chain participation
- `CLAUDE_PLAN_REVIEW_SHADOW=local` - shadow provider for quality comparison

The plugin's local provider hits `CLAUDE_PLAN_REVIEW_LOCAL_URL` and auto-discovers the model via `/v1/models`. On the k3s stack nothing listens on localhost: point it at the `autosre-vllm-local` service's pinned ClusterIP, `http://10.96.0.30:8010` (the chart pins it statically; see `helm/autosre/values.yaml`). The plugin's `bin/plan-review-quality` reads the shadow cycle logs and reports primary-vs-shadow agreement.

State and logs (XDG-compliant):

| Path | Purpose |
|---|---|
| `$XDG_CONFIG_HOME/claude-bash-guard/rules.yaml` | User-editable bash-guard rules, read by the marketplace bash-guard plugin |
| `$XDG_STATE_HOME/autosre/approvals/` | One-shot approval cache for the `ask` guard decision |
| `$XDG_STATE_HOME/autosre/hook-{audit,blocked,errors}.log` | Hook audit trails |

## MCP web research (local)

Zero-API-key web search and fetch. Uses `curl_cffi` for browser TLS
fingerprint impersonation (bypasses Cloudflare/bot detection) and
DuckDuckGo for search:

```bash
autosre mcp setup # install local MCP servers (no API keys)
autosre mcp status # verify
autosre mcp remove # uninstall, restore defaults
autosre mcp setup --brave-api-key KEY # opt into Brave Search alongside local tools
```

The `autosre claude` flow wires these into Claude Code's MCP config
automatically; for bare `claude`, set them up once via `autosre mcp setup`.

## Dropbox - self-hosted HTTPS file dropbox

Optional. Runs a `filebrowser` backend behind a stealth TLS+HTTP proxy on
a single port. The proxy peeks the first byte of every connection: TLS
gets terminated and gated with an HMAC-signed cookie, plain HTTP gets 301'd
to HTTPS on the same port. The login page is a single password input -
no branding / CSS / username field.

Three-step setup:

```bash
cp deploy/example/dropbox.toml ~/.config/autosre/dropbox.toml
$EDITOR ~/.config/autosre/dropbox.toml # set data_dir + ports

autosre dropbox install --config-file ~/.config/autosre/dropbox.toml
autosre dropbox init --config-file ~/.config/autosre/dropbox.toml --password-stdin
autosre dropbox start
```

`install` is non-destructive (unit files + `filebrowser` binary only).
`init` is destructive (certs, sqlite DB, password file, HMAC secret) and
refuses to run while the service is active. Add `--system --service-user <name>`
to install into `/etc/systemd/system/` instead of `~/.config/systemd/user/`.

Passwords are **never** passed on the command line - only via interactive
prompt, `--password-stdin`, or a 0600 `--password-file`. See
`autosre dropbox --help` for the full subcommand reference.

## Swarm / agent teams

Launch a Claude Code agent team working in parallel on a shared task list
with one of the swarm templates:

```bash
autosre swarm launch --template code-review
# Inside Claude Code: "Create an agent team to explore this from 3 angles."
```

Requires Claude Code ≥ 2.1.178. Use `Shift+Down` to cycle between teammates
in your terminal.

## How it works

```
┌────────────┐ ┌────────────────────────┐ ┌─────────────┐
│ Claude │──────▶│ autosre-proxy pod │──────▶│ autosre-    │
│ Code (bare │ │ (10.96.0.31:8011)      │ │ vllm-local  │
│ or autosre │ │ translates Messages →  │ │ pod         │
│ claude) │ │ OpenAI Chat Completions│ │ (10.96.0.30)│
└────────────┘ └────────────────────────┘ └─────────────┘
```

1. `autosre k3s up` deploys the stack; `autosre start` scales vLLM to 1 and
   warms it. The pods run as k3s Deployments (k3s restarts them on boot).
2. `autosre claude` builds the local vLLM client, purges cloud Anthropic
   credentials, sets local-only env vars, writes a temp
   `~/.claude/settings.json`-style file and an MCP config, then execs
   `claude --settings=<temp>`.
3. The temp settings file explicitly disables every recipes marketplace
   plugin and writes an empty hooks block: offline sessions run clean, with
   no plan-review chain (see CLAUDE.md, Plan review).

Credential isolation - `autosre claude` ensures Claude Code only talks to
the local stack (the `autosre-proxy` k3s ClusterIP service on :8011; nothing
listens on localhost):

- `ANTHROPIC_API_KEY` is removed from the environment
- `ANTHROPIC_AUTH_TOKEN` is set to a local dummy value
- `ANTHROPIC_BASE_URL` points at the autosre proxy service
- `CLAUDE_CODE_ATTRIBUTION_HEADER=0` disables billing headers

## Data directories

All paths respect the XDG base-dir spec:

| Path | Purpose |
|------|---------|
| `$XDG_CONFIG_HOME/autosre/k3s.yaml` | k3s deploy marker |
| `$XDG_DATA_HOME/autosre/dropbox/bin/` | Cached `filebrowser` binary |
| `$XDG_CONFIG_HOME/claude-bash-guard/rules.yaml` | User-editable Bash-guard rules (read by the marketplace plugin) |
| `$XDG_CONFIG_HOME/autosre/dropbox.toml` | Dropbox config (optional) |
| `$XDG_STATE_HOME/autosre/.dropbox-installed.json` | Dropbox installer sidecar |
| `$XDG_STATE_HOME/autosre/hook-{audit,blocked,errors}.log` | Hook audit trails |

## Deployment

The stack is deployed into k3s via helm:

```bash
autosre k3s up      # helm install/upgrade the autosre namespace
autosre k3s status  # pods + services
autosre k3s down    # remove the namespace
```

Boot is owned by `k3s.service`: k3s restarts the Deployments automatically,
so there is no autosre systemd unit. After a reboot, `autosre start` scales
vLLM back up and warms it. See `deploy/example/` for an example
`dropbox.toml`.

## Development (for forks)

External contributions aren't accepted - see the **License & contributions**
section below. These commands are for your own fork's CI gate:

```bash
pip install -e '.[dev]'

ruff check autosre/ tests/
ruff format --check autosre/ tests/
mypy autosre/
pytest tests/ --ignore=tests/integration -q
autosre precommit # sensitive-data scan before commit
```

Mypy runs in `--strict` mode with zero overrides of autosre modules.

## License & contributions

MIT. See [LICENSE](LICENSE). Anyone is free to use, fork, and modify this
software.

This repository is published for consumption, not co-development. Pull
requests, feature requests, and issues from external contributors are **not
accepted**. Fork freely - you own your fork.
