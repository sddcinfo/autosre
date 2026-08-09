#!/usr/bin/env bash
# Manual integration checks for the spike campaign reap/cleanup path, against the LIVE
# k3s cluster on the GB10. NOT auto-run: it mutates the cluster (scales scribe/vLLM, runs
# a helm restore) and must be invoked by hand with SPIKE_IT_CONFIRM=1.
#
# It stands a dummy pause-container Deployment in for the real challenger (the real
# staging labels app=spike-vllm), so the reap logic is exercised without a 5-minute vLLM
# boot each scenario. The three scenarios:
#   (a) SIGKILL a held unit  -> the transient unit's ExecStopPost=reap fires cleanup
#   (b) SIGKILL between vacate and apply -> reap restores with nothing to delete
#   (c) two sequential segments re-enter spike mode cleanly
#
#   SPIKE_IT_CONFIRM=1 ./tests_integration.sh
#
# Override KUBECTL / PYTHON if the appliance differs from the defaults below.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_SPIKE="${HERE}/run_spike.py"
KUBECTL="${KUBECTL:-sudo -E kubectl --kubeconfig=/etc/rancher/k3s/k3s.yaml}"
# systemd rejects a transient unit whose ExecStopPost= is not an absolute path, so
# resolve the interpreter up front (a bare "python" makes systemd-run fail to start
# the unit at all, and the scenario then tests nothing).
PYTHON="$(command -v "${PYTHON:-python}")" || { echo "no python on PATH"; exit 2; }
NS="autosre"
STAGING_NAME="spike-vllm"
STAGING_SELECTOR="app=spike-vllm"

if [[ "${SPIKE_IT_CONFIRM:-}" != "1" ]]; then
  echo "refusing: this mutates the LIVE cluster (scales scribe/vLLM, runs a helm restore)."
  echo "re-run with:  SPIKE_IT_CONFIRM=1 $0"
  exit 2
fi

pass=0
fail=0
_report() { # _report <name> <ok:0|1> <detail>
  if [[ "$2" == "0" ]]; then
    echo "PASS: $1"
    pass=$((pass + 1))
  else
    echo "FAIL: $1 -- $3"
    fail=$((fail + 1))
  fi
}

latch_mode() { # echoes the current latch mode word
  ${PYTHON} "${RUN_SPIKE}" status 2>/dev/null | sed -n 's/^latch: mode=\([^ ]*\).*/\1/p'
}

staging_present() { # rc 0 if a staging pod exists
  ${KUBECTL} get pods -n "${NS}" -l "${STAGING_SELECTOR}" \
    -o jsonpath='{.items[*].metadata.name}' 2>/dev/null | grep -q .
}

make_dummy_staging() {
  ${KUBECTL} apply -f - >/dev/null <<YAML
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ${STAGING_NAME}
  namespace: ${NS}
  labels: {app: ${STAGING_NAME}}
spec:
  replicas: 1
  selector: {matchLabels: {app: ${STAGING_NAME}}}
  template:
    metadata: {labels: {app: ${STAGING_NAME}}}
    spec:
      containers:
        - name: pause
          image: registry.k8s.io/pause:3.9
YAML
  ${KUBECTL} apply -f - >/dev/null <<YAML
apiVersion: v1
kind: Service
metadata: {name: ${STAGING_NAME}, namespace: ${NS}, labels: {app: ${STAGING_NAME}}}
spec:
  selector: {app: ${STAGING_NAME}}
  ports: [{port: 8015, targetPort: 8015}]
YAML
  ${KUBECTL} rollout status "deploy/${STAGING_NAME}" -n "${NS}" --timeout=60s >/dev/null 2>&1
}

restore_clean() { # get back to the shared baseline no matter how a scenario left things
  ${KUBECTL} delete deploy "${STAGING_NAME}" -n "${NS}" --ignore-not-found >/dev/null 2>&1
  ${KUBECTL} delete svc "${STAGING_NAME}" -n "${NS}" --ignore-not-found >/dev/null 2>&1
  ${PYTHON} "${RUN_SPIKE}" reap >/dev/null 2>&1
}

# ── (a) SIGKILL a held unit -> ExecStopPost=reap cleans up ──────────────────
scenario_a() {
  echo "--- (a) SIGKILL during hold -> transient-unit ExecStopPost reap"
  ${PYTHON} "${RUN_SPIKE}" vacate >/dev/null 2>&1
  ${PYTHON} - "${RUN_SPIKE}" <<'PY' >/dev/null 2>&1
import sys, importlib.util
spec = importlib.util.spec_from_file_location("rs", sys.argv[1])
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
import staging
from autosre import dedicated
dedicated.record_spike_staging(staging.staging_targets())
PY
  make_dummy_staging
  local unit="spike-it-hold-$$"
  # A held campaign stands in as a long sleep; ExecStopPost runs reap on ANY exit.
  # TimeoutStopSec must cover the reap's full helm restore (minutes), or systemd
  # kills ExecStopPost at the 90s default and the latch never reaches shared.
  if ! systemd-run --user --unit="${unit}" --collect \
    --property="TimeoutStopSec=1200" \
    --property="ExecStopPost=${PYTHON} ${RUN_SPIKE} reap" \
    -- sleep 600; then
    _report "(a) held-unit SIGKILL reaps staging + restores shared" 1 "systemd-run failed to start the unit"
    restore_clean
    return
  fi
  sleep 2
  systemctl --user kill -s KILL "${unit}" >/dev/null 2>&1
  # Wait on the acceptance condition itself, not unit activity: is-active leaves
  # "active" the moment the main process dies, while ExecStopPost's reap still has a
  # multi-minute helm restore ahead of it. Polling the unit therefore returns minutes
  # before the latch can possibly read shared.
  for _ in $(seq 1 180); do
    if ! staging_present && [[ "$(latch_mode)" == "shared" ]]; then
      break
    fi
    sleep 5
  done
  if ! staging_present && [[ "$(latch_mode)" == "shared" ]]; then
    _report "(a) held-unit SIGKILL reaps staging + restores shared" 0 ""
  else
    _report "(a) held-unit SIGKILL reaps staging + restores shared" 1 \
      "staging_present=$(staging_present; echo $?) latch=$(latch_mode)"
  fi
  systemctl --user reset-failed "${unit}" >/dev/null 2>&1
  restore_clean
}

# ── (b) SIGKILL between vacate and apply -> reap has nothing to delete ───────
scenario_b() {
  echo "--- (b) crash between vacate and apply -> reap restores, nothing to delete"
  ${PYTHON} "${RUN_SPIKE}" vacate >/dev/null 2>&1
  # No staging was ever applied (simulating a crash right after vacate). reap must
  # restore the shared baseline and must not error on the absent staging.
  ${PYTHON} "${RUN_SPIKE}" reap >/dev/null 2>&1
  local rc=$?
  if [[ "${rc}" == "0" && "$(latch_mode)" == "shared" ]] && ! staging_present; then
    _report "(b) reap after bare vacate restores shared" 0 ""
  else
    _report "(b) reap after bare vacate restores shared" 1 "rc=${rc} latch=$(latch_mode)"
  fi
  restore_clean
}

# ── (c) two sequential segments re-enter spike mode cleanly ─────────────────
scenario_c() {
  echo "--- (c) two sequential vacate/reap segments re-enter spike cleanly"
  local ok=0
  for seg in 1 2; do
    ${PYTHON} "${RUN_SPIKE}" vacate >/dev/null 2>&1
    if [[ "$(latch_mode)" != "spike" ]]; then
      ok=1
      break
    fi
    make_dummy_staging
    ${PYTHON} "${RUN_SPIKE}" reap >/dev/null 2>&1
    if [[ "$(latch_mode)" != "shared" ]] || staging_present; then
      ok=1
      break
    fi
  done
  _report "(c) sequential re-entry spike->shared x2" "${ok}" "latch=$(latch_mode)"
  restore_clean
}

scenario_a
scenario_b
scenario_c

echo "================ ${pass} passed, ${fail} failed ================"
[[ "${fail}" == "0" ]]
