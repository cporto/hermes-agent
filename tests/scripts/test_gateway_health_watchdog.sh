#!/usr/bin/env bash
# Contract tests for scripts/gateway-health-watchdog.sh (F3, detection-only watchdog).
#
# 1. Text: the watchdog reads the PER-USER launchd domain gui/$(id -u) — never the stale
#    system/ ai.hermes.gateway slot (that slot is the stale root LaunchDaemon phantom) —
#    and carries the SPLIT signature + the restart-gateway-hard.sh pointer.
# 2. Functional, with curl/launchctl/sleep stubbed on PATH:
#    - healthy + slot alive -> silent, exit 0
#    - slot exited (no pid) but the port answers /health -> SPLIT line, NON-ZERO exit
#      (both on the probe-success path and the 3-consecutive-failures path)
#    - slot exited and port dead -> the "not running" alert, exit 0.
set -u
cd "$(dirname "$0")/../.." || exit 1
SCRIPT=scripts/gateway-health-watchdog.sh
failed=0
fail(){ echo "FAIL: $*"; failed=1; }

[ -f "$SCRIPT" ] || { echo "FAIL: $SCRIPT missing"; exit 1; }
bash -n "$SCRIPT" || fail "bash -n $SCRIPT"

# ── text contract ────────────────────────────────────────────────────────────────
grep -qF 'gui/$(id -u)/ai.hermes.gateway' "$SCRIPT" \
  || fail "watchdog must query launchctl print gui/\$(id -u)/ai.hermes.gateway"
if grep -q 'system/ai.hermes.gateway' "$SCRIPT"; then
  fail "watchdog must not read the stale system/ai.hermes.gateway slot"
fi
grep -q 'SPLIT: launchd slot exited but a live gateway serves 8642 (orphan owner)' "$SCRIPT" \
  || fail "split signature text missing"
grep -q 'restart-gateway-hard.sh' "$SCRIPT" \
  || fail "split report must point at restart-gateway-hard.sh"
# Detection only: no restart machinery in a watchdog.
if grep -qE 'launchctl (bootout|bootstrap|kickstart)|kill -' "$SCRIPT"; then
  fail "watchdog must stay detection-only (no restart/kill machinery)"
fi

# ── functional harness ──────────────────────────────────────────────────────────
td=$(mktemp -d "${TMPDIR:-/tmp}/wdtest.XXXXXX") || exit 1
trap 'rm -rf "$td"' EXIT
mkdir "$td/bin"

# curl stub: the probe URL answers 000 (down), the split URL answers 200 (live orphan).
# With no URL marker set, everything answers 200.
cat > "$td/bin/curl" <<'EOF'
#!/usr/bin/env bash
case "$*" in
  *probe.invalid*|*down.invalid*) echo 000 ;;
  *) echo 200 ;;
esac
EOF
cat > "$td/bin/launchctl" <<'EOF'
#!/usr/bin/env bash
# empty print output = the gui slot is exited (no pid line)
exit 0
EOF
cat > "$td/bin/sleep" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$td/bin/curl" "$td/bin/launchctl" "$td/bin/sleep"
export PATH="$td/bin:$PATH"

run_watchdog(){   # run_watchdog <state_dir> [extra env assignments...]
  local st=$1; shift
  env -u FAKE_PID STATE_DIR="$st" "$@" bash "$SCRIPT"
}

# healthy: probe OK, slot reports a pid -> silent, exit 0
out=$(FAKE_PID=4242 STATE_DIR="$td/h1" bash "$SCRIPT"); rc=$?
[ "$rc" = 0 ] || fail "healthy run should exit 0, got $rc"
[ -z "$out" ] || fail "healthy run must be silent, printed: $out"

# SPLIT on the probe-success path: probe OK but the gui slot is exited while the port answers
out=$(run_watchdog "$td/h2"); rc=$?
[ "$rc" != 0 ] || fail "SPLIT run must exit non-zero, got 0"
case "$out" in
  *"SPLIT: launchd slot exited but a live gateway serves 8642 (orphan owner)"*) ;;
  *) fail "SPLIT message missing on probe-success path: $out" ;;
esac
case "$out" in
  *restart-gateway-hard.sh*) ;;
  *) fail "SPLIT message must name restart-gateway-hard.sh: $out" ;;
esac

# SPLIT on the failure path: probe dead (000), slot exited, but the port still answers
st="$td/h3"
last=""
for _ in 1 2 3; do
  last=$(run_watchdog "$st" HEALTH_URL=http://probe.invalid/health SPLIT_URL=http://split.invalid/health)
  rc=$?
done
[ "$rc" != 0 ] || fail "failure-path SPLIT run must exit non-zero, got 0"
case "$last" in
  *"SPLIT: launchd slot exited but a live gateway serves 8642 (orphan owner)"*) ;;
  *) fail "SPLIT message missing on failure path: $last" ;;
esac

# not running, port dead too: the existing "not running" alert, exit 0 (no split)
st="$td/h4"
last=""
for _ in 1 2 3; do
  last=$(run_watchdog "$st" HEALTH_URL=http://down.invalid/health SPLIT_URL=http://down.invalid/health)
  rc=$?
done
[ "$rc" = 0 ] || fail "not-running alert should stay exit 0, got $rc"
case "$last" in
  *"not running and launchd has not restarted it"*) ;;
  *) fail "not-running alert missing: $last" ;;
esac
case "$last" in
  *SPLIT*) fail "a dead port must NOT report SPLIT: $last" ;;
esac

if [ "$failed" = 0 ]; then
  echo "PASS: gateway-health-watchdog.sh contract"
  exit 0
fi
exit 1
