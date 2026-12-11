#!/usr/bin/env bash
# Contract tests for scripts/restart-gateway-hard.sh (F4, verified hard restart helper).
#
# 1. Text: all six stages present — (1) inside-session refusal with the --yes-i-am-outside
#    marker, (2) launchctl bootout + bounded label-gone wait (never trusting bootout's exit
#    code alone), (3) port-holder identification via lsof + owner-identity cmdline check,
#    (4) SIGTERM -> bounded grace -> SIGKILL backstop, (5) bootstrap from the plist + bounded
#    running-pid wait, (6) final verify of /health AND launchctl state + summary.
# 2. Bounded retry loops: the seq-bound retry counts are present (bootout wait, TERM grace,
#    bootstrap wait).
# 3. Functional, with launchctl/lsof/curl/sleep stubbed on PATH:
#    - HERMES_SESSION_ID set without --yes-i-am-outside -> REFUSED, exit 2
#    - HERMES_SESSION_ID set with --yes-i-am-outside -> proceeds past stage 1 (warns)
set -u
cd "$(dirname "$0")/../.." || exit 1
SCRIPT=scripts/restart-gateway-hard.sh
failed=0
fail(){ echo "FAIL: $*"; failed=1; }

[ -f "$SCRIPT" ] || { echo "FAIL: $SCRIPT missing"; exit 1; }
bash -n "$SCRIPT" || fail "bash -n $SCRIPT"

# ── stage 1: inside-session refusal ─────────────────────────────────────────────
grep -qF 'HERMES_SESSION_ID' "$SCRIPT" \
  || fail "stage 1 must check HERMES_SESSION_ID"
grep -qF 'HERMES_GATEWAY_SESSION' "$SCRIPT" \
  || fail "stage 1 must check a gateway marker env"
grep -qF -- '--yes-i-am-outside' "$SCRIPT" \
  || fail "stage 1 must support the --yes-i-am-outside marker"
grep -qF 'refuse "this shell looks like it runs INSIDE the gateway session' "$SCRIPT" \
  || fail "stage 1 must refuse with a clear inside-session message"

# ── stage 2: bootout + bounded label-gone wait ──────────────────────────────────
grep -qF 'launchctl bootout "$JOB"' "$SCRIPT" \
  || fail "stage 2 must bootout the gui job"
grep -qF 'bootout'"'"'s exit code alone is not evidence' "$SCRIPT" \
  || fail "stage 2 must document that bootout's exit code alone is not evidence"
grep -qF 'seq 1 10' "$SCRIPT" \
  || fail "stage 2 label-gone wait must be bounded (seq 1 10)"
grep -qF 'label_gone' "$SCRIPT" \
  || fail "stage 2 must track label_gone"
grep -qF 'still present in launchctl print after 10s' "$SCRIPT" \
  || fail "stage 2 must die loudly when the label survives the bounded wait"

# ── stage 3: port-holder identification + owner-identity refusal ────────────────
grep -qF 'lsof -tiTCP:$PORT -sTCP:LISTEN' "$SCRIPT" \
  || fail "stage 3 must identify the port holder via lsof"
grep -qF 'ps -p "$holder" -o command=' "$SCRIPT" \
  || fail "stage 3 must verify the holder's command line via ps"
grep -qE '\*gateway\*\|\*hermes\*' "$SCRIPT" \
  || fail "stage 3 must match owner identity against gateway/hermes"
grep -qF 'manual/foreign instance' "$SCRIPT" \
  || fail "stage 3 must refuse a foreign port owner with a clear message"

# ── stage 4: TERM-then-KILL escalation ──────────────────────────────────────────
grep -qF 'kill -TERM "$holder"' "$SCRIPT" \
  || fail "stage 4 must SIGTERM the holder first"
grep -qF 'kill -KILL "$holder"' "$SCRIPT" \
  || fail "stage 4 must keep SIGKILL as the backstop"
grep -qF 'SIGKILL backstop' "$SCRIPT" \
  || fail "stage 4 must name the SIGKILL backstop"
grep -qF 'sleep 0.5' "$SCRIPT" \
  || fail "stage 4 grace wait must be the 10 x 0.5s bounded loop"

# ── stage 5: bootstrap + bounded running-pid wait ───────────────────────────────
grep -qF 'launchctl bootstrap "$DOMAIN" "$PLIST"' "$SCRIPT" \
  || fail "stage 5 must bootstrap the gui domain from the plist"
grep -qF 'seq 1 15' "$SCRIPT" \
  || fail "stage 5 running-pid wait must be bounded (seq 1 15)"
grep -qF 'did not reach a running pid within 15s' "$SCRIPT" \
  || fail "stage 5 must die loudly when no running pid appears"
grep -qF 'plist missing' "$SCRIPT" \
  || fail "stage 5 must refuse to bootstrap without the plist"

# ── stage 6: final verify + summary ─────────────────────────────────────────────
grep -qF '$HEALTH_URL' "$SCRIPT" \
  || fail "stage 6 must probe /health"
grep -qF '"$state" != "running"' "$SCRIPT" \
  || fail "stage 6 must require launchctl state = running"
grep -qF 'gateway_state.json' "$SCRIPT" \
  || fail "stage 6 summary must read code_sha from gateway_state.json"
grep -qF 'rev-parse HEAD' "$SCRIPT" \
  || fail "stage 6 summary must compare against git rev-parse HEAD"
grep -qF 'DONE: gateway hard-restarted and verified' "$SCRIPT" \
  || fail "stage 6 must print a final verified summary"

# ── functional harness (stubbed so nothing real is touched) ─────────────────────
td=$(mktemp -d "${TMPDIR:-/tmp}/hardrestart.XXXXXX") || exit 1
trap 'rm -rf "$td"' EXIT
mkdir "$td/bin"

# launchctl stub: print fails by default (label gone); FAKE_LABEL_PRESENT=1 makes it succeed.
cat > "$td/bin/launchctl" <<'EOF'
#!/usr/bin/env bash
case "$1" in
  print) [ -n "${FAKE_LABEL_PRESENT:-}" ] && exit 0; exit 1 ;;
  *) exit 0 ;;
esac
EOF
cat > "$td/bin/lsof" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
cat > "$td/bin/curl" <<'EOF'
#!/usr/bin/env bash
echo 200
EOF
cat > "$td/bin/sleep" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$td/bin/launchctl" "$td/bin/lsof" "$td/bin/curl" "$td/bin/sleep"
export PATH="$td/bin:$PATH"

# inside-session refusal: marker env set, no flag -> REFUSED, exit 2, and launchctl untouched
out=$(HERMES_SESSION_ID=sess123 bash "$SCRIPT"); rc=$?
[ "$rc" = 2 ] || fail "inside-session run without the flag must exit 2, got $rc"
case "$out" in
  *"REFUSED: this shell looks like it runs INSIDE the gateway session"*) ;;
  *) fail "inside-session refusal message missing: $out" ;;
esac

# the refusal fires BEFORE any launchctl call: the stub records any launchctl call
cat > "$td/bin/launchctl" <<'EOF'
#!/usr/bin/env bash
touch "$RESTART_TEST_SAW_LAUNCHCTL"
case "$1" in
  print) [ -n "${FAKE_LABEL_PRESENT:-}" ] && exit 0; exit 1 ;;
  *) exit 0 ;;
esac
EOF
chmod +x "$td/bin/launchctl"
out=$(RESTART_TEST_SAW_LAUNCHCTL="$td/saw_launchctl" HERMES_SESSION_ID=sess123 bash "$SCRIPT"); rc=$?
[ "$rc" = 2 ] || fail "refusal run must exit 2, got $rc"
[ ! -f "$td/saw_launchctl" ] || fail "refusal must happen before any launchctl call"

# --yes-i-am-outside: warns but proceeds into the stages (label-gone stub -> reaches plist check)
out=$(HERMES_SESSION_ID=sess123 HOME="$td/home" bash "$SCRIPT" --yes-i-am-outside); rc=$?
case "$out" in
  *"--yes-i-am-outside given; proceeding"*) ;;
  *) fail "--yes-i-am-outside must warn but proceed: $out" ;;
esac
case "$out" in
  *"plist missing"*) ;;
  *) fail "--yes-i-am-outside run should proceed to the stage-5 plist check, printed: $out" ;;
esac
[ "$rc" = 1 ] || fail "run with no plist should die (exit 1), got $rc"

# bounded bootout wait: when launchctl print keeps succeeding, the script must die loudly
out=$(HERMES_GATEWAY_SESSION=1 FAKE_LABEL_PRESENT=1 HOME="$td/home" bash "$SCRIPT" --yes-i-am-outside); rc=$?
case "$out" in
  *"still present in launchctl print after 10s"*) ;;
  *) fail "bounded label-gone wait must die loudly when the label survives: $out" ;;
esac
[ "$rc" = 1 ] || fail "label-still-present run must exit 1, got $rc"

if [ "$failed" = 0 ]; then
  echo "PASS: restart-gateway-hard.sh contract"
  exit 0
fi
exit 1
