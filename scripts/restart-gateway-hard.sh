#!/usr/bin/env bash
# restart-gateway-hard.sh — verified hard restart for the per-user (gui) Hermes gateway launchd job.
#
# Why "hard": `launchctl kickstart -k` kills only the tracked osascript + stderr-timestamp wrapper
# chain — the Popen'd gateway grandchild never receives a signal and keeps serving the port as an
# orphan while launchd respawns a twin that cannot attach to it. This helper bootouts the gui job,
# WAITS for the label to really disappear, verifies the port-holder's identity before killing it,
# SIGTERM -> bounded grace -> SIGKILL, bootstraps the job again and verifies the new gateway both
# answers /health AND shows state = running in launchctl.
#
# Run from an EXTERNAL shell (Terminal, SSH). It refuses to run from inside a gateway session:
# the shutdown's final cleanup kills helper processes mid-flight.
#
# Stages:
#   1. Refusal: HERMES_SESSION_ID / a gateway marker env present -> require --yes-i-am-outside.
#   2. launchctl bootout gui/$(id -u)/ai.hermes.gateway; WAIT (10 x 1s) for the label to
#      disappear from `launchctl print` — never trust bootout's exit code alone.
#   3. Identify the port holder (lsof -tiTCP:8642 -sTCP:LISTEN) and verify its command line
#      contains gateway/hermes before killing — refuse on a manual/foreign instance.
#   4. SIGTERM, wait up to 5s for exit, then SIGKILL as the backstop.
#   5. launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/ai.hermes.gateway.plist; wait
#      (15 x 1s) for the label to reach a running pid.
#   6. Verify: /health answers 200 AND `launchctl print` shows state = running; print a final
#      summary (new pid, deployed code_sha from gateway_state.json vs checkout HEAD).
set -u

LABEL=ai.hermes.gateway
DOMAIN="gui/$(id -u)"
JOB="$DOMAIN/$LABEL"
PLIST="$HOME/Library/LaunchAgents/ai.hermes.gateway.plist"
PORT=${PORT:-8642}
HEALTH_URL=${HEALTH_URL:-http://127.0.0.1:$PORT/health}

say(){ printf '%s\n' "$*"; }
refuse(){ say "REFUSED: $*"; exit 2; }
die(){ say "FAILED: $*"; exit 1; }

# ---- Stage 1: refuse to run from inside a gateway session ------------------------------------
say "[1/6] checking invocation context"
if [ -n "${HERMES_SESSION_ID:-}" ] || [ -n "${HERMES_GATEWAY_SESSION:-}" ]; then
  if [ "${1:-}" != "--yes-i-am-outside" ]; then
    refuse "this shell looks like it runs INSIDE the gateway session (HERMES_SESSION_ID / gateway marker env set) — the shutdown's final cleanup kills helper processes mid-flight. Re-run from an external shell, or pass --yes-i-am-outside only if you are certain you are outside."
  fi
  say "WARN: --yes-i-am-outside given; proceeding although the environment marks this shell as gateway-internal."
fi

# ---- Stage 2: bootout the gui job and WAIT for the label to disappear ------------------------
say "[2/6] bootout $JOB"
launchctl bootout "$JOB" 2>/dev/null || true   # bootout's exit code alone is not evidence
label_gone=0
for _ in $(seq 1 10); do
  if ! launchctl print "$JOB" >/dev/null 2>&1; then label_gone=1; break; fi
  sleep 1
done
[ "$label_gone" = 1 ] || die "$JOB still present in launchctl print after 10s — bootout did not take; do NOT kill the port holder blindly. Inspect: launchctl print $JOB"

# ---- Stage 3: identify and verify the port holder -------------------------------------------
holder=$(lsof -tiTCP:$PORT -sTCP:LISTEN 2>/dev/null | head -1)
if [ -n "$holder" ]; then
  holder_cmd=$(ps -p "$holder" -o command= 2>/dev/null || echo "")
  case "$holder_cmd" in
    *gateway*|*hermes*)
      say "[3/6] port $PORT held by pid $holder ($holder_cmd) — our gateway" ;;
    *)
      refuse "port $PORT is held by pid $holder ('$holder_cmd') whose command line is not a hermes gateway — this looks like a manual/foreign instance; killing it is your call, not this script's." ;;
  esac
else
  say "[3/6] no process holds port $PORT"
fi

# ---- Stage 4: SIGTERM, bounded wait, SIGKILL backstop ---------------------------------------
if [ -n "$holder" ]; then
  say "[4/6] SIGTERM pid $holder"
  kill -TERM "$holder" 2>/dev/null || true
  holder_alive=1
  for _ in $(seq 1 10); do          # 10 x 0.5s = the 5s grace
    if ! kill -0 "$holder" 2>/dev/null; then holder_alive=0; break; fi
    sleep 0.5
  done
  if [ "$holder_alive" = 1 ]; then
    say "[4/6] pid $holder survived the 5s grace — SIGKILL backstop"
    kill -KILL "$holder" 2>/dev/null || true
    sleep 1
  fi
fi

# ---- Stage 5: bootstrap the job and WAIT for a running pid ----------------------------------
say "[5/6] bootstrap $DOMAIN from $PLIST"
[ -f "$PLIST" ] || die "plist missing: $PLIST (the gateway service install is incomplete)"
launchctl bootstrap "$DOMAIN" "$PLIST" 2>/dev/null || die "launchctl bootstrap $DOMAIN failed (see: launchctl print $JOB)"
newpid=""
for _ in $(seq 1 15); do
  newpid=$(launchctl print "$JOB" 2>/dev/null | awk '/^\t+pid =/{print $3; exit}')
  [ -n "$newpid" ] && break
  sleep 1
done
[ -n "$newpid" ] || die "$JOB did not reach a running pid within 15s — check the plist's stderr log and: launchctl print $JOB"

# ---- Stage 6: verify serving + supervised, then summarize -----------------------------------
say "[6/6] verifying"
health_code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "$HEALTH_URL" 2>/dev/null)
state=$(launchctl print "$JOB" 2>/dev/null | awk '/^\t+state =/{print $3; exit}')
if [ "$health_code" != "200" ]; then
  die "verification failed: $HEALTH_URL answered HTTP $health_code (pid $newpid) — the job is up but not serving"
fi
if [ "$state" != "running" ]; then
  die "verification failed: launchctl print $JOB shows state '$state', not running (pid $newpid)"
fi
deployed_sha=""
if [ -f "$HOME/.hermes/gateway_state.json" ] && command -v python3 >/dev/null 2>&1; then
  deployed_sha=$(python3 -c 'import json,sys
try:
    print(json.load(open(sys.argv[1])).get("code_sha") or "")
except Exception:
    print("")' "$HOME/.hermes/gateway_state.json" 2>/dev/null)
fi
head_sha=""
if [ -d "$HOME/.hermes/hermes-agent/.git" ] && command -v git >/dev/null 2>&1; then
  head_sha=$(git -C "$HOME/.hermes/hermes-agent" rev-parse HEAD 2>/dev/null)
fi
say "DONE: gateway hard-restarted and verified"
say "  new pid:   $newpid (launchd $JOB, state=$state)"
say "  health:    $HEALTH_URL -> HTTP 200"
[ -n "$deployed_sha" ] && say "  code_sha:  $deployed_sha (deployed)"
[ -n "$head_sha" ] && say "  git HEAD:  $head_sha (checkout)"
if [ -n "$deployed_sha" ] && [ -n "$head_sha" ] && [ "$deployed_sha" != "$head_sha" ]; then
  say "  NOTE: the deployed code_sha differs from checkout HEAD — an in-place upgrade may be pending or stale."
fi
