#!/usr/bin/env bash
# Gateway health watchdog (2026-12-11). Replaces the obsolete gateway-watchdog*.sh (gui-domain launch agent + WebUI logic).
# Every ~5 min as a Hermes cron no-agent job. SILENT when healthy. Gateway = the PER-USER launchd job
# ai.hermes.gateway in the gui/$(id -u) domain (pid via launchctl print). The system/ domain slot is a
# stale root LaunchDaemon: reading it reports a phantom gateway instead of the real per-user one.
# Wedged = /health fails 3 probes in a row for 3 consecutive runs (~15 min) while the process exists and has been up > 10 min.
# SPLIT = the gui slot is exited (no pid) but something still answers /health on 8642: an orphaned
# gateway owns the port and launchd's respawn cannot take it over. Detection only; the fix is the
# verified restart helper run from an external shell (scripts/restart-gateway-hard.sh).
# DETECTION ONLY: the scheduler forbids cron jobs from restarting the gateway (lifecycle guard), so this only ALERTS (one Telegram line,
# then re-alerts at most once per 60 min). A graceful restart is the fix; ask Claude, or send the gateway its USR1 signal.
# Env for tests: HEALTH_URL, STATE_DIR, FAKE_PID, SPLIT_URL.
set -u
URL=${HEALTH_URL:-http://127.0.0.1:8642/health}
SPLIT_URL=${SPLIT_URL:-http://127.0.0.1:8642/health}
ST=${STATE_DIR:-$HOME/.hermes/state-backups/gateway-watchdog}; mkdir -p "$ST"
FAILS=$ST/consecutive_failed_runs; LAST=$ST/last_restart_epoch; now=$(date +%s)
probe(){ for i in 1 2 3; do c=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "$URL" 2>/dev/null); [ "$c" = "200" ] && return 0; sleep 2; done; return 1; }
gw_pid(){ [ -n "${FAKE_PID:-}" ] && { echo "$FAKE_PID"; return; }; launchctl print "gui/$(id -u)/ai.hermes.gateway" 2>/dev/null | awk '/^\t+pid =/{print $3}'; }
port_alive(){ c=$(curl -s -o /dev/null -m 2 -w '%{http_code}' "$SPLIT_URL" 2>/dev/null); [ "$c" = "200" ]; }
report_split(){ echo "SPLIT: launchd slot exited but a live gateway serves 8642 (orphan owner) — run restart-gateway-hard.sh from an external shell"; exit 1; }
pid=$(gw_pid)
if probe; then
  if [ -z "$pid" ] && port_alive; then report_split; fi
  echo 0 > "$FAILS"; exit 0
fi
n=$(( $(cat "$FAILS" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAILS"
[ "$n" -ge 3 ] || exit 0                                   # ~15 min of consecutive failed runs before acting
if [ -z "$pid" ]; then
  if port_alive; then report_split; fi                     # flaky probes but a live port: still the orphan owner
  echo "Gateway is not running and launchd has not restarted it (checked $n times). I can't start it without admin rights, so it needs you or an admin restart."; exit 0
fi
# macOS ps has no etimes: parse etime ([[dd-]hh:]mm:ss) into seconds
et=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' '); d=0; [[ "$et" == *-* ]] && { d=${et%%-*}; et=${et#*-}; }
IFS=: read -r a b c <<< "$et"; if [ -n "${c:-}" ]; then up=$((10#$d*86400 + 10#$a*3600 + 10#$b*60 + 10#$c)); else up=$((10#$d*86400 + 10#${a:-0}*60 + 10#${b:-0})); fi
[ "${up:-0}" -gt 600 ] || exit 0   # just (re)started: give it time
last=$(cat "$LAST" 2>/dev/null || echo 0)
[ $((now - last)) -ge 3600 ] || exit 0          # already alerted within the hour
echo "$now" > "$LAST"; echo 0 > "$FAILS"
echo "Gateway has not answered its health check for about $((n*5)) minutes (pid $pid, up $((up/60)) min). It is probably wedged. A graceful restart usually fixes it. Tell me and I will do it."
