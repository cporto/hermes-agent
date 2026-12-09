#!/usr/bin/env bash
# verify-carries.sh — machine-checkable gate for the carried commits of the
# hermes-agent fork (branch main, HEAD b313540d60; ~195 commits over upstream
# base 75d0a09b08). An upstream merge landed broken once because nothing
# machine-checked the carries; this script is that check.
#
# Phases (failures aggregate; exit 0 only on a full pass):
#   1. Signature greps: every file listed in carries.yaml must match its ERE
#      pattern in the live tree.
#   2. Import checks: every .py file a carry lives in must import cleanly.
#   3. Owning tests, run NARROW, exactly as:
#        env -u HERMES_HOME HERMES_CARRIES_NOTIFY_CMD=true .venv/bin/python -m pytest <files> -q --no-header -p no:cacheprovider
#      HERMES_HOME must never be exported for tests: tests/conftest.py builds
#      its own isolated Hermes home from scratch and a home-I/O guard fails any
#      run that hands pytest a real home. Run from inside the repo — the venv
#      python resolves outside entry points relative to the checkout.
#
# Known exclusion: tests/approval/test_approval_hermes_home_floor.py is NOT in
# the test set. It has one upstream-owned failure on macOS: its
# `mv {h}2 /tmp/x` case is swallowed by the upstream denylist
# /private/(etc|var|tmp|home)/, which matches every macOS pytest tmp dir.
# The carry itself is unaffected; do not "fix" this by re-adding the file.
#
# Written for POSIX-ish bash (works on macOS bash 3.2: no mapfile, no
# associative arrays).
#
# Usage: ./verify-carries.sh   (from anywhere; it cds to the repo root)

set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT" || exit 2

YAML="carries.yaml"
PY=".venv/bin/python"

fail() { printf 'FAIL: %s\n' "$*" >&2; exit 2; }

[ -f "$YAML" ] || fail "$YAML not found in $REPO_ROOT"
[ -x "$PY" ] || fail "$PY not found or not executable (run from the repo root)"

# Parse carries.yaml (our own simple shape, no yaml dependency needed) into a
# line stream:  CARRY <name> | PATTERN <ere> | FILE <path> | TEST <path>,
# in entry order, so the loop below can index it.
STREAM="$("$PY" - "$YAML" <<'PYEOF' || fail "failed to parse $YAML"
import sys

carry = None
key = None
for raw in open(sys.argv[1]):
    line = raw.rstrip("\n")
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    if line.startswith("- "):
        carry = line[2:].strip()
        print(f"CARRY {carry.split(':', 1)[1].strip()}")
        key = None
    elif line.startswith("  ") and not line.startswith("    "):
        k, _, v = line.strip().partition(" ")
        key = k.rstrip(":")
        if key == "pattern":
            print(f"PATTERN {v.strip().strip(chr(39)).strip(chr(34))}")
    elif line.startswith("    - ") and carry:
        print(f"{'FILE' if key == 'files' else 'TEST'} {line.strip()[2:]}")
PYEOF
)"

names=()
patterns=()
files=()
tests=()
n=0
cur=-1
while IFS= read -r line; do
  case "$line" in
    CARRY\ *)   names[$n]="${line#CARRY }"; patterns[$n]=""; files[$n]=""; tests[$n]=""; cur=$n; n=$((n + 1)) ;;
    PATTERN\ *) patterns[$cur]="${line#PATTERN }" ;;
    FILE\ *)    files[$cur]="${files[$cur]} ${line#FILE }" ;;
    TEST\ *)    tests[$cur]="${tests[$cur]} ${line#TEST }" ;;
  esac
done <<EOF
$STREAM
EOF
[ "$n" -gt 0 ] || fail "no carries parsed from $YAML"

any_fail=0

# ── Phase 1: signature greps ────────────────────────────────────────────────
echo "── Phase 1: signature greps ──"
grep_fail=0
i=0
while [ "$i" -lt "$n" ]; do
  c="${names[$i]}"; miss=""
  for f in ${files[$i]}; do
    if ! grep -qE -- "${patterns[$i]}" "$f" 2>/dev/null; then
      miss="$miss $f"
    fi
  done
  if [ -n "$miss" ]; then
    echo "  MISSING  $c — no match for '${patterns[$i]}' in:$miss"
    grep_fail=1; any_fail=1
  else
    echo "  OK       $c (${patterns[$i]})"
  fi
  i=$((i + 1))
done

# ── Phase 2: import checks ─────────────────────────────────────────────────
echo "── Phase 2: import checks ──"
import_fail=0
py_files=""
i=0
while [ "$i" -lt "$n" ]; do
  for f in ${files[$i]}; do
    case "$f" in *.py) case "$py_files" in *" $f "*) ;; *) py_files="$py_files $f " ;; esac ;; esac
  done
  i=$((i + 1))
done
for f in $py_files; do
  mod="${f%.py}"; mod="${mod//\//.}"
  if out=$("$PY" -c "import importlib; importlib.import_module('$mod')" 2>&1); then
    echo "  OK       import $mod"
  else
    echo "  MISSING  import $mod failed:"; printf '%s\n' "$out" | sed 's/^/           /'
    import_fail=1; any_fail=1
  fi
done

# ── Phase 3: owning tests ──────────────────────────────────────────────────
echo "── Phase 3: owning tests ──"
if [ "$grep_fail" -ne 0 ] || [ "$import_fail" -ne 0 ]; then
  echo "  SKIPPED  (earlier phases failed — fix signatures/imports first)"
  any_fail=1
else
  # Deduplicate the owning test files across carries, preserving first-seen order,
  # and verify each one exists.
  seen=" "
  test_files=""
  i=0
  while [ "$i" -lt "$n" ]; do
    for t in ${tests[$i]}; do
      case "$seen" in *" $t "*) ;; *)
        if [ -f "$t" ]; then
          test_files="$test_files $t"; seen="$seen$t "
        else
          echo "  MISSING  owning test does not exist: $t (carry ${names[$i]})"
          any_fail=1
        fi ;;
      esac
    done
    i=$((i + 1))
  done
  if [ -n "$test_files" ]; then
    printf '  running:%s\n' "$test_files"
    # NOTE: HERMES_HOME is deliberately unset (see header). Do not export it here.
    # shellcheck disable=SC2086
    if env -u HERMES_HOME HERMES_CARRIES_NOTIFY_CMD=true \
         "$PY" -m pytest $test_files -q --no-header -p no:cacheprovider; then
      echo "  OK       all owning tests passed"
    else
      echo "  MISSING  owning tests FAILED"
      any_fail=1
    fi
  else
    echo "  MISSING  no existing owning tests found"
    any_fail=1
  fi
fi

# ── Summary ────────────────────────────────────────────────────────────────
echo "── Summary ──"
i=0
while [ "$i" -lt "$n" ]; do
  echo "  carry: ${names[$i]}  pattern: ${patterns[$i]}  files:${files[$i]}  tests:${tests[$i]}"
  i=$((i + 1))
done
if [ "$any_fail" -eq 0 ]; then
  echo "PASS: $n carries verified (signatures, imports, tests)"
  exit 0
fi
echo "FAIL: one or more carries failed verification — see MISSING lines above"
exit 1
