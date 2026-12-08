#!/bin/bash
# levin-phase-floor 08 Part C, the sine-component leaf measurement: run one command and record it with its output.
# New here (after the census harness's rec.sh). Writes ONLY under this agent's records directory:
#   out/cmd/NAME.txt (command line, cwd, host, start and end UTC, combined stdout+stderr, exit code), and appends the
#   same to out/commands.log. Refuses an empty NAME or command, and refuses to overwrite out/cmd/NAME.txt.
# Usage: rec_sine.sh NAME CMD [ARGS...]
set -u
S=/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/sine
if [ $# -lt 2 ] || [ -z "$1" ] || [ -z "$2" ]; then
  echo "rec_sine.sh: NAME and a command are required" >&2
  exit 2
fi
NAME="$1"
shift
mkdir -p "$S/out/cmd"
F="$S/out/cmd/$NAME.txt"
if [ -e "$F" ]; then
  echo "rec_sine.sh: $F exists" >&2
  exit 2
fi
{
  printf '$'
  printf ' %q' "$@"
  printf '\n'
  echo "# cwd $(pwd)"
  echo "# host $(hostname)"
  echo "# start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# ----"
} > "$F"
"$@" >> "$F" 2>&1
RC=$?
{
  echo "# ----"
  echo "# end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# exit $RC"
} >> "$F"
{
  echo "=================== $NAME (out/cmd/$NAME.txt)"
  cat "$F"
} >> "$S/out/commands.log"
cat "$F"
exit $RC
