#!/bin/bash
# handover prompt 15. usage: rec.sh OUTFILE 'command string'
# appends a header (UTC time, host), the command, its output (stdout+stderr) and its exit status to OUTFILE.
# Copied from handover prompt 11's scripts/rec.sh (docs/handover/a3-v2/seam/scripts/rec.sh), unchanged in effect.
out="$1"; shift
cd /Users/ds283/Documents/Code/SecondaryGWKit
{
  echo "### $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname -s)"
  echo "\$ $*"
} >> "$out"
bash -c "$*" >> "$out" 2>&1
rc=$?
echo "[exit $rc]" >> "$out"
echo >> "$out"
exit $rc
