#!/bin/bash
# refs8 record 12b: the one check after the readings' launch
echo "## registry"; cd /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43 && /Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python -B -m runregistrykit list | grep -E "refs8-2026|RUN" | cut -c1-200
cat /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-20261204T103124/status.json; echo; echo "## stderr.log bytes: $(wc -c < /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-20261204T103124/stderr.log)"
echo "## processes (pid ppid etime command)"; ps -Ao pid,ppid,etime,command | grep -E "refs8/scripts/(run_refs8|leafref_refs8|one_reading_07d)" | grep -v grep | cut -c1-230
echo "## worker processes of the readings: $(pgrep -P $(pgrep -d, -f 'refs8/scripts/(leafref_refs8|one_reading_07d)') 2>/dev/null | wc -l | tr -d ' ')"
echo "## cmd dir"; ls /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/out/cmd/refs8 2>&1; for f in /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/out/cmd/refs8/*.txt; do echo "-- $f"; tail -3 "$f"; done
echo "## worktree status --short --ignored: [$(git --no-optional-locks -C /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43 status --short --ignored)]"
