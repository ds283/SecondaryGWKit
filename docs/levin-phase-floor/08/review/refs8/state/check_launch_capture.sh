#!/bin/bash
# refs8 record 04b: the one check after the capture's launch
echo "## registry"; cd /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43 && /Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python -B -m runregistrykit list | grep -E "refs8|RUN"
echo "## run dir"; ls -la /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-capture-20261204T100715; echo "## stderr.log bytes: $(wc -c < /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-capture-20261204T100715/stderr.log)"
echo "## processes (pid ppid etime command)"; ps -Ao pid,ppid,etime,command | grep -E "run_refs8|x1_capture_refs8|refs8/scripts/worker.py" | grep -v grep | cut -c1-220
echo "## capture dir"; ls /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/state/capture 2>&1
echo "## worktree status --short --ignored: [$(git --no-optional-locks -C /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43 status --short --ignored)]"
