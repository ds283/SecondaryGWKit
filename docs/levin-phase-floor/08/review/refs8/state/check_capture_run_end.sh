#!/bin/bash
# refs8 record 05: the capture run's end
cat /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-capture-20261204T100715/status.json; echo; echo "stderr bytes $(wc -c < /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-capture-20261204T100715/stderr.log)"; ls -la /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-capture-20261204T100715
echo "## pid 69085: $(kill -0 69085 2>&1 && echo alive || echo gone)"
cat /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/out/refs8-capture_results.json
echo "## the command's record"; cat /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/out/cmd/refs8-capture/x1_capture_refs8.txt
echo "## workers' logs tails"; for d in /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/state/capture/C0*; do echo "-- $d"; tail -3 $d/worker.log; done
ps -Ao pid,command | grep -E "refs8/scripts" | grep -v grep | cut -c1-150
