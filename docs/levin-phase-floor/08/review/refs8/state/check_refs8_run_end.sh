#!/bin/bash
# refs8 record 13: the readings run's end
cat /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-20261204T103124/status.json; echo; echo "stderr bytes $(wc -c < /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-20261204T103124/stderr.log)"; ls -la /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-refs8-20261204T103124
echo "## pid 74871: $(kill -0 74871 2>/dev/null && echo alive || echo gone)"
/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python -B -c "
import json; r=json.load(open('/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/out/refs8_results.json')); w=[x['wall_s'] for x in r['results']]
print('ok', r['ok'], 'commands', len(w), 'exit0', sum(1 for x in r['results'] if x['exit']==0), 'summed wall', round(sum(w)), 'longest', round(max(w)), 'ended', r['ended'])
for x in sorted(r['results'], key=lambda x:-x['wall_s'])[:6]: print('  ', x['name'], round(x['wall_s']))"
echo "## readings files: $(ls /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/out/refs/readings | wc -l | tr -d ' ')"
echo "## references_monitor.log"; cat /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/refs8/out/references_monitor.log
echo "## processes"; ps -Ao pid,command | grep -E "refs8/scripts" | grep -v -E "grep|check_refs8_run_end|rec.sh" | cut -c1-150
