# ck_run_nq.sh: the agent's F2 route (nq_replay_09.py drive, unchanged) on three units, at most two workers; outputs only
# under var/levin-phase-floor-09/orchestrator_check/nq. Run: ssh macstudio-tunnel 'bash -s' < ck_run_nq.sh
M=/Users/ds283/Documents/Code/SecondaryGWKit
W=/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9380f80
OC=$M/var/levin-phase-floor-09/orchestrator_check
uptime
cd $W && PYTHONPATH=$W $M/venv/bin/python -B $M/var/levin-phase-floor-09/measurement/scripts/nq_replay_09.py drive $OC/units_nq.json $OC/nq --workers 2
echo "exit $?"; date -u +%Y-%m-%dT%H:%M:%SZ
