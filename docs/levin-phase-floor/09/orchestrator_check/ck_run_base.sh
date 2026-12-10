# ck_run_base.sh: the agent's harness (run_units_d.py, unchanged), 08's settings, three units, at most two workers;
# outputs only under var/levin-phase-floor-09/orchestrator_check/base. Run: ssh macstudio-tunnel 'bash -s' < ck_run_base.sh
M=/Users/ds283/Documents/Code/SecondaryGWKit
W=/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9380f80
OC=$M/var/levin-phase-floor-09/orchestrator_check
uptime
cd $W && PYTHONPATH=$W $M/venv/bin/python -B $M/var/levin-phase-floor-09/measurement/scripts/h/run_units_d.py tree $OC/units_base.json $OC/base --workers 2
echo "exit $?"; date -u +%Y-%m-%dT%H:%M:%SZ
