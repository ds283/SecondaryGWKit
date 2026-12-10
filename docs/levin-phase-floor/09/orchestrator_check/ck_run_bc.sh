# ck_run_bc.sh: the agent's harness (run_units_d.py, unchanged) under --atol-variant-09 b, then c, on two units, at most
# two workers; outputs only under var/levin-phase-floor-09/orchestrator_check/{b,c}. Run: ssh macstudio-tunnel 'bash -s' < ck_run_bc.sh
M=/Users/ds283/Documents/Code/SecondaryGWKit
W=/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9380f80
OC=$M/var/levin-phase-floor-09/orchestrator_check
for X in b c; do
  uptime
  cd $W && PYTHONPATH=$W $M/venv/bin/python -B $M/var/levin-phase-floor-09/measurement/scripts/h/run_units_d.py tree $OC/units_bc.json $OC/$X --workers 2 --atol-variant-09 $X
  echo "exit $?"; date -u +%Y-%m-%dT%H:%M:%SZ
done
