#!/bin/sh
# prompt 25 section 2.4: the six checks, one at a time
cd /Users/ds283/Documents/Code/SecondaryGWKit-handover-25/var/handover-25
for c in construction completeness determinism transparency controls stationary; do
  echo "== $c start $(date -u +%FT%TZ) load $(uptime | sed 's/.*averages: //')" >> state/checks.log
  env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 /Users/ds283/Documents/Code/SecondaryGWKit-handover-25/venv/bin/python -B scripts/r25_checks.py $c > state/run_check_$c.out 2>&1
  echo "== $c rc=$? $(date -u +%FT%TZ)" >> state/checks.log
done
echo ALLDONE >> state/checks.log
