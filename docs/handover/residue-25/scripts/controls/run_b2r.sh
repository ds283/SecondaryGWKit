#!/bin/sh
# B2's R at together 980 and 1e8, at the dispatch SHA, one after the other (prompt 25 section 2.4)
cd /Users/ds283/Documents/Code/SecondaryGWKit-handover-25/var/handover-25/controls
for x in 980.0 100000000.0; do
  echo "== start $x $(date -u +%FT%TZ) load $(uptime | sed 's/.*averages: //')" >> b2r.log
  env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
    /Users/ds283/Documents/Code/SecondaryGWKit-handover-25/venv/bin/python -B \
    ../scripts/b2r_control.py together $x B2R-together-$x.json >> b2r.log 2>&1
  echo "== end $x rc=$? $(date -u +%FT%TZ) load $(uptime | sed 's/.*averages: //')" >> b2r.log
done
echo ALLDONE >> b2r.log
