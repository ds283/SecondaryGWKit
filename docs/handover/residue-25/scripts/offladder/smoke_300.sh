#!/bin/sh
# off-ladder test of r25_cells.py: all 13 objects at together x_resp = 300 (not a rung of A2's RUNS)
cd /Users/ds283/Documents/Code/SecondaryGWKit-handover-25/var/handover-25/offladder
for obj in E R Ep Ep+f Ep+Tnum Ep+Tphase Ep+Tamp Ep+G R-f R-Tnum R-Tphase R-Tamp R-G; do
  env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 /Users/ds283/Documents/Code/SecondaryGWKit-handover-25/venv/bin/python -B ../scripts/r25_cells.py --cell together 300 $obj --out smoke300-$obj.json > smoke300-$obj.out 2>&1
  echo "$obj rc=$?" >> smoke300.log
done
echo ALLDONE >> smoke300.log
