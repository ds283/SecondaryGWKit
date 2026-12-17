#!/bin/sh
# handover prompt 24 Part B, fifth build (approved by the user via the orchestrator, 2026-12-16): R35's rebuild at 9ac989ae with R35's own
# driver (RunDrivers/quadsource_atol_sweep.py, SHA-256 b0135218..., equal to R35's script_sha256) and argv but for the names.
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
cd /Users/ds283/Documents/Code/SecondaryGWKit-cert24-r35 || exit 1
PURPOSE="handover prompt 24 Part B, fifth build: rebuild of the retired levin-phase-floor-09 R35 (retired 2026-12-13T08:27:33Z), standing in for it. Tree 9ac989ae (R35's) in worktree SecondaryGWKit-cert24-r35, R35's driver quadsource_atol_sweep.py (b0135218) and argv but for the names (3 k over 1e5-1e6/Mpc, zend 250, atol 1e-32 rtol 1e-7, 6 cpus; Python 3.13.16) on the Mac Studio; its fingerprint is compared with R35's 1b332ffa (a scope check only), then it is read at 9ac989ae and compared with L-b (B-R35, Q5)"
PYTHONPATH=. nohup ./venv/bin/python RunDrivers/quadsource_atol_sweep.py --build --rehearsal \
  --database $MAIN/var/datastores/handover-24-r35-rebuild.sqlite --job-name handover-24-r35-rebuild \
  --atol 1e-32 --rtol 1e-7 --cpus 6 --register r35-rebuild --purpose "$PURPOSE" --campaign handover --prompt 24 \
  > $MAIN/var/handover-24/certification/runs/r35-rebuild.launch.log 2>&1 < /dev/null &
echo $!
