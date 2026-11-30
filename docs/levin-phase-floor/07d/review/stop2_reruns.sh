#!/bin/bash
# Orchestrator's stop-2 re-runs (07d Part C), with the census agent's harness (adapted from 07c's review stop2_reruns.sh).
# Two K0 units at the parent (07c's code, the harness's variant loader); one unit where the change acts, twice at h.
set -u
cd /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/census
O=/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/review/stop2
T=/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7
P=/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python
mkdir -p "$O"
date -u
printf '%s\n' '{"units": [{"uid": "g-1e-7-3-1040"}, {"uid": "g-1e-8-0-12617"}]}' > "$O/units_parent.json"
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T" "$P" -B scripts/run_k0.py parent "$O/units_parent.json" "$O/parent" --workers 2 --tree h > "$O/reruns_parent.log" 2>&1; echo "parent exit $?"
printf '%s\n' '{"units": [{"uid": "g-1e-8-0-13772"}]}' > "$O/units_acts.json"
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T" "$P" -B scripts/run_k0.py tree "$O/units_acts.json" "$O/h1" --workers 1 --tree h > "$O/reruns_h1.log" 2>&1; echo "h1 exit $?"
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T" "$P" -B scripts/run_k0.py tree "$O/units_acts.json" "$O/h2" --workers 1 --tree h > "$O/reruns_h2.log" 2>&1; echo "h2 exit $?"
date -u
cd "$T"; git --no-optional-locks status --short --ignored | wc -l
