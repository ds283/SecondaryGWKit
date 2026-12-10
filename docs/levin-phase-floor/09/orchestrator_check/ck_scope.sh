# ck_scope.sh: read-only scope check on the Mac Studio (item 1). Run as: ssh macstudio-tunnel 'bash -s' < ck_scope.sh
set -u
M=/Users/ds283/Documents/Code/SecondaryGWKit
W=/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9380f80
cd $M
echo "== host time"; date -u +%Y-%m-%dT%H:%M:%SZ
echo "== files under var/ newer than 2026-12-09T19:20:15Z, excluding the agent's paths"
find var -newermt '2026-12-09 19:20:15 UTC' \( -type f -o -type l \) 2>/dev/null \
  | grep -v '^var/levin-phase-floor-09/' | grep -v '^var/runs/levin-phase-floor-09-' | sort
echo "== directories under var/ newer than that (excluding agent's)"
find var -newermt '2026-12-09 19:20:15 UTC' -type d 2>/dev/null \
  | grep -v '^var/levin-phase-floor-09' | grep -v '^var/runs/levin-phase-floor-09-' | sort
echo "== files in the worktree newer than that"
find $W -newermt '2026-12-09 19:20:15 UTC' -not -path '*/.git/*' 2>/dev/null | sort | head -50
echo "== worktree git status --short --ignored"
git --no-optional-locks -C $W status --short --ignored; echo "(exit $?)"
echo "== worktree HEAD"; git --no-optional-locks -C $W rev-parse HEAD
echo "== main checkout HEAD and status"
git --no-optional-locks rev-parse HEAD; git --no-optional-locks status --short | head; git --no-optional-locks worktree list
echo "== 08 census checkpoint sha256"
shasum -a 256 var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl
echo "== 08 Part D index sha256"
shasum -a 256 var/levin-phase-floor-08/factfinding/state/index/calls.jsonl var/levin-phase-floor-08/factfinding/state/index/rows.jsonl var/levin-phase-floor-08/factfinding/state/index/leaves.json
echo "== A3 v2 files"
ls -lT var/datastores/handover-A3-v2-lambdacdm*
echo "== 06 copy dir"
ls -laT var/levin-phase-floor-06/wider/state/a3v2_copy/
echo "== R34 store"
ls -lT var/datastores/levin-phase-floor-08-r34*
echo "== registry runs of 09"
ls -d var/runs/levin-phase-floor-09-*
echo "== load"; uptime
