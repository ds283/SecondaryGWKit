# ck_scope_after.sh: after the re-runs, read-only. Files newer than the re-runs' start (2026-12-10T08:08:00Z) under var/
# and in the worktree, excluding the orchestrator's own directory; the worktree's status; the copy's directory; and every
# file the orchestrator's directory holds, with SHA-256 and size. Run: ssh macstudio-tunnel 'bash -s' < ck_scope_after.sh
M=/Users/ds283/Documents/Code/SecondaryGWKit
W=/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9380f80
cd $M
date -u +%Y-%m-%dT%H:%M:%SZ; uptime
echo "== newer than 08:08:00Z under var/, but var/levin-phase-floor-09/orchestrator_check"
find var -newermt '2026-12-10 08:08:00 UTC' 2>/dev/null | grep -v '^var/levin-phase-floor-09/orchestrator_check' | sort
echo "== in the worktree"
find $W -newermt '2026-12-10 08:08:00 UTC' -not -path '*/.git/*' 2>/dev/null | sort
echo "== worktree status --short --ignored"; git --no-optional-locks -C $W status --short --ignored; echo "(exit $?)"
echo "== the copy's directory"; ls -lT var/levin-phase-floor-09/a3v2_copy/
echo "== shasum of the copy"; shasum -a 256 var/levin-phase-floor-09/a3v2_copy/*.sqlite
echo "== the orchestrator's directory"
cd var/levin-phase-floor-09/orchestrator_check && find . -type f | sort | while read f; do printf '%s  %s  %s\n' "$(shasum -a 256 "$f" | cut -d' ' -f1)" "$(stat -f %z "$f")" "$f"; done
