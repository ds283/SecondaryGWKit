#!/bin/bash
# levin-phase-floor 07d section 6, Gate Z0 (the census agent): the parent's AdaptiveLevin/levin_quadrature.py, taken by
# git show from ca1d8cfa into state/variants/ (never into the worktree), and checked: its SHA-256 equals the blob's
# content at ca1d8cfa and at 67b5af74 (07c's code commit) and cc3368ce (07c's census tree), and 07c's census workers'
# module d141a80b...; its git blob id (hash-object, no -w: nothing written) equals the tree entries'.
set -u
H=/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7
G="git --no-optional-locks -C $H"
F=state/variants/levin_quadrature_parent.py
if [ -e "$F" ]; then echo "$F exists; not overwritten"; exit 1; fi
$G show ca1d8cfa:AdaptiveLevin/levin_quadrature.py > "$F"
chmod a-w "$F"
echo "== $F"; ls -la "$F"; shasum -a 256 "$F"
echo "== git show ca1d8cfa / 67b5af74 / cc3368ce, sha256"
for c in ca1d8cfa 67b5af74 cc3368ce; do echo "$c $($G show $c:AdaptiveLevin/levin_quadrature.py | shasum -a 256)"; done
echo "== blob ids: the tree entries, and the file's (git hash-object, no -w)"
for c in ca1d8cfa 67b5af74 cc3368ce; do echo "$c $($G rev-parse $c:AdaptiveLevin/levin_quadrature.py)"; done
echo "file $(git --no-optional-locks hash-object --no-filters "$F")"
echo "== 07c's census workers' module (07c's census log: d141a80b...)"; ls /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07c-census-20261119T201419/ | grep hello | head -2; grep -o '"levin_quadrature_sha256": "[0-9a-f]*"' $(ls /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07c-census-20261119T201419/*hello*.json | head -1)
echo "== cmp with git show 67b5af74 (byte-identical: no output, rc 0)"; $G show 67b5af74:AdaptiveLevin/levin_quadrature.py | cmp - "$F"; echo "rc $?"
echo "== cmp with the tree's file (expected to differ)"; cmp "$H/AdaptiveLevin/levin_quadrature.py" "$F" | head -1; echo "rc ${PIPESTATUS[0]}"
