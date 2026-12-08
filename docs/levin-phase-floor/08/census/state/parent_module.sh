#!/bin/bash
# levin-phase-floor 08 section 6, Gate X0 (the census agent; prompt 08, after 07d's state/parent_module.sh): the parent's
# two production modules, AdaptiveLevin/levin_quadrature.py and ComputeTargets/QuadSourceIntegral.py, taken by git show
# from d4056584 into state/variants/ (never into the worktree), and checked: each SHA-256 equals the blob's content at
# d4056584, at 2e6fee05 (07d's code commit) and at 80804e75 (07d's census tree); levin_quadrature.py's equals 07d's
# census workers' module 90e2cd3a...; each git blob id (hash-object, no -w: nothing written) equals the tree entries'.
set -u
H=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43
G="git --no-optional-locks -C $H"
for pair in "AdaptiveLevin/levin_quadrature.py:state/variants/levin_quadrature_parent.py" "ComputeTargets/QuadSourceIntegral.py:state/variants/QuadSourceIntegral_parent.py"; do
  P=${pair%%:*}; F=${pair#*:}
  if [ -e "$F" ]; then echo "$F exists; not overwritten"; exit 1; fi
  $G show d4056584:$P > "$F"
  chmod a-w "$F"
  echo "== $F (git show d4056584:$P)"; ls -la "$F"; shasum -a 256 "$F"
  echo "-- git show d4056584 / 2e6fee05 / 80804e75, sha256"
  for c in d4056584 2e6fee05 80804e75; do echo "$c $($G show $c:$P | shasum -a 256)"; done
  echo "-- blob ids: the tree entries, and the file's (git hash-object, no -w)"
  for c in d4056584 2e6fee05 80804e75; do echo "$c $($G rev-parse $c:$P)"; done
  echo "file $(git --no-optional-locks hash-object --no-filters "$F")"
  echo "-- cmp with git show 2e6fee05 (byte-identical: no output, rc 0)"; $G show 2e6fee05:$P | cmp - "$F"; echo "rc $?"
  echo "-- cmp with the tree's file (expected to differ)"; cmp "$H/$P" "$F" | head -1; echo "rc ${PIPESTATUS[0]}"
done
R=/Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-07d-census-20261125T131837
echo "== 07d's census workers' module (07d's census log: 90e2cd3a...)"; ls $R | grep hello | head -2; grep -o '"levin_quadrature_sha256": "[0-9a-f]*"' $(ls $R/*hello*.json | head -1)
echo "== 07d's census workers' QuadSourceIntegral.py file (as their hello records it)"; grep -o '"ComputeTargets.QuadSourceIntegral": "[^"]*"' $(ls $R/*hello*.json | head -1)
