#!/bin/bash
# levin-phase-floor 08 section 6 (census agent; prompt 08, after 07d's state/gate_trees.sh): the trees, read only
# (git --no-optional-locks), and the modules' hashes; Gate X0 (1)'s diffs (S0').
set -u
H=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43
M=/Users/ds283/Documents/Code/SecondaryGWKit
G="git --no-optional-locks"
for t in "$M" "$H"; do
  echo "== $t"; $G -C "$t" rev-parse HEAD
  echo "status --short --ignored: [$($G -C "$t" status --short --ignored | tr '\n' ';' | cut -c1-600)]"
  echo "status --short: [$($G -C "$t" status --short | tr '\n' ';')]"
done
echo "== worktree list"; $G -C "$M" worktree list
echo "== git log --oneline -6 at the tree"; $G -C "$H" log --oneline -6
echo "== parents: 2fe8c438^ 51ed6f69^ d4056584^"; $G -C "$H" rev-parse 2fe8c438^ 51ed6f69^ d4056584^
echo "== X0 (1), S0': git diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'"; $G -C "$H" diff --stat 2e6fee05 d4056584 -- . ':!docs' ':!prompts'; echo "(end)"
echo "== the same, --name-status"; $G -C "$H" diff --name-status 2e6fee05 d4056584 -- . ':!docs' ':!prompts'; echo "(end)"
echo "== git diff --stat d4056584 51ed6f69 -- . ':!docs' ':!prompts' (the code commit)"; $G -C "$H" diff --stat d4056584 51ed6f69 -- . ':!docs' ':!prompts'; echo "(end)"
echo "== git diff --stat 51ed6f69 2fe8c438 -- . ':!docs' ':!prompts' (the dispatch against the code commit)"; $G -C "$H" diff --stat 51ed6f69 2fe8c438 -- . ':!docs' ':!prompts'; echo "(end)"
echo "== git diff --stat 80804e75 2fe8c438 -- . ':!docs' ':!prompts' (07d's census tree against h)"; $G -C "$H" diff --stat 80804e75 2fe8c438 -- . ':!docs' ':!prompts'; echo "(end)"
echo "== git diff --stat 80804e75 d4056584 -- . ':!docs' ':!prompts' (07d's census tree against the parent)"; $G -C "$H" diff --stat 80804e75 d4056584 -- . ':!docs' ':!prompts'; echo "(end)"
echo "== module hashes (files in the tree)"
shasum -a 256 "$H/AdaptiveLevin/levin_quadrature.py" "$H/ComputeTargets/QuadSourceIntegral.py" "$H/LiouvilleGreen/three_bessel_integrals.py" "$H/LiouvilleGreen/bessel_phase.py" "$H/AdaptiveLevin/__init__.py" "$H/ComputeTargets/__init__.py" "$H/tools/filon_reference.py"
for f in AdaptiveLevin/levin_quadrature.py ComputeTargets/QuadSourceIntegral.py tools/filon_reference.py AdaptiveLevin/__init__.py ComputeTargets/__init__.py; do
  for c in 2e6fee05 80804e75 d4056584 51ed6f69 2fe8c438; do echo "$f at $c: $($G -C "$H" show $c:$f | shasum -a 256 | cut -c1-64)  blob $($G -C "$H" rev-parse $c:$f)"; done
done
echo "== __pycache__ in the tree (expected none)"; find "$H" -name __pycache__ -not -path '*/.git/*' | head; echo "(end)"
echo "== python"; "$M/venv/bin/python" -B -c "import sys; print(sys.version)"
echo "== load"; uptime
