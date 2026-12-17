#!/bin/sh
# Usage: compare.sh NAME A B [pair]   (pair = "pairs" to give predictions.md P2's specs verbatim). Run at the after tree. Writes out/NAME.txt, out/NAME.json, out/NAME.exit
NAME=$1; A=$2; B=$3; PAIRS=$4
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
cd /Users/ds283/Documents/Code/SecondaryGWKit-cert24-after || exit 1
O=$MAIN/var/handover-24/certification/out; R=$MAIN/var/handover-24/readings
if [ "$PAIRS" = pairs ]; then
 PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --compare $R/$A.jsonl.gz $R/$B.jsonl.gz --pair 'key:TkWKBIntegration:rho_gauss_order=4->ep_kc_degree=24,ep_kc_tol=1e-11,ep_k_tol=1e-11,ep_junction_efolds=5,ep_junction_span=150.0,ep_top_efolds=2' --pair 'key:GkWKBIntegration:rho_gauss_order=4->ep_kc_degree=24,ep_kc_tol=1e-11,ep_k_tol=1e-11,ep_junction_efolds=5,ep_junction_span=150.0,ep_top_efolds=2' --pair 'row:IntegrationSolver:label=wkb-primitive,stepping=4->label=exact-phase,stepping=0' > $O/$NAME.txt 2> $O/$NAME.stderr; echo $? > $O/$NAME.exit
 PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --compare $R/$A.jsonl.gz $R/$B.jsonl.gz --json --pair 'key:TkWKBIntegration:rho_gauss_order=4->ep_kc_degree=24,ep_kc_tol=1e-11,ep_k_tol=1e-11,ep_junction_efolds=5,ep_junction_span=150.0,ep_top_efolds=2' --pair 'key:GkWKBIntegration:rho_gauss_order=4->ep_kc_degree=24,ep_kc_tol=1e-11,ep_k_tol=1e-11,ep_junction_efolds=5,ep_junction_span=150.0,ep_top_efolds=2' --pair 'row:IntegrationSolver:label=wkb-primitive,stepping=4->label=exact-phase,stepping=0' > $O/$NAME.json 2> $O/$NAME.json.stderr; echo $? > $O/$NAME.json.exit
else
 PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --compare $R/$A.jsonl.gz $R/$B.jsonl.gz > $O/$NAME.txt 2> $O/$NAME.stderr; echo $? > $O/$NAME.exit
 PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --compare $R/$A.jsonl.gz $R/$B.jsonl.gz --json > $O/$NAME.json 2> $O/$NAME.json.stderr; echo $? > $O/$NAME.json.exit
fi
