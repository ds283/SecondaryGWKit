#!/bin/bash
# levin-phase-floor 07d diag5 (new in diag5): copy every source script diag5 uses or reads as a precedent, byte for byte,
# into diag5/scripts/<from_*>/, and record each source's and each copy's SHA-256 (out/scripts_sha256_{source,as_copied}.txt).
# Refuses to overwrite a copy.
set -eu
V=/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d
D=$V/diag5
S=$D/scripts
pairs=()
add() { pairs+=("$1|$2"); }
for f in replay_07d.py replay_a2.py variant_loader.py leafref_v4.py prov.py leaf_a2.py decl93_a2.py probe_v4_cost.py checkrepro_a2.py; do
  add "$V/measurement-a2/scripts/$f" "$S/from_07d_a2/$f"; done
for f in ref48_add.py probe_cost_add.py dissect_b.py check_b_region.py quarter_b.py; do
  add "$V/measurement-a2/addendum/scripts/$f" "$S/from_07d_a2_addendum/$f"; done
for f in worker.py prov.py; do add "$V/census/scripts/$f" "$S/from_07d_census/$f"; done
add "$V/review/final/scripts/newly_unconverged.py" "$S/from_07d_review/newly_unconverged.py"
for f in rec.sh hashes_refs7.sh x1_capture_refs7.py check_capture_refs7.py launch_refs7.py run_07d.py; do
  add "$V/refs7/scripts/$f" "$S/from_refs7/$f"; done
add "$V/refs7/scripts/rec.sh" "$S/rec.sh"
: > "$D/out/scripts_sha256_source.txt"
: > "$D/out/scripts_sha256_as_copied.txt"
for p in "${pairs[@]}"; do
  src="${p%%|*}"; dst="${p##*|}"
  mkdir -p "$(dirname "$dst")"
  if [ -e "$dst" ]; then echo "exists: $dst"; exit 1; fi
  cp -p "$src" "$dst"
  shasum -a 256 "$src" >> "$D/out/scripts_sha256_source.txt"
  shasum -a 256 "$dst" >> "$D/out/scripts_sha256_as_copied.txt"
done
if diff <(awk '{print $1}' "$D/out/scripts_sha256_source.txt") <(awk '{print $1}' "$D/out/scripts_sha256_as_copied.txt"); then
  echo "all ${#pairs[@]} copies equal their sources"
else
  echo "A COPY DIFFERS"; exit 1
fi
