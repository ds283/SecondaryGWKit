#!/bin/bash
# refs8 record 00b: refs7's scripts used here, copied byte for byte into scripts/from_07d_refs7/ (00 failed: zsh did not split the list)
set -u
M=/Users/ds283/Documents/Code/SecondaryGWKit; R=$M/var/levin-phase-floor-08/review/refs8; R7=$M/var/levin-phase-floor-07d/refs7/scripts
FILES=(extract_refs7.py x1_capture_refs7.py check_capture_refs7.py hashes_refs7.sh refs_inputs_refs7.py refs_feats_refs7.py leafref_refs7.py refs_projection_refs7.py plan_refs_refs7.py launch_refs7.py one_reading_07d.py run_07d.py score_refs7.py kept_refs7.py)
(cd $R7 && shasum -a 256 "${FILES[@]}") > $R/out/scripts_07d_refs7_sha256_source.txt
for f in "${FILES[@]}"; do cp -p "$R7/$f" "$R/scripts/from_07d_refs7/"; done
(cd $R/scripts/from_07d_refs7 && shasum -a 256 "${FILES[@]}") > $R/out/scripts_07d_refs7_sha256_as_copied.txt
cmp $R/out/scripts_07d_refs7_sha256_source.txt $R/out/scripts_07d_refs7_sha256_as_copied.txt && echo "refs7 scripts: $(wc -l < $R/out/scripts_07d_refs7_sha256_source.txt) files, source == as copied"
cat $R/out/scripts_07d_refs7_sha256_source.txt
