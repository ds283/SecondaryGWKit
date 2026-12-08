#!/bin/bash
# levin-phase-floor 08 refs8 (new in refs8): each changed copy's diff against its source, into out/diff_<name>_refs8.txt
set -u
M=/Users/ds283/Documents/Code/SecondaryGWKit; R=$M/var/levin-phase-floor-08/review/refs8; S=$R/scripts; C=$M/var/levin-phase-floor-08/census/scripts
d() { diff "$1" "$2" > "$R/out/diff_$3_refs8.txt"; echo "$3: diff rc $? ($(wc -l < "$R/out/diff_$3_refs8.txt" | tr -d ' ') lines) $1 -> $2"; }
d $C/prov.py $S/prov.py prov
d $C/refs_common.py $S/refs_common.py refs_common
d $S/from_07d_refs7/x1_capture_refs7.py $S/x1_capture_refs8.py x1_capture
d $S/from_08_measurement/run_08.py $S/run_refs8.py run
d $S/from_08_measurement/launch_08.py $S/launch_refs8.py launch
for n in refs_inputs refs_feats leafref refs_projection plan_refs score; do d $S/from_07d_refs7/${n}_refs7.py $S/${n}_refs8.py $n; done
echo "## the copied harness against 08's census harness, every file (only prov.py and refs_common.py may differ):"
diff -rq $C $S | grep -v "^Only in $S" ; echo "# diff -rq rc (1 expected)"
cmp $S/one_reading_07d.py $S/from_07d_refs7/one_reading_07d.py && echo "one_reading_07d.py == refs7's"
