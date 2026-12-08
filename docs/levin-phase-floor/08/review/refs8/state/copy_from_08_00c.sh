#!/bin/bash
# refs8 record 00c: 08 Part A's driver and launcher (cwd the worktree), copied byte for byte into scripts/from_08_measurement/
set -u
M=/Users/ds283/Documents/Code/SecondaryGWKit; R=$M/var/levin-phase-floor-08/review/refs8; V=$M/var/levin-phase-floor-08/measurement/scripts
mkdir -p $R/scripts/from_08_measurement
(cd $V && shasum -a 256 run_08.py launch_08.py) > $R/out/scripts_08_measurement_sha256_source.txt
cp -p $V/run_08.py $V/launch_08.py $R/scripts/from_08_measurement/
(cd $R/scripts/from_08_measurement && shasum -a 256 run_08.py launch_08.py) > $R/out/scripts_08_measurement_sha256_as_copied.txt
cmp $R/out/scripts_08_measurement_sha256_source.txt $R/out/scripts_08_measurement_sha256_as_copied.txt && echo "08 Part A's run_08.py, launch_08.py: source == as copied"
cat $R/out/scripts_08_measurement_sha256_source.txt
