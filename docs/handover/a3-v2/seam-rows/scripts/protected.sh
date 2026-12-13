#!/bin/bash
# handover prompt 15, acceptance item 5. usage: protected.sh
# sha256, size and mtime of every protected file: A3 v2's primary, four shards and sidecar; every file of
# the census's run directory (the checkpoint among them); every file of Part D's index (rows.jsonl, header.json
# among them). Read-only.
cd /Users/ds283/Documents/Code/SecondaryGWKit
line() { echo "$(shasum -a 256 "$1" | cut -d' ' -f1)  $(/usr/bin/stat -f '%z bytes  mtime %Sm' -t '%Y-%m-%dT%H:%M:%S%z' "$1")  $1"; }
echo "# A3 v2"
for f in var/datastores/handover-A3-v2-lambdacdm*; do line "$f"; done
echo "# Part D's index"
for f in var/levin-phase-floor-08/factfinding/state/index/*; do line "$f"; done
echo "# the census's run directory"
echo "# files: $(ls -1 var/runs/levin-phase-floor-08-census-20261202T184219/ | wc -l | tr -d ' ')"
for f in var/runs/levin-phase-floor-08-census-20261202T184219/*; do line "$f"; done
