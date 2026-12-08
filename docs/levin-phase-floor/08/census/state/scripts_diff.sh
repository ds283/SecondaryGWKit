#!/bin/bash
# levin-phase-floor 08 census agent: every change to the harness, against 07d's copy (docs in the tree, read only)
D=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43/docs/levin-phase-floor/07d/census/scripts
C=/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/census/scripts
diff -ruN "$D" "$C"
echo "# diff rc $?"
