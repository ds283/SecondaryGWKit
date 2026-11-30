#!/bin/bash
# levin-phase-floor 07d section 6 (census agent): the harness is 07c's census harness, byte-identical to the copy that ran on the Mac Studio.
set -u
D=/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7/docs/levin-phase-floor/07c/census/scripts
V=/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/census/scripts
C=/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/census/scripts
echo "== diff -r (docs in the tree) (07c's Mac Studio copy)"; diff -r "$D" "$V"; echo "rc $?"
echo "== diff -r (docs in the tree) (07d's copy, before any change)"; diff -r "$D" "$C"; echo "rc $?"
echo "== file counts"; (cd "$D" && find . -type f | wc -l); (cd "$V" && find . -type f | wc -l); (cd "$C" && find . -type f | wc -l)
echo "== sha256 of every file, 07c's Mac Studio copy"; (cd "$V" && find . -type f | LC_ALL=C sort | xargs shasum -a 256)
echo "== sha256 of the list, each copy"
for x in "$D" "$V" "$C"; do (cd "$x" && find . -type f | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256 | sed "s|-|$x|"); done
