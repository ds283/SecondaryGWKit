#!/bin/sh
# Usage: read_store.sh TREE(before|after|r35) STORE_NAME READING_NAME   -- the tool is the after tree's tools/store_value_diff.py (copied into before and r35).
TREE=$1; STORE=$2; OUT=$3
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
cd /Users/ds283/Documents/Code/SecondaryGWKit-cert24-$TREE || exit 1
PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --read $MAIN/var/datastores/$STORE.sqlite --out $MAIN/var/handover-24/readings/$OUT.jsonl.gz
