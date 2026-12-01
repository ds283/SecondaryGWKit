#!/bin/sh
# levin-phase-floor 08 Part A: run one command from the worktree, its output to out/cmd/NAME.txt, logged in
# out/commands.log with its start, end and exit code. Usage: rec08.sh NAME CMD ARGS...
# prompt 08 addendum: copied from Part A's rec08.sh as rec_add.sh; O is the addendum's records directory.
O=/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement-add  # prompt 08 addendum
name=$1; shift
out=$O/out/cmd/$name.txt
[ -e "$out" ] && { echo "$out exists" >&2; exit 2; }
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
{ echo "# $start cwd $(pwd)"; echo "# cmd: $*"; } > "$out"
"$@" >> "$out" 2>&1
rc=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "# exit $rc at $end" >> "$out"
echo "$start $end exit=$rc $name :: $*" >> $O/out/commands.log
exit $rc
