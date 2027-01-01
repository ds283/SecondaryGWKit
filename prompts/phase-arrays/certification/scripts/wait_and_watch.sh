#!/bin/bash
# phase-arrays prompt 02: wait for a build's driver to end (kill -0 on its pid), and once a minute
# append the resident memory (ps rss, KiB) of every descendant of that driver to a file: its own
# Ray processes and workers, and no other. Reads only; signals nothing but signal 0.
# Usage: wait_and_watch.sh PID SLUG
PID=$1; SLUG=$2
F=/Users/ds283/Documents/Code/SecondaryGWKit/var/phase-arrays-02/out/memory_$SLUG.tsv
printf 'time\tpid\tppid\trss_kib\tcommand\n' > "$F"
while kill -0 "$PID" 2>/dev/null; do
  ps -axww -o pid=,ppid=,rss=,command= | awk -v root="$PID" -v t="$(date '+%F %T')" '
    { p=$1; pp[p]=$2; r[p]=$3; c=$0; sub(/^[ \t]*[0-9]+[ \t]+[0-9]+[ \t]+[0-9]+[ \t]+/, "", c); cmd[p]=substr(c,1,100) }
    END { for (p in pp) { q=p; n=0; while (q != root && (q in pp) && n < 30) { q=pp[q]; n++ }
                          if (q == root) printf "%s\t%s\t%s\t%s\t%s\n", t, p, pp[p], r[p], cmd[p] } }' >> "$F"
  sleep 60
done
echo "driver $PID gone at $(date '+%F %T %z')"
