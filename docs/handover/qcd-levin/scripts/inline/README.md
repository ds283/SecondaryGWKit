Inline checks of handover prompt 26, run from `var/handover-26/` (the first three) or the main checkout (the last),
saved here after they ran with the text that ran. Each output is in `logs/`:
- `score26_extra.py` → `logs/score26_extra.out` (`python3 - <<EOF`, cwd var/handover-26);
- `verify_claims.py` and `verify_claims_b.py` → `logs/verify_claims.out` (the second appended with `tee -a`);
- `failing_all_qa.py` → `logs/failing_all_qa.out`, as
  `zcat < var/handover-26/out/groups_Q-a.csv.gz | grep -v '^#' | python3 -c "<the file's text>"` from the main checkout.
