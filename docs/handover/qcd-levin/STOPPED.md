# handover prompt 26 — stopped at §7 (reference scatter), 2026-12-18T04:30Z, Mac Studio

**The stop.** §7: "a reference's readings disagree beyond its own scatter in more than a quarter of the calls".
`state/rules_refs.md` A5 (fixed before the reference run) reads it as: the reference does not **count** (its scatter
exceeds the call's declared abserr) in more than a quarter of the calls, counted separately for calls with four
readings and with two. `logs/score26.out`:
- four readings (QAWO and FCC at 1 and 2): 81 calls, 1 does not count (1.2%);
- two readings (FCC at 1 and 2 only, the calls above $2\times10^8$ cycles whose QAWO was projected over 3,600 cpu-s):
  32 calls, **18 do not count (56%)**. Over all 113 calls: 19 (17%).

The 18 are all in the lowest sub-interval (from $4.25\times10^7$ down to $z_{\rm response}$), at $5\times10^8$ to
$4.7\times10^{10}$ cycles. Their scatter is 1.2 to 10.9 times the call's declared abserr, 0.2% to 6.5% of the value,
and $4\times10^{-6}$ to 2.5 times the call's request. FCC at resolutions 1 and 2 is all `tools/filon_reference.py`
offers (`RESOLUTIONS = (1, 2)`); a third resolution is a change to `tools/`, outside this prompt's writes. QAWO for
those 18 is projected at 1,258 cpu-h (2.6 to 260 cpu-h a call, median 40.6).

**Where everything stands.** Read-only and Ray-free throughout; after-checks pass (`gate/inputs_sha256_after.txt`
equals before; `git status` clean; no `__pycache__`; no write outside `var/handover-26/` and its two run directories;
no Ray process). Done: the Gate; Part 1 (Q1, Q3, Q5, Q6, Q7 from the readings); the replay of 67 rows, every one bit
for bit (`handover-26-replay-qcd-20261218T003013`, done); the reference run, 113 calls, every capture re-run bit for
bit (`handover-26-refs-qcd-20261218T010722`, done, 3.1 h); the scoring (`out/score/`). Not written: `verification.md`,
`log.md`, `issues.md`, `KEPT_ON_MAC_STUDIO.txt`, `review.md`.

**What the scored results say, with the 19 non-counting references included as they are** (`logs/score26.out`):
- the 12 referenced failing calls: against their declared error 3 honest, 6 between, 3 dishonest; against their
  request 10 honest, 2 between; against their row's request 12 honest;
- the 101 converged calls: against their declared error 86 honest, 13 between, 2 dishonest; against their request 100
  honest, 1 between; against their row's request 101 honest;
- every one of the 12 rows' true total error, plus its unreferenced remainder, is within its request (largest 0.71 of
  it); P-26.2 holds for 12 of 12, P-26.3 for 12 of 12;
- reference (a) and (b) differ by more than (b)'s scatter in 71 of 113 calls (reported, as §3.2 says; (b) is the
  reference).

**Resolution (2026-12-18).** The user, after asking whether the stop was genuine or a matter of counting and whether it was
expected from `levin-phase-floor`, ruled *"Yes, proceed"*: the records were written with the stop reported as a limit
of the reference tool at these phases (log deviation 5). No QAWO was taken for the 18 (*"I don't think we can commit
1260+ CPU hours to those references"*).
