# Handover prompt 26 — issues found and not acted on

Proposed for the board by the orchestrator's records commit. Each one cites the outputs under `var/handover-26/`
(`docs/handover/qcd-levin/` once copied).

## I1 — `[26-depth-cap-unconverges-qcd-group-calls-whose-budget-is-met]` (proposed, new)

**What.** On QCD, 96 Q-a group calls report `converged` False for one reason: a leaf they return is untrusted at
`depth_max` = 20 (`AdaptiveLevin/levin_quadrature.py:6046–6058`). Their budget is met: abserr is $2\times10^{-8}$ to
0.771 of the request (median $1.6\times10^{-6}$).
- All are in the sub-interval below QCD's `T_LO` point ($z=4.25\times10^7$), and all are phase-limited.
- 76 of them make `total_converged` False in the 65 True→False rows.
- The 12 that were re-run have `num_untrusted_regions` 1–4 and `num_guard_at_depth_max` 0.
- In the same sub-intervals, 8 converged calls also reach depth 20, and 192 stop earlier
  (`logs/part3b_26.out`, `logs/score26_extra.out`, `out/q5_requests.txt` §1).

**Bears on.** `levin-phase-floor` G3's Q4 (iii), decided 2026-12-08 as "(a) a cost guard only, kept at 20". Its basis
was 08's census on A3 v2, where the cap held 1 call of 144,741. On QCD's rows it holds 96 calls of 10,327.

**Impact.** No value is wrong. 12 of the 12 referenced calls are honest against their row's request, and every scored
row is within its request (`verification.md` Q2, Q3). But `total_converged` is False on 76 QCD rows whose totals are
right.

**Next step.** The user's choice among `verification.md` Q8 (a)–(c). (c) is a production change to `AdaptiveLevin/`
with its own rehearsal pair.

## I2 — evidence for `[07b-large-raw-phase-calls-can-be-marginally-dishonest]` (a note, not a new issue)

**What.** It is the first time production has been seen doing what that issue expected. 5 group calls lie 1.4–7.9×
beyond their declared error:
- 3 are failing and 2 converged;
- their largest raw phase is $8.1\times10^9$ to $1.3\times10^{11}$ rad;
- all 5 are in the sub-interval below $4.25\times10^7$.

The issue said up to about 3× and "not seen in production".

**Measured against.** FCC-only references (route B at resolutions 1 and 2). Their scatter is 0.30–2.93× the declared
error on those 5, and 3 of the 5 count (`logs/score26.out`, the per-call table in `verification.md` §3.2).

**Impact.** Each is at most 0.025 of its request and 0.0023 of its row's request.

**The cause is not attributed.** The issue's guess is undeclared rounding of the large raw phase: at $10^{11}$ rad a
double's spacing is $1.5\times10^{-5}$ rad.

**Owner.** Error-bound completeness, which the issue was assigned to at `levin-phase-floor`'s close.

## I3 — `[26-route-b-cannot-settle-declared-errors-above-1e8-cycles]` (proposed, new; the reference-tools group)

**What.** On QCD group calls of $2\times10^8$–$4.7\times10^{10}$ cycles, `tools/filon_reference.py` route B has two
problems:
- **FCC** at resolutions 1 and 2 disagrees by more than the call's declared error in 18 of 32 calls. Its scatter is
  1.2–10.9× the declared error, and 0.2–6.5% of the value.
- **QAWO** is projected at 2.6–260 cpu-h per call (median 40.6) for those 18: 1,258 cpu-h in all.
- **Reference (a)** is the same Levin route at tighter tolerances. It repeats the production value to about
  $10^{-44}$, so it is no independent check there.
- **The upshot:** no affordable reference settles a declared error at these phases. Every reference does settle the
  call's request (`STOPPED.md`, `logs/score26.out`, `logs/score26_extra.out`).

**Related.** `[07d-v4-cannot-reference-high-v-levin-leaves]`, `[07d-route-a-qawo-cost-scales-with-k-and-span]` and
`[07d-leaf-reference-understates-its-own-error]`, all assigned to "Levin accuracy after `levin-phase-floor`", group
"reference tools".

**Impact.** It caused this prompt's §7 stop. Any honesty check at the declared-error level above about $10^8$ cycles
needs a better reference.

**Next step.** With the reference-tools group: a route-B reading whose cost does not grow with cycles and that settles
below the declared error. One option is FCC at a third resolution (`RESOLUTIONS = (1, 2)` today).

## I4 — `[26-tksourcesegment-getattr-recurses-when-unpickled]` (proposed, new)

**What.** `TkSourceSegment.__getattr__` (`ComputeTargets/TkSourceFunctions.py:1065`) reads `self._parent`. When
cloudpickle restores an instance, `__getattr__` is called before `_parent` is set, and it recurses until
`RecursionError`.

**Where seen.** Loading a captured phase-group call. `harness26.load_record` guards it for the duration of the load
only (log deviation 7).

**Impact.** No production path unpickles one. Any tool that captures and reloads calls whose integrand holds a
`TkSourceSegment` needs the same guard; `tools/filon_reference.py`'s `call_source` loaders are the likely next one.

**Next step.** A two-line guard in `__getattr__` for `_parent` and for dunder names, with a test that pickles one.
Not assigned.
