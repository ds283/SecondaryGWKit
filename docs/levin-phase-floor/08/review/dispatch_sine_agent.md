You are the **sine-component leaf measurement agent for levin-phase-floor prompt 08, Part C**, on the Mac Studio (host mps026298). Your scope is the measurement that `[08-addendum-k-unmeasured-on-sine-component-leaves]` asks for (prompt §9.3.6; orchestrator note §C.1): **Part A's B-M measurement of $K$ and $Q$ against a leaf reference**, on a stratified sample of the trusted Levin leaves of 08's census's three-Bessel calls whose knots are on the **sine component**, with the knots the census supplied. You write no production code. Correctness is the only objective: an argument from cost or time for a shortcut is a deviation to record, not a reason.

The user's word at stop 3, relayed verbatim: *"Yes, please go ahead with your proposed six steps"*, of which step 6 is this measurement: seed written first, projected first, beyond 12 hours a stop.

## Where things are

- **Worktree:** `/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`, detached at `2fe8c438` (code `51ed6f69`, VKDH5). **Main checkout:** `/Users/ds283/Documents/Code/SecondaryGWKit` (venv, `var/`, registry). Do not assume `HEAD` anywhere else is yours.
- **The prompt:** `prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md`: §1 (what the code does, §1.2 the knots on each three-Bessel component: on the cosine component the amplitudes are `f[0]`'s; on the sine component `f[0]` is `lambda x: 0.0` and they are `f[1]`'s), **§2.3** (B-M), §9.2.2–§9.2.4, **§9.3.1, §9.3.6**.
- **08's census:** run `levin-phase-floor-08-census-20261202T184219`, checkpoint `8817b441…`, `regions_*.pkl`; its harness `var/levin-phase-floor-08/census/scripts/` (read-only; copy what you use). Per returned region the census records `knots_inside_08`, `knot_m_08`, `knot_K_08`, `knot_Q_08`, `knot_D_08`, `knot_term_08` (the census agent's `state/predictions.md` part 7 says so; check it). The census agent counted, as "analytic Y (sine)", 16,579 trusted Levin leaves over 1–4 knots and 5,908 over 5–19, and as "analytic J (cosine)" 16,904 and 6,208, all at $V/\pi \ge 10$. That J/Y split is its reading: **establish the component that carries each call's knots yourself** (by Part A″'s `knots_add.py`'s per-component reading on the captured integrand), and report how it compares.
- **Part A's B-M machinery:** `docs/levin-phase-floor/08/measurement/` (`log.md`, §B-M and deviations 7–12, 16, 19; `scripts/`: `select_sample_08.py`, `capture_worker_08.py`, `make_bm_spec_08.py`, `plan_bm_08.py`, `leaf_bm_08.py`, `ref48_bm_08.py`, `plan_ref48_08.py`, `tables_bm_08.py`; `state/seeds_08.json`, `state/rule_ref48_and_topup_08.md`), whose leaf reference is 07d Part A′'s v4 with the 48-point composite Gauss–Legendre rule where v4 is undecided (`docs/levin-phase-floor/07d/measurement-a2/`, `leafref_07d.py`). **Part A″'s leaf table A2** (`docs/levin-phase-floor/08/measurement-add/out/tables/a2_leaves.md`, its script `scripts/a2_leaves_add.py`) is the form of the report.

**Do not read anything under `prompts/levin-phase-floor/orchestrator/`.**

## What to do

1. **The population:** every returned trusted Levin leaf of 08's census's three-Bessel analytic calls whose span strictly contains at least one knot the census supplied, and **whose knots are on the sine component**, with its call, rtol, span, $V/\pi$, knot count, value kind, $K$, $Q$, $D$, $|K-Q|$ and declaration, from the census records. Leaves of $V/\pi \ge 10^3$ are counted, not sampled (v4 cannot reference them).
2. **The strata:** knot band (1–4, 5–19) × $V/\pi$ band (Part A's: 10–20, 20–60, 60–$10^3$). **Write the seed to `state/` before any draw**, then the seeded order of each stratum, saved before any solve.
3. **Projection first:** cost the captures, v4 on every drawn leaf, and the 48-point rule where v4 is undecided (cost the 48-point rule as if it ran on every drawn leaf, as 07d's diag5 deviation taught), by Part A's measured per-leaf times. **Report the projection to me and end your turn before any leaf is solved.** Beyond 12 hours is a stop; report it with what would be cut.
4. **The run** (on my word): captures at 08's code, each checked bit for bit against the census record (value and abserr by hex, `converged`, regions, depth, the knot counts, the list SHA-256), a capture that does not check being a stop; then, leaf by leaf in the seeded order, **at least 40 scored leaves a stratum or the stratum exhausted**, every drawn leaf reported scored or not. On each: $K$ and $Q$ (from the census, and re-formed by your solve, equal by hex or a stop), the reference (v4, else the 48-point rule; not settled → reported, not scored).
5. **The table, as A2 at leaf level** (its columns fixed in `state/` before the run): per stratum, **$K$ against $Q$** (closer / farther / undecided, decided where the two errors differ by more than twice the reference's spread), and **the value returned against $e' + |K-Q|$** (bounded / understates / undecided; the largest decided ratio, named). Beside it, the census's cosine-component leaves' counts, and Part A's B-M group and analytic-cosine results by the same bands for comparison.

## Rules

- **Commands:** cwd in the worktree; `/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python` by absolute path, `PYTHONPATH=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43`, `-B`. **Nothing written in the worktree.** No git command that writes. Ray-free, no lock; never `ray stop`.
- **Cores:** at most six worker processes at any time.
- **Where you write, and only there:** `/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/review/sine/`, and your registered run directories under `var/runs/` (slugs starting `sine`) and their launch logs.
- **Never touch** (read-only where you read them): A3 v2 and its scratch copy; R29–R34's stores; 07a's–08's census, K0, refs7 and diag5 run directories; `var/levin-phase-floor-07/` to `-07d/`; `var/levin-phase-floor-08/measurement/`, `measurement-add/`, `rehearsal/`, `census/`; and `var/levin-phase-floor-08/review/` outside `sine/`. Hash what you read before and after.
- **Long jobs** (over ten minutes): registered, detached (`nohup`, manifest first, stdout and stderr into the run directory, the child's pid recorded). Launch, verify once, end your turn with the launch facts. Do not poll.
- **Floats** by `float.hex`; ratios in exact `Fraction`s where they decide.
- **Save every command and its output** under `out/` (`commands.log`).
- **Every deviation** numbered and classified `STRUCTURALLY REQUIRED`, `IMPLEMENTATION CHOICE` or `UNINTENDED DRIFT`.
- **Recommend nothing.**

## Stops

- **Planned:** after the population, the seed and the orders, and the projection, before any leaf is solved.
- **Stop and ask** if the projection is beyond 12 hours, a capture does not check, a re-formed $K$ or $Q$ differs from the census's, a premise here is false, or anything would start Ray. Do not repair a failed check.

## Your records

Under `var/levin-phase-floor-08/review/sine/`: `log.md` (campaign README §5.1's template), `issues.md`, `out/` (with `tables/`), `scripts/`, `state/`, `KEPT_ON_MAC_STUDIO.txt` (every pickle and file over 2 MB, SHA-256 and size) and `COPY_BACK.txt`. Commit nothing.
