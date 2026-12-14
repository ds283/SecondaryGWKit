# Log 16 — A prototype of the exact non-oscillatory phase, measured against the Liouville–Green fixes

**Prompt:** prompts/handover/16-exact-phase-prototype.md, read at the dispatch SHA `fdf0cb70`. Its §6 amendment, the
arm $K_c$, was read from the main checkout read-only, at `812c9695` on `handover-remedial`.
**Commit:** none (dispatch rule 1). The orchestrator commits after review.
**Model:** Claude Opus 5.5, in a Claude Code session on the laptop, as a dispatched sub-agent. It worked in the worktree
`../SecondaryGWKit-handover-16`, on `handover-16-exact-phase` at `fdf0cb707af4aad3a065fcc9b653ce83b19ce59f`, which
was the same at the start and at the end.
**Date:** 2026-12-14 (about 09:35–10:55 UTC).
**Result:** COMPLETE WITH DEVIATIONS. No §5 stop arose.
- **Acceptance items 1–6 hold.**
- **Every `terms.md` reading is reported as it came out**, in
  [`docs/handover/EXACT-PHASE-PROTOTYPE.md`](../../../docs/handover/EXACT-PHASE-PROTOTYPE.md) §8.
- **Nothing is recommended.**

## Timeline (UTC)

- **About 09:35:** dispatch, then the Gate (below).
- **09:41: the §6 amendment ($K_c$) reached this session.** No script had run yet, so it came before any $K$ run
  (deviation 1).
- **09:51–09:58:** `s01_references.py`, then `s02_control_and_Lx.py`, twice (deviation 3). The references and the
  control hold.
- **10:00:45: `terms.md` written, before any $K$ or $K_c$ run.** It holds $K_c$'s two readings as well, since the
  amendment arrived first and no addendum was needed. Recorded here before the first $K$ run:
  - **mtime** `2026-12-14 10:00:45.801570060 +0000`;
  - **SHA-256** `d694181c7b37336f8b4b084fece1866d76ee62c1133a2004dfb29a64bc611719`.
  - It was not changed afterwards. The same SHA-256 and mtime were checked at the end.
- **10:02 and 10:03:** two single-cell trial runs of `s03_K.py`, $T$ at $w = 2/9$, first at $x_s = 10^2$ and then at
  $10^4$. These are the first $K$ runs. Two settings changed between them (deviation 6).
- **10:05–10:40:** the full $K$ run, `s03_K.py`, 2091.1 s.
- **10:06 and 10:08:** two single-cell trial runs of `s04_Kc.py` ($T$ and $G$ at $w = 2/9$). These are the first $K_c$
  runs. They overlapped the full $K$ run (deviation 9).
- **10:40:** the full $K_c$ run, `s04_Kc.py`. It crashed at its first cell on an overflow, was fixed (deviation 7), and
  was re-run: 8.9 s.
- **10:41–10:43:** `s05_lcdm.py`. It crashed on a `brentq` argument (deviation 7) and was re-run: 81.8 s.
- **10:42:** `s06_readings.py`.
- **10:43:** `s01` re-run (deviation 8).
- **10:43–10:45:** the review's two cells re-run (below).
- **About 10:48:** `s07_lcdm_schwarzian.py` (deviation 10).

**Wall time of the runs of record:** 10.0 + 52.2 + 2091.1 + 8.9 + 81.8 s, which is 37.4 min. With trials and re-runs,
about 45 min, inside the ~3 h budget.

## What shipped

Nothing is committed. Everything is under `docs/handover/exact-phase/`, plus
`docs/handover/EXACT-PHASE-PROTOTYPE.md` and this log.

**`scripts/`** (black-clean), with each script's SHA-256 at the end of the run:

| script | role | SHA-256 |
|---|---|---|
| `ep_common.py` | the stand-in, the reference, the arms' helpers, the records helpers | `ea27df8dd8b6545045485e7db926570dfe70c27d35bed55f5dc21527e7a74599` |
| `s01_references.py` | §2.1–2.2 checks, $x_{\rm prod}$ | `bb325e9bf78bf19669c231b72a13763728143cae3b90be27ce6045bead454ee8` |
| `s02_control_and_Lx.py` | the control, $L_x$, the present cost | `416cf0760c3c3bffada1d4ea3c8bc3cc9887eb1695c43be306bd151765bf11c0` |
| `s03_K.py` | $K$ | `d8963cb6febdb6347905fbfaa85c60b2ba10cb2cdc3ce9f536b1814778ecd079` |
| `s04_Kc.py` | $K_c$ and its fixed-point variant | `50b47e30e7e07335f79b236563dba3a21cad1d72e0b50909d734be404e165a05` |
| `s05_lcdm.py` | §2.6 on production's LambdaCDM | `079c5f21aae13255451c71790f80b916cac5fe4b72a8b51e036f60e6619bdd19` |
| `s06_readings.py` | `terms.md`'s readings and §3's tables, from the JSON outputs | `523f82003468bb2c8a99e4c2cd88e73c86e938fe4464942ee22a95062fa609b9` |
| `s07_lcdm_schwarzian.py` | the Schwarzian on LambdaCDM in the window | `04ad921796b37065203808a4030fa90ea5a4d61b185e0fe6d577868001491df6` |

**`out/`:** for each script, a `.txt` whose header names the script's and `ep_common.py`'s SHA-256, and a `.json`
whose `provenance` block does the same. The exceptions are `s07`, which writes only `.txt`, and `s06`, which also
writes `s06_tables.md`. `s05` and `s07` also name the SHA-256s of the scripts they import.

**Also:** `terms.md` and `issues.md`.

## The Gate

- **The checkout.** `HEAD` was `fdf0cb707af4…` on `handover-16-exact-phase`, and `git status --short` was empty.
- **No code moved.** `git diff --stat 5573c5e8 fdf0cb70 -- AdaptiveLevin ComputeTargets CosmologyModels LiouvilleGreen Quadrature config main.py`
  was empty.
- **The registry.** `./venv/bin/python -m runregistrykit list`, run read-only from the main checkout, showed no run
  `running` or stale: 100 done, 6 failed, 21 killed, 2 lost and 2 unknown. It was the same at 10:49.
- **The records directory.** `docs/handover/exact-phase/` was absent.

## Deviations from the prompt

1. **STRUCTURALLY REQUIRED — the §6 amendment, the arm $K_c$, arrived mid-task, at 09:41.** It came before any script
   had run, so before any $K$ run.
   - Its two readings went into `terms.md` itself, which did not yet exist, rather than into a dated addendum.
   - $K_c$ is reported beside $K$ in every table of the document.
   - The time budget became ~3 h.
2. **STRUCTURALLY REQUIRED — the constant-$w$ backgrounds are stand-ins, not `BackgroundModel`.**
   - **Why.** No constant-$w$ cosmology exists under `CosmologyModels/`, and adding one would change production.
   - **What they are.** `ep_common.ConstWModel` carries `ModelFunctions`' names in closed form, and production's
     `CumulativeTable`s through `ComputeTargets/tests/test_gk_wkb_phase._attach_tables_from_integrands`.
   - **What else it carries.** One extra attribute, `d3_wPerturbations_dz3`, which production does not have. $L_x$'s
     `dlnM_dz` and $K$'s $L_x$ start need it.
   - **Checked.** It agrees with the closed forms at $\le 7\times10^{-15}$ (`s01`).
3. **IMPLEMENTATION CHOICE — the control's four-figure comparison.**
   - **What happened.** `s02`'s first run compared the two values rounded to four figures as strings, and printed
     "CONTROL HOLDS: False". The only failing entry was $T$ at $w = 1/9$, with fit 0.15625013 against prediction
     0.15625. That is a rounding-boundary artefact: "0.1563" against "0.1562", with agreement $8.5\times10^{-7}$.
   - **What acceptance item 3 asks.** §0's coefficients, which exist only at $w$ = 2/9, 1/5 and 1/3. All of them
     agreed in both runs.
   - **What changed.** The criterion became $|{\rm fit} - {\rm want}| \le$ half a unit in the fourth figure of
     ${\rm want}$, and `s02` was re-run (52.2 s). No value changed.
4. **STRUCTURALLY REQUIRED — $G$'s `dlnM_dz` error is scaled, not relative.** $G$'s `dlnM_dz` is the difference of two
   parts of size $\epsilon/(2(1+z))$, and vanishes identically at $w = 1/3$. Its error is divided by $\epsilon/(2(1+z))$
   (`ep_common.dlnM_err`). $T$'s is relative, as the prompt says.
5. **IMPLEMENTATION CHOICE — the formulations of $K$ and $K_c$, stated in `terms.md` §1.**
   - **The variable.** Both work in $t = \ln(1+z)$, production's variable.
   - **$K$.** Kummer's equation for $y = \ln(\alpha/\alpha_{\rm lead})$ and $p = d\ln\alpha/dt$, with the phase residual
     $R$. It is written against production's own leading/correction split, so nothing large is differenced.
     - It is integrated by `scipy.integrate.Radau` with the analytic Jacobian.
     - L-stability was chosen so that the solver could damp the $2\theta$ mode. The measurement shows that it does not
       remove an admixture already present in the start data (§2.3 of the document).
   - **$K_c$.** The same equation, by collocation.
   - **The structurally required part.** $K_c$'s initial guess is $y_0 = -\ln 2$ where $Q_z \le A/4$, because
     $\sqrt{Q_z}$ does not exist there (below $T$'s turning point).
6. **IMPLEMENTATION CHOICE — two settings changed between the first $K$ trial cell (10:02) and the second (10:03),
   before the full run. This is a dated addendum to `terms.md` §1 and §4, which were not edited.**
   - **(a) The admixture fit is not on "every genuine solver point".** It uses at most 600 of them, every $j$-th in
     step order, over the same window $e^3 \le x \le x_s$. Each point needs the 40-digit reference, and a $10^4$ cell
     has about $10^5$ steps. The number used and the number available are both in `s03_K.json`
     (`admixture_points`, `admixture_points_in_window`).
   - **(b) The cost run is "best of three" only when one run takes less than 10 s.** Otherwise it is timed once.
   - **What they changed.** Neither changes any $\omega$, `dlnM_dz` or phase reading.
   - **What the first trial shows.** It fitted all 1610 points at $x_s = 10^2$, and printed the admixtures the full
     run gives with at most 600: 5.482e-06 from $L_z$'s data and 1.981e-08 from $L_x$'s, at both tolerances.
7. **IMPLEMENTATION CHOICE — two crashes in my scripts were fixed and the scripts re-run. Neither fix changed a
   value.**
   - **`s04_Kc.py`.** A failed interval's interpolated $y$ overflowed `math.exp`. It now uses `numpy.exp`, so the
     reading is reported as `inf`.
   - **`s05_lcdm.py`.** `brentq` refuses `rtol` below $4\varepsilon$, so `rtol` went from 4e-16 to 1e-15.
8. **UNINTENDED DRIFT — `s01` was re-run at 10:43.** It had been run before a later edit to `ep_common.py`, the
   addition of `dlnM_err`, so its output named an earlier `ep_common.py` SHA-256 (`c31a1555…`). It was re-run so that
   every output names the `ep_common.py` that is shipped. Its values are unchanged.
9. **UNINTENDED DRIFT — the two $K_c$ trial cells (10:06, 10:08, about 4 s each) ran while the full $K$ run was in
   progress.**
   - **What they could affect.** The $K$ cells being timed at that moment were $T$/$G$ at $w = 1/3$, whose cost
     ratios could be slightly perturbed.
   - **What they could not.** No reading other than wall time could change.
   - **Everything else ran alone,** including the full $K_c$ run, whose wall times are in the tables.
10. **IMPLEMENTATION CHOICE — two scripts beyond the prompt's list.**
    - **`s06_readings.py`** computes the readings and tables from the JSON outputs, so that the document's tables are
      regenerated rather than transcribed.
    - **`s07_lcdm_schwarzian.py`** records the measurement behind the document's §6 remark on why $L_x$ and $L_z$
      coincide on LambdaCDM in the window. That measurement was first taken by a scratch probe, which was deleted.
11. **IMPLEMENTATION CHOICE — reading 4 ("$L_x$ is $O(x^{-4})$") was not written blind.** $L_x$'s fits were computed
    in the same script as the control, before `terms.md`. `terms.md` §4 discloses this.
12. **STRUCTURALLY REQUIRED — on LambdaCDM (§2.6), $K$ runs from $L_z$'s data only, and $L_x$'s `dlnM_dz` is not
    formed.** Both need $w'''$, which LambdaCDM does not supply. §2.6 asks only for $\omega$ and phase differences, and
    $L_x$'s $\omega$ needs only $w''$.
13. **UNINTENDED DRIFT — §3's $K_c$ cost table was corrupted in the document, and the orchestrator replaced it from
    the script's own output.** *Added by the orchestrator, 2026-12-14, after the review.*
    - **What was wrong.** In `EXACT-PHASE-PROTOTYPE.md` §3, under a 7-column $K_c$ header, the rows were a second copy
      of the $K$ cost table above it, the first prefixed `KC|`. $K_c$'s cost at both tolerances was therefore missing
      from the document (prompt §6.4), and the review's check 6 failed on it. The prose around the table and
      `out/s06_tables.md` were correct.
    - **The correction.** On the user's ruling ("Yes, replace the table and make the records commit."), the
      orchestrator replaced the document's table, its header row and the 24 duplicated rows, with lines 255–272 of
      `out/s06_tables.md`, which `s06_readings.py` wrote: that table's own 11-column header, its separator and its 16
      rows, byte for byte. The script's `###` heading (line 253) was not copied; §3's heading and prose are unchanged.
      The document's 7-column header was not kept, because it does not match the script's rows.
    - **No number changed.** No script was re-run or edited, and no output was touched. The new rows are the script's
      output as written.

## Verification performed

- **The references** (`s01`): all hold.
  - $\nu$ from the code's $Q_z$ equals $3/2 + b$ and $1/2 + b$ in rationals.
  - The ODE residual is $\le 6.9\times10^{-61}$ and the Kummer residual $\le 3.1\times10^{-61}$, at 60 digits.
  - The reference against Hankel's expansion agrees to $\le 4.6\times10^{-42}$.
  - `analytic_Tk`/`analytic_Gk` against the reference agree to $\le 4.8\times10^{-14}$.
- **The control** (`s02`) holds: §0's coefficients to four significant figures (document §1).
- **`terms.md`** predates every $K$ and $K_c$ run. Its mtime and SHA-256 are above, and were unchanged at the end.
- **Both tolerances, side by side.** Every $K$ and $K_c$ reading is at both, and the two are side by side in
  `out/s06_tables.md`, `out/s03_K.txt` and `out/s04_Kc.txt`. The differences beyond the tighter band are in
  `out/s06_readings.txt` (32, document §7).
- **The review's cells re-run, 10:43–10:45:**
  - `s03_K.py --sector T --w 2/9 --xs 1e6`: 8 lines, all 8 identical to `out/s03_K.txt`, in 2 min 27 s;
  - `s04_Kc.py --sector T --w 2/9`: 146 lines, all 146 identical to `out/s04_Kc.txt` (`grep -F -x`), in 4.2 s.
- **Formatting.** `black --check docs/handover/exact-phase/scripts/`: every file unchanged.
- **The end state.**
  - `git status --short` lists only `docs/handover/EXACT-PHASE-PROTOTYPE.md`, `docs/handover/exact-phase/` and this
    log.
  - `HEAD` is unchanged.
  - Nothing was written to the main checkout, to `var/`, or to `../SecondaryGWKit-handover-14`.
  - No Ray process was started, no store was opened, and the lock was not touched.

## The review: commands to re-run

From the worktree root:

```bash
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s03_K.py --sector T --w 2/9 --xs 1e6   # K cell, both starts and tolerances
PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s04_Kc.py --sector T --w 2/9           # K_c cell, both tolerances
```

Each prints lines that must equal the corresponding lines of `out/s03_K.txt` and `out/s04_Kc.txt`, character for
character. They carry no wall times. The full runs are in the document's §9.

## Observations not acted on

1. **$K$ as an initial-value problem keeps its start error.** In every cell where the start data's error $\delta_s$
   exceeds the band, the $2\theta$ admixture equals $\delta_s$ to $2\times10^{-4}$ relative. The L-stable solver does
   not remove it. $K$ is exact at the hand-over only when $\delta_s$ is already below tolerance:
   - from $L_z$'s data, $x_s$ between $10^4$ (fails) and $10^6$ (holds) away from radiation;
   - from $L_x$'s, $x_s \gtrsim 10^3$.
2. **$K$'s step count explodes in some cells, and the mechanism is not established.**
   - **Where.** At `tol` = 1e-11 from $L_z$'s data at $x_s = 10^6$, 0.52–1.66 M steps; at 1e-10, $w = 1/9$, about
     65k. Also on LambdaCDM $T$ at $k = 10^5$ from $x_{\rm prod}$: 628,035 steps at 1e-11.
   - **A proposal.** An admixture $a$ in $y$ appears in $p$ as $2\alpha a \approx 2mxa$. Under an absolute tolerance on
     $p$, the error controller may then resolve the mode rather than damp it.
   - **Not tested:** a relative or scaled tolerance on $p$, or a state without $p$.
3. **$K_c$'s splitting rule makes its conditioning worse.**
   - **The mechanism.** With no boundary condition, the collocation Jacobian's near-null space is the linearised
     $2\theta$ mode. It becomes resolvable when $2\omega L$ is small, so bisection, which lowers $L$, raises the
     condition number: about 670 at $2\omega L \approx 42$, $6\times10^8$ at 4, and $10^{13}$–$10^{16}$ below 1.
   - **The consequence.** $T$'s interval $9.415 \to 1$ is not accepted, and no bisection can help. $G$'s last interval
     ($2\omega L \approx 3.3$–$4.2$) is accepted.
   - **Not tested:** a boundary condition, or matching to the IVP near the turning point.
4. **The fixed-point variant** converges where $2\omega L \ge 280$, stalls at 34–42, and leaves the logarithm's
   domain at $\lesssim 4$.
5. **On production's LambdaCDM, `[14-…]`'s $x^{-2}$ term is second order in $\Omega_m/(\Omega_r(1+z))$ in the
   hand-over window.** The first-order term cancels in the Schwarzian, since $\{1/s, s\} = 0$ (`out/s07`). So $L_x$
   and $L_z$ coincide there, and production's error in the window is the radiation $-1.5/x^4$. The $x^{-2}$ term acts
   near $x_{\rm prod}$, where $L_z$'s accumulated phase departs by $9\times10^{-8}$ rad. QCD was not run.
6. **$K$'s phase over production's span differs between its two tolerances** by $10^{-10}$–$10^{-7}$ rad, more than
   $K_c$'s ($\le 2\times10^{-18}$) or $L_x$'s.

`issues.md` proposes the narrowing of `[14-…]` and the $G$ issue. The orchestrator opens them on the board.

## State handed to the next prompt

- **Nothing is committed.** The records, this log and the document are uncommitted in the worktree, for the
  orchestrator's review and records commit: the board's row and item for 16, `[14-…]` narrowed, the $G$ issue opened,
  and `docs/OPEN_ISSUES.md`.
- **Prompt 14's worktree** was not read, modified or touched.
