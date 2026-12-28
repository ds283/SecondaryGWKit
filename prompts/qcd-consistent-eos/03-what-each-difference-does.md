# Prompt 03 — what each difference does

**Campaign:** [`README.md`](README.md) · **Board item:** **E4** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-28, at `da59a7a78`, at the user's request that day. Nothing is left to confirm before dispatch.
**Where it runs:** the laptop, in a worktree of its own (symlink the venv). No Ray, no store, no lock.
**Changes production:** no. It adds a measurement script, its output, a log and records. **Commits:** one.
**Comes before 04,** which compares the source integral on the two QCD cosmologies and needs to know what to attribute a difference to. **Recommended model:** Opus.

**What the user decides from it:** whether D2 (the form of $c_s^2$ below 10 MeV) stands now that its effect on $T$'s amplitude is known; whether D7's $\mu$ and the knot spacing are firm enough beside the differences they are used to measure;
and whether D6, a published paper's own $c_s^2$, is worth a cosmology.

---

## 0. What writing this prompt found

The plan check is [`plan-checks/chain.py`](plan-checks/chain.py), with its output in [`chain.txt`](plan-checks/chain.txt). It builds every variant and runs production's own functions on each. $T$ and $G$ were read at five $k$. **Start from it.**

1. **Every variant of §1 is accepted by the exact phase** at all 50 production $k$, in both sectors, at the junction depth given there.
2. **README's chain needs two of its steps split,** because each changes two things.
   - "The value of $g_s$ today" becomes 1a, $g_s$ (3.94 → 3.9309), and 1b, $g_\rho$ (3.38 → 3.3831). They act on opposite sides of 10 keV.
   - "The treatment below 10 MeV" becomes 4, $w$, and 5, $c_s^2$.
3. **The error in $g_s$ today is a step at 10 keV.** `QCD_EOS` returns 3.94 below it and its own fit gives 3.9310 just above. $T(z)$ steps there by 7.6e-4 and $H$ by 2.0e-3, and $H$ is 0.15 % high at every earlier time.
4. **Step 4 changes neither $H$, $T$ nor $G$.** $w$ enters none of their equations. It enters the source, through the weights $(5+3w)/3(1+w)$ and $2/3(1+w)$.
5. **Step 5 is the largest change to $T$: its amplitude falls by 7.5 %,** at every $k$ inside the horizon by 2 MeV. D2 was decided on the phase alone, 31 rad at $k = 10^6$/Mpc. The size follows from the friction term, which integrates to
   $\sqrt{\rho+p}$ if $c_s^2 = dp/d\rho$ and to $\sqrt{sT}$ if it is the plasma's. The two are equal above 10 MeV, and today their ratio is $\sqrt{g_\rho/g_s}$, so the change in $\ln|T|$ is $\tfrac12\ln(3.3831/3.9309) = -0.0750$.
6. **How much belongs to "the fits made consistent" and how much to "the table" is partly a choice.** Two inconsistent fits can be made to agree in more than one way. Sharing the disagreement out as AUDIT §4 did, in place of as the table's fit does, moves
   5.4e-3 in $\ln H$ at 1 GeV and 2.6 % of $T$'s amplitude at $k = 2.449\times10^7$/Mpc from step 2 to step 3. **Only the sum of the two is fixed.** Q7 measures both ways.
7. **Production's phase cannot be subtracted between cosmologies as stored.** It is reduced afresh at every break point, so whole turns are lost, and $T$'s falls with time. `solution` takes the turns from $k\int c_s\,dz/H$ and $k\int dz/H$, from which the phases are never more than 0.15 rad away.

First sizes, as the change each step makes at fixed redshift:

| Step | $\ln H$, largest at eight $T$ | $\ln\lvert T\rvert$ at $k = 10^6$, $2.449\times10^7$ | $T$'s phase at $z = 10^8$, same $k$ [rad] | $\ln\lvert G\rvert$ at $z = 10^8$, same $k$ |
|---|---|---|---|---|
| 1a $g_s$ today | −1.5e-3, everywhere above 10 keV | −3.1e-3, −2.9e-3 | 4.1, 1.0e2 | −1.5e-3, −1.5e-3 |
| 1b $g_\rho$ today | none above 10 keV | 0, 0 | 0, 0 | 0, 0 |
| 2 the fits agree | +1.2e-2 at 0.18 GeV | +1.2e-3, +3.1e-2 | −0.09, −2.3 | +2.4e-4, −1.1e-3 |
| 3 the table | −6.0e-3 at 1 GeV | −5.5e-4, −1.1e-2 | −0.02, −0.5 | −2.0e-5, +1.1e-3 |
| 4 $w$ below 10 MeV | 0 | 0, 0 | 0, 0 | 0, 0 |
| 5 $c_s^2$ below 10 MeV | 0 | −7.5e-2, −7.5e-2 | 31, 7.6e2 | 0, 0 |

After 10 keV step 1b takes over the phases: 2.1e5 rad in $T$ by $z = 0.1$ at $k = 10^6$/Mpc.

---

## 1. What to measure

### 1.1 The variants

They live in the measurement script and are **never registered**. Each is a plain `LambdaCDM_GenericEOS`, so `BackgroundModel` splines its derivatives, as it does `QCD_Cosmology`'s. 02a's exact derivatives belong to variant 5 alone and would be wrong on 3 and 4.

| Variant | Equation of state | Changes | Break temperatures declared | Junction [e-folds] |
|---|---|---|---|---|
| 0 | `QCD_EOS`, as shipped | — | its four | 5 |
| 1a | 0 with $g_s = 3.9309$ below 10 keV | $g_s$ today | its four | 5 |
| 1b | 1a with $g_\rho = 3.3831$ below 10 keV | $g_\rho$ today | its four | 5 |
| 2 | 1b's $g_\rho$, $g_s$ put through the table's own fit: its temperatures, errors, knots, $\mu$, $\nu$ | one pressure function above 10 MeV, so the two agree | 2 MeV, where the old $w$ is clamped | 6 |
| 3 | the table through that fit, with `QCD_EOS`'s formulas for $w$ and $c_s^2$ | the data, and nothing else | 2 MeV | 6 |
| 4 | 3 with $w$ from conservation of energy and entropy | $w$ below 10 MeV | none | 6 |
| 5 | `QCD_Consistent_EOS`, as shipped, splined | $c_s^2$ below 10 MeV (D2) | none | 6 |
| R | `QCD_Consistent_Cosmology`, as registered | exact derivatives and their grid | none | 6 |

Beside the chain:
- **2e:** 2 with equal weights on $g_\rho$ and $g_s$ and no trace-anomaly rows (§0 item 6).
- **The construction:** 5 with $\delta$ = 0.05 and 0.2 in place of 0.1, and with $\mu$ = 0.01 and 0.1 in place of 0.03.
- **Abe, Tada and Ueda** (arXiv:2010.06193): 0 with $c_s^2 = dp/d\rho$, $p = Ts - \rho$, from both fits. Above 2 MeV only, where `QCD_EOS` itself uses that $p$. The slope of $g_\rho$ is differentiated from the fit's formula: a differenced one steps where the stencil changes, and the exact phase refuses it.

### 1.2 How they are compared

- **At fixed redshift, never at fixed temperature.** The redshifts are set once, from `QCD_Cosmology`, and every variant is read at those.
- $\ln H$, `wBackground` and `wPerturbations` on at least 1000 redshifts, uniform in $\ln(1+z)$, from $z = 0.1$ to where $T$ = 1 TeV. Report the largest change of each step and the temperature it is at, over five bands: below 10 keV, to 10 MeV, to 0.1 GeV, to 1 GeV, above.
- $T$, $G$ and the exit times at the **50 production $k$**. $T$ is normalised to 1, 5 e-folds outside the horizon in its own cosmology, as production does. $G$ has one source per $k$, at 0.9 of `QCD_Cosmology`'s redshift 3 e-folds inside.
- For $T$ and $G$: the change of phase [rad] and of $\ln$ amplitude, at $z = 10^8$, $10^6$, $10^4$ and $0.1$, and just below 4 e-folds inside. A $k$ not yet inside by a redshift is left out there, and counted.

### 1.3 The script

`prompts/qcd-consistent-eos/measure_chain.py`, writing `measure_chain.txt`. Take what it needs from `chain.py`; the plan check and its output stay as they are. Set a background up once per process. The plan check's run is mostly the solves that show what is refused, so give that a process pool
of its own part and run the parts one after the other. The table's download, its SHA-256 and "do not commit it" are as in [01](01-the-consistent-equation-of-state.md) §1.1.

---

## 2. Questions this prompt must answer

The log opens with these answers, each a number beside its prediction. **Q1 to Q3 say whether the rest can be trusted, so check them first.**

| # | Question | How | Prediction |
|---|---|---|---|
| Q1 | Do the chain's ends meet the registered cosmologies? | 0 against `QCD_Cosmology`: $H$, $w$, $c_s^2$, $T$ and $G$. 5 against R: $T$ and $G$ | 0: identical. 5 to R: at most 6.8e-8 of $T$'s envelope and 1.0e-9 of $G$'s |
| Q2 | Is any variant refused? | `accept`, both sectors, 50 production $k$ and the 49 between; give the deepest bisection and the largest condition number | none of 198 for each |
| Q3 | How far can each variant's $T$ be trusted? | 02's Q3, $T$ on the exact phase against its own equation, at five $k$, for every variant. The change from 3 to 4, which should be zero, is a second measure of the noise | 0: 2.1e-9. 5: 7.0e-8 at $3\times10^8$. The others: not measured. 3 to 4: 2.4e-7 rad and 9.0e-8 at most |
| Q4 | **What does each step do to $H$ and to the exit times?** | §1.2 | §0's table; $\ln(1+z)$ at exit by at most about 6e-3 |
| Q5 | **What does each step do to $T$ and to $G$?** Which is largest, in amplitude and in phase, before and after 10 keV? | median and largest over 50 $k$, and the $k$ of the largest | in amplitude: step 5 for $T$. In phase: step 5 for $T$ and 1a for $G$ above 10 keV, 1b for both by $z = 0.1$. Steps 2 and 3 matter for $k$ above about $10^7$/Mpc |
| Q6 | **What does the fits' disagreement itself do?** It is the question this campaign was opened on | step 2, and 2e in its place; and the largest $\lvert w_{\rm Background} - w_H\rvert$ on 0, 1b and 2, with $w_H$ from the variant's own $H$ | on 0, 0.032 near 0.145 GeV and 0.034 near 0.16 MeV. On 2 the first is gone and the second stays |
| Q7 | How much of steps 2 and 3 is choice? | 2e less 2, in $H$, $T$ and $G$, beside each step and their sum | up to 5.4e-3 in $\ln H$ and 2.6e-2 in $\ln\lvert T\rvert$: as large as the steps |
| Q8 | **What does D2 decide?** | step 5, against $\tfrac12\ln(g_\rho/g_s)$ today for every $k$ more than 3 e-folds inside at 2 MeV; and the $k$ below which it fails | $-0.0750$, to 1e-3. At $k = 10^5$/Mpc, which enters while the neutrinos decouple, −0.076 |
| Q9 | What does $w$ do, which $H$, $T$ and $G$ do not see? | the change in $\ln$ of the source's two weights, on Q4's redshifts, for each step and the whole chain | step 4 near 0.16 MeV: +0.9 % and +2.6 %. The chain at 0.18 GeV: about +0.6 % and +1.7 % |
| Q10 | Is the construction firm beside what it measures? | $\delta$ and $\mu$, in $H$, $T$ and $G$, as a fraction of steps 2 and 3 together | $\ln H$: 9.4e-4 at 50 GeV for $\mu$, 1.7e-4 at 0.144 GeV for $\delta$. $T$'s amplitude: at $2.449\times10^7$, 1.9e-2 for $\delta$ = 0.2, **as large as the two steps together** (2.0e-2), and 2.4e-3 for 0.05 |
| Q11 | What would a paper's own $c_s^2$ do? (D6) | Abe, Tada and Ueda's against 0 | $c_s^2$ +0.031 at 0.145 GeV; $\ln\lvert T\rvert$ −1.0e-2 to −3.2e-2; phase 0.02 rad at $10^6$ and 8.4 at $3\times10^8$ |

**After the table of answers,** one paragraph in plain words: what the inconsistency in `QCD_Cosmology` does, what else changes between the two cosmologies, and which of the differences the source integral of 04 should be expected to see. State separately what was measured and what is inferred.
$T$ enters the source squared, but a change in $T$ below 10 MeV reaches only the part of the integral that comes from there, and 03 does not measure that part.

---

## 3. Acceptance

1. Q1 as predicted: 0 identical, and 5 to R within a factor of 1.5.
2. Q2 finds no refusal.
3. The steps of each quantity sum to "0 to 5" at every redshift and $k$, to rounding. This guards the bookkeeping: a lost turn of phase shows here only if it is lost in the sum, so also check that every phase is within 1 rad of $k\int c_s\,dz/H - \pi/2$ or $k\int dz/H$.
4. Every other answer is within a factor of 1.5 of its prediction, or the difference is explained. **None of the sizes is a pass condition** (README §5).
5. The diff touches only `prompts/` and `docs/OPEN_ISSUES.md`, so no test root is affected. `black --check` is clean. The table's rows are not in the diff.

## 4. Stop and ask if

- the exact phase refuses a variant of the chain. Do not smooth it, move its junction or loosen a tolerance to get it through;
- Q1 fails, or Q8 is off by more than 1 % of its value at a $k$ above $10^7$/Mpc. Either means the chain does not measure what it says;
- anything needs a change outside `prompts/`.

A refusal beside the chain (2e, a $\delta$, a $\mu$, Abe et al.) is reported and the variant left out at that $k$.

## 5. The log and the commit

`logs/03-what-each-difference-does.md`, in README §4's format, answers first. AUDIT gets a new section with the chain's table and Q8's; §4 to §6 stay as measured. Their "fits made consistent" row is 2e, and the log says so. The commit also holds the script, its output, and the records: the board
(E4 and the row for 03), README §3's row, `prompts/INDEX.md`, and `docs/OPEN_ISSUES.md` if an issue is opened, narrowed or closed. `[00-the-g-rho-and-g-s-fits-disagree]` stays open until 04. Do not push.

**Hand to 04:** the size of each step for $H$, $T$, $G$ and the source's weights, in the bands and at the $k$ its comparison will read; which steps act at which redshift, so that a cut in source redshift can separate them; and the floor of Q3 below which a difference means nothing.
