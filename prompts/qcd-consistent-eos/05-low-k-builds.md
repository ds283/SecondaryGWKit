# Prompt 05 — the two QCD cosmologies at low $k$

**Campaign:** [`README.md`](README.md) · **Board item:** **E7** · **Board:** [`IMPLEMENTATION_STATE.md`](IMPLEMENTATION_STATE.md)
**Written:** 2026-12-30, after 04, at the user's word of 2026-12-29: *"Yes, plan the low-k QCD builds once Part A finishes – indeed `k = 1E5/Mpc` may not be low enough."*
**Where it runs:** two builds on the Mac Studio, under the rehearsal lock; the rest on the laptop, Ray-free.
**Changes production:** no. **Changes tests:** no. **Commits:** one, of records, made on the laptop. The Mac Studio session commits nothing.
**Closes:** `[04-the-low-k-difference-has-no-store-behind-it]`, if the stores agree with the direct solution.
**Not to be launched without the user's word.**

04 found the largest difference between the two QCD cosmologies, 13 % in the source integral's late amplitude, at the lowest production $k$, 1e5/Mpc. No store holds a QCD $k$ below 2e6. This prompt builds two that do, and asks whether production gives what the direct solution says.

**What the user decides from it:** whether differences of this size at low $k$ are real properties of the two cosmologies as we solve them. That bears on which $c_s^2$ to trust below 10 MeV (D2), and on where the production range of $k$ should start.

## 0. What writing this prompt found

All from [`plan-checks/low_k.py`](plan-checks/low_k.py), output [`low_k.txt`](plan-checks/low_k.txt), with 04's direct solver at twice its steps. "Difference" is $\ln A$ on `QCD_Consistent` less `QCD_Cosmology`.

1. **1e5/Mpc is not low enough. Below it the difference reaches −0.36.** For $q=r=k$:

   | $k$ [1/Mpc] | 1e2 | 1.0e3 | 3.9e3 | 1.0e4 | 4.0e4 | 7.0e4 | 8.5e4 | 1.3e5 | 4e5 |
   |---|---|---|---|---|---|---|---|---|---|
   | difference | −0.10 | −0.11 | **−0.24** | −0.19 | **−0.36** | +0.05 | **+0.25** | −0.10 | 0.00 |

   Step 5, $c_s^2$ below 10 MeV, is nearly all of it. Step 4, the source's weights there, gives up to +0.02. The QCD transition and the table (steps 1a to 3) give at most 0.013.
2. **At the lowest $k$ the error is `QCD_Cosmology`'s.** Outside the horizon an adiabatic $T$ follows $(1+w)/(5+3w)$ and must return to 1.0013 after annihilation. On `QCD_Consistent` it ends at 1.0014. **On `QCD_Cosmology` it ends at 1.054,** because its $c_s^2$ is the plasma's alone while its $H$ holds the neutrinos too.
   $T^2$ is then 11 % too large, which is the −0.10 above. (Below 1e3/Mpc the fits have residuals of up to 0.1 of $A$, so the table's first number leans on this explanation.) `[05-t-grows-outside-the-horizon-on-qcd-cosmology]`.
   This says nothing about modes already inside at annihilation. There neither form is exact, since neutrinos stream freely (D2).
3. **The large differences are in the triangles with $q=r=k$.** Of the 25 triangles of the build below, five have $q=r=k$, and differ by 0.13 to 0.33. Of the other 20, one differs by 0.13, one by 0.059 and the rest by at most 0.030. *Inferred, not tested:* of these triangles the five are the nearest to resonance, $(q+r)c_s = k$.
   So how much of this is left in the integral over $q$ and $r$ depends on how that integral samples the resonance, which is also a question about the density of the $k$ grid.
4. **Production accepts these $k$.** The source grid builds on both cosmologies, and the exact phase refuses 0 of 21 $k$ from 1e3 to 1e5 in either sector.
5. **`QCD_Cosmology` will cost more than `QCD_Consistent`:** its grid has 2900 nodes against 1493, so it has twice the source integrals. Its grid is known to follow differencing noise (`[02a-the-qcd-source-grid-follows-differencing-noise]`); how many of these nodes are that was not measured.

### 0.1 The questions

The record opens with a direct answer to each.

| # | Question | Form of the answer |
|---|---|---|
| **Q1** | Does production agree with the direct solution at these $k$, on each cosmology? | The largest difference of `total`, by range of $k(1+z)/H$, for each store |
| **Q2** | **How far do the two cosmologies differ, from the stores?** | $\ln$ of the ratio of $A$ and $\Delta\varphi$ for each of the 25 triangles, with what the stores can resolve; the five with $q=r=k$ first |
| **Q3** | Does a store's $T$ grow outside the horizon on `QCD_Cosmology`, as §0 item 2 says? | $T$ at $k = 10^3$/Mpc against the direct solution's, on both stores |
| **Q4** | Are the stored integrals as good here as at high $k$? | Rows not converged, not within the request, phase-limited |
| **Q5** | What did it cost? | Wall and stage times |

## 1. The predictions, fixed before any build

**P1. The shape.** `QCD_Consistent`: 1493 source redshifts, 125 response redshifts, 3100 source integrals. `QCD_Cosmology`: 2900, 248 and 6175. As in 04, one response redshift fewer than the grid's carries source integrals.

**P2. Each store agrees with the direct solution** as in 04: to 2e-4 up to $k(1+z)/H = 10$, and to 1e-3 from there to $10^5$. No QCD store has tested this at these $k$.

**P3. The difference between the cosmologies:**

| $k$, $q$, $r$ [1/Mpc] | $\ln$ ratio | $\Delta\varphi$ | | $k$, $q$, $r$ | $\ln$ ratio | $\Delta\varphi$ |
|---|---|---|---|---|---|---|
| **1e3, 1e3, 1e3** | **−0.1376** | +0.025 | | 1e4, 3.162e4, 3.162e4 | +0.0038 | −0.007 |
| 1e3, 3.162e3, 3.162e3 | **−0.1319** | +0.092 | | 1e4, 1e5, 1e5 | −0.0006 | −0.003 |
| 1e3, 1e4, 1e4 | −0.0226 | +0.039 | | 3.162e4, 1e3, 3.162e4 | −0.0041 | −0.010 |
| 1e3, 3.162e4, 3.162e4 | +0.0096 | +0.028 | | 3.162e4, 3.162e3, 3.162e4 | −0.0040 | −0.011 |
| 1e3, 1e5, 1e5 | +0.0087 | +0.020 | | 3.162e4, 1e4, 3.162e4 | −0.0001 | −0.027 |
| 3.162e3, 1e3, 3.162e3 | −0.0591 | +0.208 | | **3.162e4, 3.162e4, 3.162e4** | **−0.3260** | +0.153 |
| **3.162e3, 3.162e3, 3.162e3** | **−0.2352** | +0.069 | | 3.162e4, 1e5, 1e5 | −0.0005 | 0.000 |
| 3.162e3, 1e4, 1e4 | +0.0031 | +0.008 | | 1e5, 1e3, 1e5 | +0.0019 | +0.001 |
| 3.162e3, 3.162e4, 3.162e4 | +0.0169 | −0.005 | | 1e5, 3.162e3, 1e5 | +0.0009 | 0.000 |
| 3.162e3, 1e5, 1e5 | +0.0100 | −0.005 | | 1e5, 1e4, 1e5 | 0.0000 | 0.000 |
| 1e4, 1e3, 1e4 | +0.0244 | −0.023 | | 1e5, 3.162e4, 1e5 | −0.0008 | −0.001 |
| 1e4, 3.162e3, 1e4 | +0.0296 | −0.073 | | **1e5, 1e5, 1e5** | **+0.1298** | +0.137 |
| **1e4, 1e4, 1e4** | **−0.1832** | +0.268 | | | | |

Good to 3e-3 in both columns, and to 1e-2 at (1e5, 1e3, 1e5), whose fit has a residual of 5e-3. At $k=q=r=3.162\times10^4$ the residual is 2e-3 and the claim is 1e-2. The figures come from a window that ends at $z$ = 1e3, 5e3 or 2e4, and the stores are read below 5e3.

**P4.** On `QCD_Cosmology` $T$ at $k = 10^3$/Mpc is higher than on `QCD_Consistent` before it enters, by an amount that the direct solution gives. The mode enters at $z = 4.7\times10^8$, during annihilation, so it has not all of the 5 %.

## 2. Part A — the Mac Studio

As 04 §2.1, §2.5 and §2.6, with these changes.
- **The user has said that it is free.** One detached worktree at this prompt's commit; `git diff --stat da59a7a78 HEAD -- . ':!prompts' ':!docs'` empty. No before side: the code is what 04 certified.
- **The direct solution first,** before the lock: `low_k.py modes FOLDER 1e3 1e5 5`, equal to [`low_k.txt`](plan-checks/low_k.txt) to four digits.
- **Two builds,** in this order, from the scripts in [`certification/scripts/`](certification/scripts/):

  | Slug | Store | `--models` | Source integrals |
  |---|---|---|---|
  | CL | `consistent-eos-05-consistent-lowk.sqlite` | `QCD_Consistent` | 3100 |
  | QL | `consistent-eos-05-qcd-lowk.sqlite` | `QCD_Cosmology` | 6175 |

  Each with `--k-min 1e3 --k-max 1e5 --k-count 5 --cpus 6 --prompt 05`, and after `--`: `--shards 4 --zend 250 --source-samples-log10z 100`.
- **The time is not known.** 04's builds took 2.1 s (LambdaCDM), 7.4 s (`QCD_Consistent`) and 21 s (`QCD_Cosmology`) of wall time for each source integral. At those rates CL takes 2 to 6 hours, and QL from 4 to 36. These $k$ oscillate less than 04's, which argues for the low end. CL's own rate will say more, and is reported before QL starts.
- **Launch, one check, end the turn** (`CLAUDE.md`, rule 4). `set-pid` at each launch **and once more for the readers,** which 04 left out.
- **Read each store** with `tools.store_value_diff --read`, and copy back what 04 copied back. The readings stay there.
- The six readers on both stores, the fingerprints, the hashes at the end, the release. Keep the stores.

## 3. Part B — the laptop

- **One script,** `measure_low_k.py`, that reads the two readings and the direct solution and gives Q1 to Q3. It imports `low_k.py`. 04's reader knows three $k$ only, so it cannot be used as it stands.
- **Take the direct solver at twice its steps.** 04's prediction missed by 1.2e-3 rad at the plan check's own.
- **Q2 again by separate code** from the stores' files, as [`recompute_q4.py`](certification/laptop_recheck/recompute_q4.py) did. That one takes any set of $k$.

## 4. The record

- **`LOW_K.md`,** new: Q1 to Q5 first, then P1 to P4, then the tables, then what it does not cover: a finer $k$ grid near $q=r=k$, what the integral over $q$ and $r$ leaves, `zend` 0.1, and neutrinos that stream freely.
- `certification-05/`, laid out as `certification/`; AUDIT §13; the log; the boards, `docs/OPEN_ISSUES.md`, README §3 and §7, and `prompts/INDEX.md`.

Subject: *"Build the two QCD cosmologies at low k"*.

## 5. Stop and ask if

- the lock is held, or a build, reading or reader fails;
- **a store departs from the direct solution by more than ten times P2's figure:** then one of the two is wrong at low $k$, and 04's Q6 cannot be read either;
- CL's rate puts QL's end outside the time the user has given.

A departure from P3 is not a stop, if P2 holds. Do not name a cause that has not been shown.

## 6. Acceptance

1. Q1 to Q5 answered in the form asked, each traced to a committed output.
2. Both stores built with the same arguments at the same commit, and read by the same script.
3. Every reader exits 0, and every store is byte-identical from the end of its build to the end of the work.
4. Both runs `done`, the lock free, the worktree gone.
5. One records commit. No production file, test or tool changed.
