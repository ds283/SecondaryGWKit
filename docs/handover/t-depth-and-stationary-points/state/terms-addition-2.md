# Addition 2 to terms.md: the 40 LambdaCDM calls are made again

Written 2027-01-02T00:19Z, before the 40 calls are made and before any of the 80 finished QCD calls is scored. The sample and every rule of terms.md are unchanged.

**What failed.** In run `handover-29a-stationary-refs-20270101T191149` all 40 LambdaCDM calls raised `KeyError` in `g29_prod.py` line 421, `self.row_obj[r]`, before any reading was made. The 80 QCD calls are ok. Class: UNINTENDED DRIFT.

**Why.** The row route finds its response by exact value, in its own grid (`c29a_row.bundle`). The cases' z_r come from Part B's tables, whose responses come from `q2q3_geometry.py`'s grid (`b29a_k.py`, `mine`).
On LambdaCDM the two are one grid rounded differently. Of 148 consumed responses 3 are equal as floats, and the largest relative difference is 3.5e-13. On both QCD cosmologies all are equal (152 and 177).
The count's tables had recorded it (`meta.grid_difference`, 3.6e-13), and I did not act on it. The timed test calls took their z_r from the route's own grid, so they could not show it.

**What is replaced.** Only z_r, in copies of the 40 LambdaCDM cases, in `sample-lcdm-2/`. Each is replaced by the route's own response, the only one within 1e-11 relative. The largest change is 3e-13 relative. Both values are in `out/regrid_LambdaCDM.json`, `replaced`. `sample/` and the failed run's directory are left as they are.
The scripts the calls run are unchanged, so all 120 calls carry one set of hashes.

**Checked before the launch, without a reading of any sampled call.** The route's two lookups succeed for all 40, and for the 80 QCD cases (`out/regrid_*.json`, `lookups`).
Part B's LambdaCDM count, made again on the route's responses at all six places, has the same points in the same rows; the nearest root to a response is 5.8e-4 away in log(1+z). The sample drawn again from it is the same 40 calls (`out/regrid_compare.json`, `out/regrid_compare_candidates.json`).

**Projection**, from addition 1's figures for these 40 calls (9 long): 3.3 h at five at once, high case 6.6 h. The 80 QCD calls took 0.60 of their projected time in all (each between 0.33 and 1.06), so it may be shorter.
