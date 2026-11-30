# Issues seen by the 07d rehearsal agent (R33), not acted on

For the orchestrator to put to the user at 07d's records commit. None is a stop. None blocks a verdict of §5.

1. **QuadSourceIntegral's stage took 2.27× R32's while its regions fell by 16%.**
   - **Measured:** 25 m 41.4 s against 11 m 19 s (`out/stage_timings_r32_r33.diff`). Summed WKB regions went
     144,531 → 121,084. Every other stage was within 9 s.
   - **The work the replay counts:** 568,477 group CC solves and 78,415 analytic. R33's build has no per-solve timing, so
     how the time divides between CC solves and other work is not known here.
   - **Bearing:** §6 Z0 stops the census if its projection passes 48 h. The census's K0 measures that projection; this
     rehearsal does not. Recorded as a cost fact, not an argument for anything (README §5 rule 4).
   - Next step: none here. Z0's projection decides.

2. **The noise term sets the declaration on nearly every group CC solve.**
   - **Group calls:** `num_cc_noise_set` is 513,022 of 568,477 solves (90%), in 3,085 of the 3,091 calls with a CC solve.
   - **Analytic blocks:** 4,256 of 78,415 solves (5.4%), in 3,282 of 9,808 calls (`out/cc_counts.txt`).
   - `num_cc_noise_set` counts solves whose noise term exceeds max(estimate, floor) (prompt 07d §1.4). So on the group
     integrands the declaration is set mostly by the noise, not by $|{\rm CC}_{185} - {\rm CC}_{93}|$.
   - Group abserr33/abserr32 runs 0.025–10.1 (median 1.008), and no group record is beyond e32 + e33.
   - **Bearing:** evidence for `[07c-integrand-noise-above-the-cc-floor]` and `[06d-cc-nested-estimate-measures-the-coarse-rule]`,
     whose closure §6's predictions decide.
   - Next step: none here. The census's own counts by class and band show where.

3. **The readers printed a warning that 07's–07c's readers did not.**
   - **Where:** `extract_GkWKB_data`'s plotting worker printed six `UserWarning`s: three "Data has no positive values, and
     therefore cannot be log-scaled" (`extract_common.py:476`) and three "No artists with labels found to put in legend"
     (`:477`) (`out/readers_warnings.txt`).
   - **Not found in** the extract logs of 07's, R29's, 07a's, 07b's or 07c's rehearsals.
   - **What it is not:** the reader exited 0 and the store was unchanged. The GkWKB value tables are bit-identical to R32's
     (the classifier, 147,642 rows).
   - **Likely cause, not checked:** the readers subsample k and z at random (07a's to 07c's rehearsals recorded their file
     counts differing for that reason). A sample whose plotted curve has no positive value would print this.
   - Next step: none here. If the user wants it settled, re-run `extract_GkWKB_data` on R33 and on R32 with the same
     sample. That is cheap, read-only work.

4. **07c's two unconverged rows converge in R33** (07c rehearsal `issues.md` item 1).
   - **(3.162e5)³, z 573.11, G−q−r:** row regions 272 → 264, maximum depth 20 → 14; the group call 70 → 56 regions,
     converged. Its calls make 1,192 group CC solves, with 194 route changes.
   - **(1e6, 3.162e5, 1e6), z 434.65, G−q−r:** row regions 430 → 366, maximum depth 20 → 13; the group call 100 → 84
     regions. 1,541 group CC solves, 209 route changes.
   - Each moved within S3's bound (3.9e-3 and 1.7e-3 of e32 + e33), and each capture reproduces R33's record
     (`out/refcap.json`). Neither is referenced, so neither is scored for honesty here.
   - Next step: none. Recorded so that 07c's item 1 is read with this.

5. **Two smaller patterns in the tabulation, descriptive.**
   - **Window pieces fell** with the located points unchanged: group records 562 → 273, analytic blocks 2,515 → 1,902,
     in 192 rows (44 and 400 located points in both). The rehearsal does not show which pieces went. S4's four blocks
     still each locate their root and guard nothing.
   - **Two group records changed only in abserr,** each with one region and no located point; the value is bit-identical:
     - (1e5, 3.162e5, 3.162e5), z 5.297e9, q−r: abserr +51%;
     - (1e6, 3.162e5, 1e6), z 5.297e9, G+q+r: +183%.
     This fits a single leaf whose declaration changed and whose value did not, but the leaf was not inspected.
   - Next step: none here. The census's region records carry both.

No other issue. The capture blobs still differ across trees (07c rehearsal `issues.md` item 2): `blocks.json` reports
`capture_equals_r32: False` for all four, and S4 compares the integrand by its samples, as before.
