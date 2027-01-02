# Records left unformatted by `black`

**Last updated:** 2027-01-01 (`phase-arrays` 02's scripts added). Moved here
from `CLAUDE.md` on 2026-12-17, on the user's word, so that the list is not read into every session.

`CLAUDE.md` says that formatting is `black`, with no configuration. The paths below are the
exceptions: scripts kept as records of a run. Each is byte-identical to the script that ran, and
many have their SHA-256 quoted in a log, so reformatting one would falsify its record. Before
running `black` on anything under `docs/`, check here. When a prompt commits a new record script,
add its directory here in the same commit.

The tree outside `prompts/` is clean under `black --check` (49 orchestrator measure
scripts under `prompts/datastore-generic/`, and `perturbation-sound-speed` 02's under
`prompts/perturbation-sound-speed/certification/scripts/`, and `qcd-consistent-eos` 04's under
`prompts/qcd-consistent-eos/certification/scripts/` and 05's under
`prompts/qcd-consistent-eos/certification-05/scripts/`, and `phase-arrays` 02's under
`prompts/phase-arrays/certification/scripts/` and `prompts/phase-arrays/certification/recheck/`,
are records, left as written). The scripts a
Mac Studio prompt copies back as records are also left unformatted:
`docs/handover/a3-v2/seam/scripts/`, `docs/levin-phase-floor/01/scripts/`,
`docs/levin-phase-floor/03/scripts/`, `docs/levin-phase-floor/04/scripts/`,
`docs/handover/b1/r8/scripts/`, `docs/levin-phase-floor/05/rehearsal/scripts/`,
`docs/levin-phase-floor/05/wider/scripts/`, `docs/levin-phase-floor/05/review/`,
`docs/levin-phase-floor/05a/rehearsal/scripts/`, `docs/levin-phase-floor/05a/wider/scripts/`,
`handover` A4's `docs/handover/a4/scripts/`, `docs/handover/a4/scripts-run1/` and
`docs/handover/a4/probes/`, and `levin-phase-floor` 06's `rehearsal/scripts/`, `wider/scripts/`,
`wider/state/scripts_05a_reference/`, `review/`, `p1/scripts/` and `laptop_rechecks/` under
`docs/levin-phase-floor/06/`, and 06a's `scripts/`, `state/scripts_06_reference/`,
`state/dev/` and `laptop_rechecks/` under `docs/levin-phase-floor/06a/`, and `handover` B2's
`docs/handover/b2/scripts/`, and 06b's `rehearsal/scripts/`, `rehearsal/state/`,
`census/scripts/`, `census/state/scripts_06a_reference/`, `census/state/dev/` and `review/`
under `docs/levin-phase-floor/06b/`, and 06d's `docs/levin-phase-floor/06d/calibration/scripts/`,
and 06c's Part B `census/scripts/`, `census/state/scripts_06b_reference/`, `rehearsal/scripts/`,
`review/checks/`, `depth20-tiling/scripts/`, `depth20-tiling/orchestrator_check/`,
`y1-references/scripts/` and `y1-references/orchestrator_check/` under
`docs/levin-phase-floor/06c/`, and the investigations `07-leaves/scripts/` and
`floor-breakdown/` under `docs/levin-phase-floor/06e/investigations/`, and 06e's
`calibration/scripts/` and Part B's `census/scripts/`, `census/state/scripts_06c_reference/`,
`census/references/`, `rehearsal/scripts/` and `review/scripts/` under
`docs/levin-phase-floor/06e/`, and 06f's `scripts/`, `state/scripts_06e_reference/` and
`review/scripts/` under `docs/levin-phase-floor/06f/`, and 06h's Part B `rehearsal/scripts/`,
`census/scripts/`, `census/state/drafts/`, `census/state/scripts_06e_reference/`,
`phase/scripts/`, `phase/state/scripts_06f_reference/` and `review/scripts/` under
`docs/levin-phase-floor/06h/`, and 06g's `calibration/scripts/` and Part B `rehearsal/scripts/`,
`census/scripts/`,
`census/state/scripts_06h_reference/`, `references/scripts/`, `references/state/` (with its
`scripts_06e_references_reference/`, `scripts_06g_census_reference/`,
`scripts_06h_census_reference/`, `scripts_06h_phase_reference/` and `scripts_06i_reference/`),
`references/v1/scripts/`, `review/scripts/` and `fcc-laptop/scripts/` under
`docs/levin-phase-floor/06g/`, and 06j's `scripts/`, `state/` (with its
`scripts_06g_reference/`) and `review/checks/` under `docs/levin-phase-floor/06j/`, and 06k's
`scripts/` (with its `calibration/` and `variants/`), `state/` (with its
`scripts_06g_calibration_reference/`, `scripts_06g_census_reference/`,
`scripts_06j_reference/` and `variants_before_route2lit/`) and `review/checks/` (with its `b3/`)
under `docs/levin-phase-floor/06k/`, and 06l's `scripts/` (with its `calibration/` and
`variants/`), `state/` (with its `scripts_06k_reference/`) and `review/checks/` under
`docs/levin-phase-floor/06l/`, and 06m's `calibration/scripts/` and Part B `rehearsal/scripts/`,
`census/scripts/` (with its `calibration/` and `variants/`), `census/state/` (with its
`superseded/`) and `review/scripts/` under `docs/levin-phase-floor/06m/`, and 07's
`calibration/scripts/`, `earlier-attempts/`, `calibration/rule-a/scripts/` and Part B
`rehearsal/scripts/` and `rehearsal/r29/scripts/` (each with its `capture/`), `census/scripts/`
(with its `calibration/` and `variants/`), `census/state/` (with its `smoke/` and `superseded/`)
and `review/scripts/` under `docs/levin-phase-floor/07/`, and 07a's Part A
`measurement/scripts/` (with its `variants/`) and Part C `rehearsal/scripts/` (with its
`capture/`), `census/scripts/` (with its `calibration/` and `variants/`), `census/state/variants/`
and `review/`'s `stop1/scripts/`, `stop2/scripts/`, `stop3/scripts/` and `final/scripts/` under
`docs/levin-phase-floor/07a/`, and 07b's Part A `measurement/scripts/` (with its
`calibration/`, `from_07a_measurement/`, `variants/` and its `superseded/`, and `ext/` and its
`variants/`) and `measurement/out/ext/x2/failed_first/` and Part C `rehearsal/scripts/` (with
its `capture/`, `gen/` and `refs/`), `rehearsal/state/`, `census/scripts/` (with its
`calibration/` and `variants/`) and `review/`'s `stop1/scripts/`, `stop2/scripts/`,
`stop3/scripts/` and `final/scripts/` under `docs/levin-phase-floor/07b/`, and 07c's Part A
`measurement/scripts/` (with its `calibration/`, `superseded/`, `variants/` and
`from_07b_measurement/`, and that one's `calibration/`, `ext/` and its `variants/`,
`from_07a_measurement/`, and `variants/` and its `superseded/`) and Part C `rehearsal/scripts/`
(with its `capture/` and `gen/`), `census/scripts/` (with its `calibration/` and `variants/`) and
`review/`'s `stop1/scripts/`, `stop2/scripts/` and `final/scripts/` under
`docs/levin-phase-floor/07c/`, and 07d's Part A `measurement/scripts/` (with everything under it:
`calibration/`, `superseded/`, `variants/` and `from_07c_measurement/` with its own nested copies)
and `measurement/orchestrator_check/`, and Part A′'s `measurement-a2/scripts/` (with its
`variants/`), `measurement-a2/addendum/scripts/` and `measurement-a2/orchestrator_check/`, and
Part C's `rehearsal/scripts/` (with its `capture/` and `gen/`), `census/scripts/` (with its
`calibration/` and `variants/`), `review/`'s `scripts/`, `stop1/scripts/`, `stop2/scripts/`,
`final/scripts/`, `rehearsal/scripts/` and `refs7/scripts/`, `refs7/scripts/` (with its
`calibration/`, `from_07d_measurement/` and `variants/`), `diag5/scripts/` (with its `from_*`
copies), `diag5/orchestrator_check/scripts/` and `laptop_rechecks/`, under
`docs/levin-phase-floor/07d/`, and 08's Part A `measurement/scripts/` (with its `variants_08/`)
and `measurement/orchestrator_check/` (with its `a3_check/`, `k_own_error/` and `copyback/`),
and Part A″'s `measurement-add/scripts/` (with its `variants_add/`) and
`measurement-add/orchestrator_check/` (with its `stop/` and `copyback/`), and Part B's review
`code/orchestrator_check/` (with its `review/` and `c0/`), and Part C's `rehearsal/scripts/` (with its
`capture/` and `gen/`), `census/scripts/`, `review/`'s `scripts/`, `stop2/scripts/`, `final/scripts/`,
`refs8/scripts/`, `refs8_check/`, `sine/scripts/` (with its `harness/`) and `sine_check/`, and
`laptop_rechecks/` (with its `copyback/` and `partD/`), and Part D's `factfinding/scripts/` (with its
`h/`) and `factfinding_orchestrator_check/`, under `docs/levin-phase-floor/08/`, and 09's Part 0
`copy_records/scripts/` (with its `copy/`), Part A's `measurement/scripts/` (with its `h/`) and the
review's `orchestrator_check/`, and Part C's `rehearsal/scripts/`, under `docs/levin-phase-floor/09/`, and `handover` 14's
`docs/handover/b2a/measurement/`, and `handover` 15's
`scripts/` and `review/` under `docs/handover/a3-v2/seam-rows/`, and `handover` 24's `scripts/` and `review/scripts/`
under `docs/handover/certification/`, and `handover` 26's `scripts/` (with its `inline/` and `superseded/`),
`review/` and `laptop_recheck/` under `docs/handover/qcd-levin/`, and `handover` 25's `scripts/` (with its
`offladder/`, `diagnosis/` and `controls/`) under `docs/handover/residue-25/`, and `handover` 28's
`scripts/` under `docs/handover/t-stop-depth/`, and `handover` 29's `scripts/`, `state/` and `review/` under
`docs/handover/g-hand-over-place/`, and `handover` 29a's `scripts/` and `review/` under
`docs/handover/t-depth-and-stationary-points/`.
Each is byte-identical to the run it records; the outputs of the first four, of 05's and 05a's
`scripts/`, of A4's, of 06's, of 06a's, of B2's, of 06b's, of 06d's, of 06f's, of 06j's, of
06k's, of 06l's, of 06m's, of 07's, of 07a's, of 07b's, of 07c's, of 07d's, of 08's and of 09's
record its SHA-256.
