# levin-phase-floor 08 Part A — the laptop orchestrator's checks

Records of the laptop orchestrator's own readers at Part A's stop. They are not the measuring agent's work, and
they are left as they ran (`CLAUDE.md`'s `black` list).

## `a3_check/` — the independent check of note §A.3 (2026-12-01)

The scripts of the orchestrator's check of Part A's records against note §A.3's seven points, run read-only over
`ssh macstudio-tunnel` before the user's ruling. They were written in a session scratchpad
(`/private/tmp/claude-35086/…/cff1227b-…/scratchpad/chk08/`), which survived the quota handover, and are copied
here unchanged. Their outputs were not saved. What they found is recorded in prompt 08 §9.1 ("The orchestrator's
check found") and on the board's Decisions row **08 Part A stop**: all seven points passed, and the check raised
the refusal variants' threshold ($D$, not $e'$), the absent margin on the signals, five under-filled strata and
deviations 7 and 8 as rule breaches.

## `k_own_error/` — K's own error under VKDV (2026-12-01)

Asked by the user before ruling on the open question of §9.1 (whether VKDV's declaration should add $K$'s own
declared error on its knot intervals): *"measure K's error on the carriers first"*.

- `k_own_error.py` ran on the Mac Studio from stdin in Part A's worktree (`SecondaryGWKit-lpf08-b97e619`, module
  `90e2cd3a…`, 07d's), writing nothing there. On every returned trusted Levin leaf that spans a knot (the leaves
  VKDV acts on) in VKDV's replay records of 78 captured calls (the 18 carrier calls and 60 others with records), it
  re-solves the leaf on its knot intervals as VKDV does, checks $K$ and the declaration $D + |K-Q|$ against the
  record by hex, and sums each interval's own error as the driver would declare it as a leaf (a Clenshaw–Curtis
  interval's `abserr_direct`; a Levin interval's $|V - (V_L + V_R)|$), $E$. Where Part A's B-M carrier record of the
  same leaf has a settled reference, it gives $K$'s true error.
- `k_own_error.jsonl` is its output; `k_own_error_summary.py` reads it, and `k_own_error_summary.out` is the
  summary.

**Found:** all 1,918 leaves reproduce. On the 51 leaves with a decided reference, $K$'s true error is at most 0.38
of VKDV's declaration (median 0.030), while $|K-Q|$ alone would not bound it (up to 20×). $E$ is of the size of
$K$'s error (median 0.39 of it is the true error, at most 1.10), and exceeds VKDV's whole declaration on 380 of
1,918 leaves, by up to 875×, on unreferenced leaves. Added to the calls' abserrs it moves them by at most 39 %, and
no call crosses its request. **The user:** *"Agreed, keep VKDV as replayed"*.

**After the ruling, on the whole sample** (`vkdv_leaf_bound.py`, its output `vkdv_leaf_bound.out`, read from the
copied records): on every B-M leaf with a settled reference and a knot re-solve (1,440 sample, 350 carrier), $K$
against $e' + |K-Q|$ (VKDV's declaration, with $e'$ for $D$ as table 2 scores) is bounded on 1,171 and undecided on
the rest; none understates. The margin is thinner than on the carriers: the largest $|te_K|/(e' + |K-Q|)$ on a
decided leaf is 0.950 (`1-4|g|10-20#002`), then 0.919 and 0.884, all 1–4 knots at $V/\pi$ 10–20. With the
declaration unchanged, $K$ would understate on 36 of them (28 sample, 8 carrier) against $Q$'s 85.

Also seen: three trusted leaves of two carrier calls (`h-*-1-14044` #1, `h-*-1-2167` #2; $V/\pi$
$5\times10^{10}$–$3\times10^{11}$, 249–375 knots) have $D = 0$ ($\delta_1 = 0$); VKDV declares $|K-Q|$ there, and
$E$ is 50–70× that. They are beyond any leaf reference (`[07d-v4-cannot-reference-high-v-levin-leaves]`).

## `copyback/` — the copy-back's inventory and classification

`inventory.py` hashed every file of `var/levin-phase-floor-08/measurement/` and the ten run directories on the Mac
Studio (SHA-256, size and git blob id; 35,325 files), run from stdin. `classify.py` split them into the agent's
`KEPT_ON_MAC_STUDIO.txt` (153), `out/replays/` (30,058, kept but for 42 review records,
`KEPT_REPLAYS_ON_MAC_STUDIO/`), files git already holds byte for byte (330, `DUPLICATES_IN_GIT.txt`) and the copy
(4,826, `COPYBACK.txt`). Every copied file was re-hashed on the laptop after `rsync --files-from` and again after
placing here, all equal.
