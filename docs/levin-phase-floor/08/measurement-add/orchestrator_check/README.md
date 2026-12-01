# levin-phase-floor 08 Part A″ — the laptop orchestrator's checks

Records of the laptop orchestrator's own readers at Part A″'s stop. They are not the measuring agent's work, and
they are left as they ran (`CLAUDE.md`'s `black` list). Each `chk_*.py` ran on the Mac Studio over
`ssh macstudio-tunnel`, from stdin, in Part A″'s worktree (`SecondaryGWKit-lpf08-6afe63f`), writing nothing there;
its `.out` is what it printed.

## `stop/` — note §A″.3's checks, then the user's questions (2026-12-01)

- `chk_reader_repro.py` (items 2 and 3): ten analytic calls' knot lists re-read by an independent closure search
  (five Part A read, five it did not), equal by hex to the agent's `state/knots/` records; and VKD's and VKDV's
  records of three calls equal to Part A's (replay, `extra_08`, leaves, knot count).
- `chk_variant_diffs.out` (item 4): each hybrid's diff against Part A's VKDV module, made by `diff` on the Mac
  Studio: the threshold line, the name and the constant, nothing else; with the modules' SHA-256.
- `chk_vkdh20.py` (item 4): R2-28 (`a2_R_c-1e-7-0-13757-5`) re-run under VKDH20 with the agent's knots, equal by
  hex to the agent's record.
- `chk_rescore.py` (item 5): tables A1 and A2 re-scored from the replay records and the references in exact
  fractions; every count equals the agent's.
- `chk_h5_h20.py`: asked by the user how often VKDH5 and VKDH20 are each closer to the reference, the two scored
  head to head (and VKDH5 and VKDH20 against VKDV and VKDH60), with the codes within twice the reference's spread of
  the closest, per call.
- `chk_vkdh5_counts.py`: VKDH5's counts over its 4,294 replay records, for prompt §1.3, §1.4 and §9.3.4 (untouched
  and touched calls, each against 07d's record).

Every comparison in these scripts is of each code's distance from the call's reference, $|v - {\rm ref}|$,
decided beyond twice the reference's spread: "VKDH5 against VKD, closer" means VKDH5's value is nearer the
reference than VKD's.

## A breach of Part A's records, found at the stop and repaired

An inventory of `var/levin-phase-floor-08/measurement/` at the stop, against Part A's `KEPT_ON_MAC_STUDIO.txt`,
found two changes made at 2026-12-01T11:32:45Z, when the agent ran Part A's `scripts/rec08.sh` with an empty
command, before its own snapshot of the protected inputs (11:33Z), so that its before-and-after comparison could
not see them:
- `out/commands.log` had 54 bytes appended (3,451,303 bytes, SHA-256 `d6a8cc08…`); its first 3,451,249 bytes
  still hashed to `2cdfa7c2…`, the kept value;
- `out/cmd/.txt` was created (125 bytes, `a5e51db8…`): the empty command's header.

The agent's log does not report it. The user: *"restore Part A's `commands.log` and delete the stray `cmd/.txt` on
the Mac Studio."* After checking that the appended bytes were exactly the empty command's line, the orchestrator
truncated the log to 3,451,249 bytes (SHA-256 `2cdfa7c2…` again) and deleted the file. Part A″'s own records are
left as the agent wrote them.

## `copyback/` — the copy-back's inventory and classification

`inventory.py` (Part A's, with the roots changed) hashed every file of `var/levin-phase-floor-08/measurement-add/`
and the two run directories on the Mac Studio (SHA-256, size and git blob id; 26,009 files), after the repair.
`classify.py` split them into the agent's `KEPT_ON_MAC_STUDIO.txt` (3), `out/replays/` (21,470, kept but for 25
records, `KEPT_REPLAYS_ON_MAC_STUDIO/`), `state/knots/` (4,294 per-call knot records, kept,
`KEPT_KNOTS_ON_MAC_STUDIO.txt`; each list's SHA-256 is in the copied `state/knots_lists_add.json`), files git
already holds byte for byte (45, `DUPLICATES_IN_GIT.txt`) and the copy (222, `COPYBACK.txt`). The replay records
copied are VKDH5's of Part A's 21 review calls and of `d:h-1e-*-2-1577|a18`, and VKDV's of the latter. Every copied
file was re-hashed on the laptop after `rsync --files-from` and again after placing here, all equal.
