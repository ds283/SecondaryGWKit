# Prompt 27 Part B — predictions, written before any production change

**Written:** 2026-12-18, in the worktree `../SecondaryGWKit-handover-27` at the Part B dispatch SHA `793355383`,
before the `crossover_z` pinning test and before any production file changed. Its mtime is checked against the first
changed production file's.

## Decision: no rehearsal pair

`CLAUDE.md` rule 7 asks for a pair when a prompt changes how values are computed. This one does not, by the diff
§8.2 of the prompt allows:

| File | Change | Can a stored value move? |
|---|---|---|
| `MetadataConcepts/GkSourcePolicy.py` | `"maximize-numeric"` leaves the allowed list; the warning names the rejected value | No. Every production `GkSourcePolicy` row is `"maximize-WKB"` (`main.py:4321-4337`, `config/defaults.py:210`; READING.md §0.1 item 3), which stays legal and is unchanged |
| `MetadataConcepts/QuadSourcePolicy.py` | `"maximize_numeric"` leaves the allowed list; same warning fix | No. Every production `QuadSourcePolicy` row is `"maximize-WKB"` (`main.py:4339-4351`, `config/defaults.py:211`, `:219-223`); no computation reads its fields |
| `ComputeTargets/GkSourcePolicyData.py` | `_classify_crossover`: the branches for values other than `"maximize-WKB"` (`"minimize-WKB"` and the `raise`) are deleted | No. No production value reaches them; the `"maximize-WKB"` code is kept as it is, and the pinning test shows `crossover_z` unchanged by a bit |
| `ObjectFactories/GkSourcePolicy.py` (and `QuadSourcePolicy.py`, same shape) | `build` matches and stores the value the constructor accepts, not the raw payload | No. For `"maximize-WKB"` the accepted value is the raw value, so the query, the row and the object are the same as today |
| `StoreFixtures/real_store_fixtures.py:465`, `:481` | the two fixture rows holding `"maximize-numeric"` take `"maximize-WKB"` | Fixture only. The two policies of each kind stay distinct by `Levin_threshold` (0.1 and 0.5), a key leaf |

**Predicted:**
- **Production stores:** no key, no identity, no value and no fingerprint changes.
- **The fixture store:** the `numeric_policy` of `GkSourcePolicy` serial 1 and `QuadSourcePolicy` serial 1 changes, so
  any digest or fingerprint a test pins over the full fixture store moves, and only those. Each one that moves is
  listed in the log, old and new.
- **`crossover_z`:** bit-identical on every `GkSource`, pinned by the new test before and after.

So no pair is needed. The log records this as `STRUCTURALLY REQUIRED`, with the final diff.
