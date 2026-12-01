# levin-phase-floor 08 Part A″: the knot pass (section 9.2.4 item 1)

Every one of Part A's 4,294 replayed calls read by Part A's reader (07d Part A′'s `leafref_v4.call_knots`) and by the extended reader (`scripts/knots_add.py`), the knots strictly inside the call's span. Each list's SHA-256 is in `state/knots_lists_add.json` (and each call's record in `state/knots/`).

| kind | calls | old read | new read | equal where old read | differ where old read | newly read |
|---|---|---|---|---|---|---|
| g | 795 | 795 | 795 | 795 | 0 | 0 |
| a | 3499 | 1739 | 3499 | 1739 | 0 | 1760 |

## Knots inside the span (the new reader), by band

| calls | 0 | 1-4 | 5-19 | 20-59 | 60+ | unread |
|---|---|---|---|---|---|---|
| group | 0 | 0 | 2 | 4 | 789 | 0 |
| analytic, read by Part A | 1001 | 146 | 592 | 0 | 0 | 0 |
| analytic, newly read | 972 | 160 | 628 | 0 | 0 | 0 |

## Per component (analytic calls): how each component's amplitudes were found

| label | component | how | calls |
|---|---|---|---|
| J | f[0] | direct | 1739 |
| J | f[1] | no closure (constant component) | 1739 |
| Y | f[0] | no closure (constant component) | 1760 |
| Y | f[1] | via Levin_f | 1760 |
