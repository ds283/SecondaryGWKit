# refs8 — the orchestrator's check (2026-12-07)

The user's word at stop 3 (step 5): references for the calls moved past the sum of both codes' abserrs, refs7's method,
projected first. Projection 2.68 h at six workers (captures 55/55 checked, 54 integrands); run on that word with a 14,400 s
backstop. Run `levin-phase-floor-08-refs8-20261204T103124`: done, 160/160, exit 0, 10:31:24Z–13:42:01Z 2026-12-04.

My own scorer (`score_refs8_own.py`, after 07d's review's `score_refs7_own.py`; output `score_refs8_own.out`/`.json`),
independent of the agent's: the 55 calls derived here from my review reader's extract of 08's census (`final/extract_08.jsonl`,
`234c0b4e…`) and 07d's review's extract of 07d's (`4515eb51…`), exact; every reading's tool hash, input hash and QAWO
fields checked: 0 problems; reference fccsplit-r2; 55 of 55 decided (spread/|Δv| ≤ 7.5e-5); **07d understates on all 55**
(|v − ref|/abserr 1.676–22.38), **08 honest on all 55** (≤ 0.00293, `h-1e-8-1-35368` #4). One reading shared
(`h-1e-8-3-663` #2 read as its 1e-7 twin, identity shown by the agent); 2 calls lack QAWO r2 (refs7's 30-minute rule).
Equal to the agent's table on every call.
