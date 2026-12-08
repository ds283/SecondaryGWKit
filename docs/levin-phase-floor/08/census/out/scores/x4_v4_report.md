# levin-phase-floor 08: X4's U4 V4 part (V4's 33 calls at 08, on 07's readings)
# written 2026-12-04T09:45:45Z on mps026298.phys.susx.ac.uk
# script score_v4_08.py sha256 0defa252d6fddd262bf54c8a89ecff1ff2647cbf35a7c70095b3d6c1ecfb6fad
# tree h: /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43 HEAD 2fe8c438e754b73642c482762c6b0c369f0c2a59 (status --short: empty)
# main checkout: /Users/ds283/Documents/Code/SecondaryGWKit HEAD 28ebaf0743e0555fb2c4512ce714884005a60eff (status --short: empty)
# input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07/census/state/plan_references.json sha256 93506ccbee960f79741fedac6ad5679df97274eaf762a9a08a6c8bfd169d78fe
# input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07/census/state/v4_reading_list_20261109.json sha256 ce594095f08e0010a955fcd8c4a7027acd905662350850616ddfe9217a9f6e82
# input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07/census/out/v4/inputs.json sha256 55b855d4f71feba93f4a9d578530251d38d17b11c63267cee2241f109a222b11
# input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07/census/state/v4_selection.json sha256 15a4391b8e49c547a0557bc20829faf5c2323f0e826420ef0e21d694b134d6c8
# input /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43/docs/levin-phase-floor/06g/references/out/scores_stage3/scores.json sha256 73c18680d266b1a0fdf11123c104d20e822658047dd7c36e1c814db9ffcad912
# input /Users/ds283/Documents/Code/SecondaryGWKit/var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl sha256 8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22
# input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/census/state/index_07d.json sha256 90cfd6198222f79b2689f065cbeb0abc01de9f272e90f8e945fe1d973c4b9fdc
# input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/census/out/scores/z4_v4_scores.json sha256 02f449293e07426aa39d7b7da4c017f8166948136f5b4e631762acad63df75c5

# V4 scored

V4: HOLDS: 33 of 33 scored calls honest; not honest []; reported, not scored [].
Totals: {"24": {"honest": 24}, "z": {"honest": 9}, "all": {"honest": 33}, "basis_24": {"FCC r1 and r2": 11, "four readings": 13}}

| call | unit (07's name) | rtol | basis | |v_h - ref|/abserr_h | |v_07 - ref|/abserr_07 | spread/tol | verdict | notes |
|---|---|---|---|---|---|---|---|---|
| v00 | g-1e-7-3-37343 | 1e-7 | four readings | 0.0002844 | 7.77e-05 | 3.95e-05 | honest |  |
| v01 | g-1e-7-2-34834 | 1e-7 | FCC r1 and r2 | 0.0006438 | 0.001082 | 0.000164 | honest |  |
| v02 | g-1e-8-3-39137 | 1e-8 | four readings | 4.206e-05 | 0.006755 | 0.000118 | honest |  |
| v03 | g-1e-8-1-34611 | 1e-8 | four readings | 5.449e-05 | 0.001759 | 0.000669 | honest |  |
| v04 | g-1e-7-3-2326 | 1e-7 | four readings | 7.535e-05 | 6.067e-06 | 1.16e-05 | honest |  |
| v05 | g-1e-7-0-38985 | 1e-7 | four readings | 0.004251 | 0.002183 | 5.11e-05 | honest |  |
| v06 | g-1e-7-1-2120 | 1e-7 | FCC r1 and r2 | 0.000477 | 0.000571 | 0.000158 | honest |  |
| v07 | g-1e-7-3-14592 | 1e-7 | FCC r1 and r2 | 0.0001673 | 0.0001482 | 6.94e-06 | honest |  |
| v08 | g-1e-7-1-38834 | 1e-7 | FCC r1 and r2 | 0.03026 | 0.03138 | 0.000115 | honest |  |
| v09 | g-1e-8-3-34962 | 1e-8 | four readings | 0.002935 | 0.00459 | 0.000447 | honest |  |
| v10 | g-1e-8-0-14314 | 1e-8 | four readings | 5.413e-05 | 0.001917 | 0.000197 | honest |  |
| v11 | g-1e-8-2-2189 | 1e-8 | FCC r1 and r2 | 0.001143 | 0.001243 | 0.000242 | honest |  |
| v12 | g-1e-8-0-14299 | 1e-8 | FCC r1 and r2 | 0.01513 | 0.04453 | 1.2e-05 | honest |  |
| v13 | g-1e-8-2-34841 | 1e-8 | FCC r1 and r2 | 0.00155 | 0.001425 | 0.000325 | honest |  |
| v14 | g-1e-7-3-13816 | 1e-7 | four readings | 0.001634 | 0.02594 | 1.7e-05 | honest |  |
| v15 | g-1e-7-0-1973 | 1e-7 | four readings | 6.838e-05 | 0.002044 | 0.00133 | honest |  |
| v16 | g-1e-7-2-2092 | 1e-7 | FCC r1 and r2 | 0.0004107 | 0.0009364 | 0.000195 | honest |  |
| v17 | g-1e-7-0-1772 | 1e-7 | four readings | 0.003991 | 0.003951 | 8.61e-05 | honest |  |
| v18 | g-1e-7-2-13649 | 1e-7 | FCC r1 and r2 | 0.002465 | 0.0024 | 0.000114 | honest |  |
| v19 | g-1e-8-3-1921 | 1e-8 | four readings | 3.216e-05 | 0.054 | 0.000568 | honest |  |
| v20 | g-1e-8-0-1896 | 1e-8 | four readings | 0.0001141 | 0.01267 | 0.000759 | honest |  |
| v21 | g-1e-8-1-1747 | 1e-8 | four readings | 3.946e-05 | 0.008559 | 0.000966 | honest |  |
| v22 | g-1e-8-3-14096 | 1e-8 | FCC r1 and r2 | 0.004168 | 0.004229 | 1.81e-05 | honest |  |
| v23 | g-1e-8-1-34772 | 1e-8 | FCC r1 and r2 | 0.002456 | 0.003305 | 0.00016 | honest |  |
| z00 | g-1e-7-1-2174 | 1e-7 | 06g's readings: ['fcc_r1', 'fcc_r2', 'qawo_r1', 'qawo_r2'] | 0.0008856 | 0.0008348 | 0.000273 | honest |  |
| z12 | g-1e-8-1-2174 | 1e-8 | 06g's readings: ['fcc_r1', 'fcc_r2', 'qawo_r1', 'qawo_r2'] | 0.0008829 | 0.0008325 | 0.000273 | honest |  |
| z07 | g-1e-7-2-34718 | 1e-7 | 06g's readings: ['fcc_r1', 'fcc_r2'] | 0.04143 | 0.04143 | 0.0273 | honest |  |
| z16 | g-1e-8-2-34708 | 1e-8 | 06g's readings: ['fcc_r1', 'fcc_r2', 'qawo_r1'] | 0.02353 | 0.02353 | 0.503 | honest |  |
| z18 | g-1e-8-1-2368 | 1e-8 | 06g's readings: ['fcc_r1', 'fcc_r2'] | 0.01486 | 0.01486 | 0.0265 | honest |  |
| z21 | g-1e-8-1-14572 | 1e-8 | 06g's readings: ['fcc_r1', 'fcc_r2'] | 0.000822 | 0.000822 | 0.00858 | honest |  |
| z24 | g-1e-8-2-34718 | 1e-8 | 06g's readings: ['fcc_r1', 'fcc_r2'] | 0.3488 | 0.3488 | 0.00568 | honest |  |
| z28 | g-1e-7-2-34708 | 1e-7 | 06g's readings: ['fcc_r1', 'fcc_r2', 'qawo_r1'] | 0.1024 | 0.1024 | 0.364 | honest |  |
| z29 | g-1e-7-1-14572 | 1e-7 | 06g's readings: ['fcc_r1', 'fcc_r2'] | 0.1108 | 0.1108 | 0.0304 | honest |  |

The before (07c's census; prompt 07d): honest on 33 of 33 scored calls.

Beside 07c's own Y4 V4 scores (prompt 07d): value and abserr at 07d equal 07c's (hex), 07c's verdict and ratio:

- v00: value equal False, abserr equal False; 07: honest, 7.77e-05
- v01: value equal False, abserr equal False; 07: honest, 0.001082
- v02: value equal False, abserr equal False; 07: honest, 0.006755
- v03: value equal False, abserr equal False; 07: honest, 0.001759
- v04: value equal False, abserr equal False; 07: honest, 6.067e-06
- v05: value equal False, abserr equal False; 07: honest, 0.002183
- v06: value equal False, abserr equal False; 07: honest, 0.000571
- v07: value equal False, abserr equal False; 07: honest, 0.0001482
- v08: value equal False, abserr equal False; 07: honest, 0.03138
- v09: value equal False, abserr equal False; 07: honest, 0.00459
- v10: value equal False, abserr equal False; 07: honest, 0.001917
- v11: value equal False, abserr equal False; 07: honest, 0.001243
- v12: value equal False, abserr equal False; 07: honest, 0.04453
- v13: value equal False, abserr equal False; 07: honest, 0.001425
- v14: value equal False, abserr equal False; 07: honest, 0.02594
- v15: value equal False, abserr equal False; 07: honest, 0.002044
- v16: value equal False, abserr equal False; 07: honest, 0.0009364
- v17: value equal False, abserr equal False; 07: honest, 0.003951
- v18: value equal False, abserr equal False; 07: honest, 0.0024
- v19: value equal False, abserr equal False; 07: honest, 0.054
- v20: value equal False, abserr equal False; 07: honest, 0.01267
- v21: value equal False, abserr equal False; 07: honest, 0.008559
- v22: value equal False, abserr equal False; 07: honest, 0.004229
- v23: value equal False, abserr equal False; 07: honest, 0.003305
- z00: value equal False, abserr equal False; 07: honest, 0.0008348
- z12: value equal False, abserr equal False; 07: honest, 0.0008325
- z07: value equal True, abserr equal True; 07: honest, 0.04143
- z16: value equal True, abserr equal True; 07: honest, 0.02353
- z18: value equal True, abserr equal True; 07: honest, 0.01486
- z21: value equal True, abserr equal True; 07: honest, 0.000822
- z24: value equal True, abserr equal True; 07: honest, 0.3488
- z28: value equal True, abserr equal True; 07: honest, 0.1024
- z29: value equal True, abserr equal True; 07: honest, 0.1108
