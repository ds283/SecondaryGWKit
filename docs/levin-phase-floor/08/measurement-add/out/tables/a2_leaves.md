# levin-phase-floor 08 Part A″: table A2 at leaf level, on Part A's B-M leaves

Leaves with a settled reference and a knot re-solve K (the reference rule of the orchestrator's `k_vs_q_leaves.py`). Decided where the two errors differ by more than 2 eps_ref; against VKDV's declaration e′ + |K − Q| by v4's item 6.

## Excluded

- sample: error or no reference: 2
- sample: no K (0 knots): 589
- sample: no K (unread): 238
- sample: reference not settled: 1

## sample: K against Q, by knot band

| knots | K closer | Q closer | undecided | VKDV (T=1) | VKDH5 | VKDH20 | VKDH60 | VKD (Q) |
|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 5 | 47 | K | Q | Q | Q | Q |
| 2-4 | 11 | 26 | 388 | K | Q | Q | Q | Q |
| 5-19 | 45 | 20 | 415 | K | K | Q | Q | Q |
| 20-59 | 84 | 18 | 138 | K | K | K | Q | Q |
| 60+ | 185 | 0 | 55 | K | K | K | K | Q |
| all | 328 | 69 | 1043 | – | – | – | – | – |

### sample: the value each T returns, against the other value and against e′ + |K − Q|

| code | same / closer / farther / undecided | bounded / understates / undecided | largest |te|/decl decided |
|---|---|---|---|
| VKDV (T=1) | 2 / 328 / 69 / 1041 | 885 / 0 / 555 | 0.95 (1-4|g|10-20#002, 1 knots) |
| VKDH5 | 2 / 345 / 52 / 1041 | 906 / 0 / 534 | 0.743 (1-4|g|10-20#024, 2 knots) |
| VKDH20 | 2 / 320 / 77 / 1041 | 911 / 0 / 529 | 0.743 (1-4|g|10-20#024, 2 knots) |
| VKDH60 | 2 / 254 / 143 / 1041 | 911 / 0 / 529 | 0.743 (20-59|g|60-1e3#102, 22 knots) |
| VKD (Q) | 2 / 69 / 328 / 1041 | 909 / 0 / 531 | 0.92 (60+|g|60-1e3#064, 74 knots) |

## carriers: K against Q, by knot band

| knots | K closer | Q closer | undecided | VKDV (T=1) | VKDH5 | VKDH20 | VKDH60 | VKD (Q) |
|---|---|---|---|---|---|---|---|---|
| 1 | 6 | 4 | 2 | K | Q | Q | Q | Q |
| 2-4 | 4 | 7 | 90 | K | Q | Q | Q | Q |
| 5-19 | 10 | 16 | 144 | K | K | Q | Q | Q |
| 20-59 | 17 | 5 | 23 | K | K | K | Q | Q |
| 60+ | 20 | 0 | 2 | K | K | K | K | Q |
| all | 57 | 32 | 261 | – | – | – | – | – |

### carriers: the value each T returns, against the other value and against e′ + |K − Q|

| code | same / closer / farther / undecided | bounded / understates / undecided | largest |te|/decl decided |
|---|---|---|---|
| VKDV (T=1) | 0 / 57 / 32 / 261 | 286 / 0 / 64 | 0.561 (carrier|h-1e-7-0-12591#5|0x1.16c37227e6cb2p+4, 4 knots) |
| VKDH5 | 0 / 58 / 31 / 261 | 292 / 0 / 58 | 0.442 (carrier|h-1e-7-0-12977#3|0x1.ff86ab270c2cep+3, 1 knots) |
| VKDH20 | 0 / 64 / 25 / 261 | 294 / 0 / 56 | 0.442 (carrier|h-1e-7-0-12977#3|0x1.ff86ab270c2cep+3, 1 knots) |
| VKDH60 | 0 / 52 / 37 / 261 | 294 / 0 / 56 | 0.442 (carrier|h-1e-7-0-12977#3|0x1.ff86ab270c2cep+3, 1 knots) |
| VKD (Q) | 0 / 32 / 57 / 261 | 294 / 0 / 56 | 0.937 (carrier|h-1e-7-0-12977#3|0x1.28d3a3cb6f6e2p+4, 79 knots) |

