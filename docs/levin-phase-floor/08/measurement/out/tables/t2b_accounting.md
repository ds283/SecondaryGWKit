# levin-phase-floor 08 Part A: the strata's accounting, the failures, the signals' margins, the variants' false refusals

### 1. Per stratum and batch

| stratum | batch | drawn | not_reproduced | error | unsettled | undecided | undecided_eps_over_e_gt_10 | undecided_eps_over_e_gt_1e3 | scored | bounded | understates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0|a|10-20 | b1 | 48 | 0 | 0 | 0 | 1 | 0 | 0 | 47 | 47 | 0 |
| 0|a|20-60 | b1 | 48 | 0 | 0 | 0 | 2 | 0 | 0 | 46 | 46 | 0 |
| 0|a|60-1e3 | b1 | 48 | 0 | 0 | 0 | 45 | 38 | 37 | 3 | 3 | 0 |
| 0|a|60-1e3 | b2 | 96 | 0 | 0 | 0 | 93 | 75 | 71 | 3 | 2 | 1 |
| 0|g|10-20 | b1 | 48 | 0 | 0 | 0 | 31 | 0 | 0 | 17 | 17 | 0 |
| 0|g|10-20 | b2 | 96 | 0 | 0 | 0 | 54 | 0 | 0 | 42 | 42 | 0 |
| 0|g|20-60 | b1 | 48 | 0 | 0 | 0 | 48 | 46 | 0 | 0 | 0 | 0 |
| 0|g|20-60 | b2 | 18 | 0 | 0 | 0 | 18 | 16 | 0 | 0 | 0 | 0 |
| 0|g|60-1e3 | b1 | 48 | 0 | 0 | 0 | 48 | 48 | 45 | 0 | 0 | 0 |
| 0|g|60-1e3 | b2 | 92 | 0 | 1 | 0 | 91 | 91 | 89 | 0 | 0 | 0 |
| 1-4|a|10-20 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| 1-4|a|20-60 | b1 | 48 | 0 | 0 | 0 | 4 | 4 | 4 | 44 | 44 | 0 |
| 1-4|a|60-1e3 | b1 | 48 | 0 | 0 | 0 | 48 | 48 | 48 | 0 | 0 | 0 |
| 1-4|a|60-1e3 | b2 | 96 | 0 | 0 | 0 | 91 | 91 | 91 | 5 | 5 | 0 |
| 1-4|g|10-20 | b1 | 48 | 0 | 0 | 0 | 4 | 0 | 0 | 44 | 42 | 2 |
| 1-4|g|20-60 | b1 | 48 | 0 | 0 | 0 | 8 | 3 | 0 | 40 | 40 | 0 |
| 1-4|g|60-1e3 | b1 | 48 | 0 | 0 | 0 | 42 | 19 | 0 | 6 | 6 | 0 |
| 1-4|g|60-1e3 | b2 | 96 | 0 | 0 | 0 | 88 | 54 | 4 | 8 | 8 | 0 |
| 20-59|g|10-20 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| 20-59|g|20-60 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 47 | 1 |
| 20-59|g|60-1e3 | b1 | 48 | 0 | 0 | 0 | 12 | 12 | 9 | 36 | 34 | 2 |
| 20-59|g|60-1e3 | b2 | 96 | 0 | 0 | 0 | 31 | 30 | 28 | 65 | 58 | 7 |
| 5-19|a|10-20 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| 5-19|a|20-60 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| 5-19|a|60-1e3 | b1 | 48 | 0 | 0 | 0 | 45 | 45 | 45 | 3 | 3 | 0 |
| 5-19|a|60-1e3 | b2 | 96 | 0 | 0 | 0 | 88 | 88 | 88 | 8 | 8 | 0 |
| 5-19|g|10-20 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| 5-19|g|20-60 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| 5-19|g|60-1e3 | b1 | 48 | 0 | 0 | 0 | 19 | 13 | 8 | 29 | 28 | 1 |
| 5-19|g|60-1e3 | b2 | 96 | 0 | 0 | 0 | 46 | 32 | 22 | 50 | 49 | 1 |
| 60+|g|10-20 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| 60+|g|20-60 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 43 | 5 |
| 60+|g|60-1e3 | b1 | 48 | 0 | 0 | 0 | 16 | 14 | 12 | 32 | 18 | 14 |
| 60+|g|60-1e3 | b2 | 96 | 0 | 0 | 0 | 31 | 23 | 17 | 65 | 29 | 36 |
| carrier07c|h-1e-8-3-13905#2 | carriers | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| carrier|h-1e-7-0-12591#5 | carriers | 15 | 0 | 0 | 0 | 1 | 0 | 0 | 14 | 12 | 2 |
| carrier|h-1e-7-0-12977#3 | carriers | 46 | 0 | 0 | 0 | 13 | 11 | 5 | 33 | 32 | 1 |
| carrier|h-1e-7-0-12977#5 | carriers | 7 | 0 | 0 | 0 | 4 | 4 | 3 | 3 | 3 | 0 |
| carrier|h-1e-7-0-13757#5 | carriers | 14 | 0 | 0 | 0 | 7 | 5 | 2 | 7 | 6 | 1 |
| carrier|h-1e-7-0-33699#4 | carriers | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 7 | 1 |
| carrier|h-1e-7-0-33853#4 | carriers | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 2 | 1 |
| carrier|h-1e-7-3-13905#2 | carriers | 12 | 0 | 0 | 0 | 1 | 1 | 1 | 11 | 10 | 1 |
| carrier|h-1e-7-3-13905#3 | carriers | 12 | 0 | 0 | 0 | 1 | 1 | 1 | 11 | 10 | 1 |
| carrier|h-1e-7-3-37337#1 | carriers | 34 | 0 | 0 | 0 | 5 | 5 | 1 | 29 | 28 | 1 |
| carrier|h-1e-8-0-12591#5 | carriers | 14 | 0 | 0 | 0 | 1 | 0 | 0 | 13 | 11 | 2 |
| carrier|h-1e-8-0-12977#3 | carriers | 44 | 0 | 0 | 0 | 13 | 11 | 5 | 31 | 31 | 0 |
| carrier|h-1e-8-0-12977#5 | carriers | 24 | 0 | 0 | 0 | 4 | 4 | 3 | 20 | 20 | 0 |
| carrier|h-1e-8-0-13757#5 | carriers | 14 | 0 | 0 | 0 | 7 | 5 | 2 | 7 | 6 | 1 |
| carrier|h-1e-8-0-33699#4 | carriers | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 4 | 1 |
| carrier|h-1e-8-0-33853#4 | carriers | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| carrier|h-1e-8-3-13905#2 | carriers | 31 | 0 | 0 | 0 | 1 | 1 | 1 | 30 | 30 | 0 |
| carrier|h-1e-8-3-13905#3 | carriers | 31 | 0 | 0 | 0 | 1 | 1 | 1 | 30 | 30 | 0 |
| carrier|h-1e-8-3-37337#1 | carriers | 34 | 0 | 0 | 0 | 5 | 5 | 1 | 29 | 28 | 1 |
| unread|a|10-20 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| unread|a|20-60 | b1 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 48 | 48 | 0 |
| unread|a|60-1e3 | b1 | 48 | 0 | 0 | 1 | 45 | 36 | 34 | 2 | 2 | 0 |
| unread|a|60-1e3 | b2 | 96 | 0 | 1 | 0 | 90 | 84 | 79 | 5 | 5 | 0 |

### 2. Leaves that failed after reproducing 07d's census

- 0|g|60-1e3#133 (knots 0, V/pi 654): exception: LinAlgError('SVD did not converge in Linear Least Squares'); frames: _linalg.py:116 <- _linalg.py:2516 <- polyutils.py:647 <- chebyshev.py:1626
- unread|a|60-1e3#113 (knots -1, V/pi 953): exception: LinAlgError('SVD did not converge in Linear Least Squares'); frames: _linalg.py:116 <- _linalg.py:2516 <- polyutils.py:647 <- chebyshev.py:1626

### 3. The smallest detection ratio of each signal

- SKS: 0.9779 on 20-59|g|60-1e3#143 (knots 24, V/pi 131, |te_Q|/e' 1.011, eps/e' 0.00219, reference ref48b)
- SCK: 0.9779 on 20-59|g|60-1e3#143 (knots 24, V/pi 131, |te_Q|/e' 1.011, eps/e' 0.00219, reference ref48b)
- SN48: 0.0109 on 0|a|60-1e3#139 (knots 0, V/pi 327, |te_Q|/e' 27.635, eps/e' 22.9, reference v4)

### 4. Each variant's refusals on the scored sample (leaf level)

- VKR (SKS, knots >= 1): refuses 84/86 understating and 11/1328 bounded leaves
  - 1-4|g|10-20#035: signal/D 1.01, |te_Q|/e' 0.758, knots 1, V/pi 10
  - 1-4|g|20-60#030: signal/D 1.03, |te_Q|/e' 0.0787, knots 1, V/pi 21
  - 1-4|g|20-60#042: signal/D 1.51, |te_Q|/e' 0.112, knots 3, V/pi 57
  - 5-19|g|60-1e3#062: signal/D 1.88, |te_Q|/e' 0.231, knots 5, V/pi 114
  - 5-19|g|60-1e3#106: signal/D 1.73, |te_Q|/e' 0.122, knots 11, V/pi 93
  - carrier|h-1e-7-0-12591#5|0x1.16c37227e6cb2p+4: signal/D 1.33, |te_Q|/e' 0.0211, knots 4, V/pi 28
  - carrier|h-1e-7-0-12977#3|0x1.06c1e44e4726ep+4: signal/D 1.82, |te_Q|/e' 0.735, knots 2, V/pi 11
  - carrier|h-1e-7-0-12977#3|0x1.fdb896d5d2184p+3: signal/D 1.16, |te_Q|/e' 0.818, knots 1, V/pi 19
  - carrier|h-1e-8-0-12591#5|0x1.16c37227e6cb2p+4: signal/D 1.33, |te_Q|/e' 0.0211, knots 4, V/pi 28
  - carrier|h-1e-8-0-12977#3|0x1.06c1e44e4726ep+4: signal/D 1.82, |te_Q|/e' 0.735, knots 2, V/pi 11
  - carrier|h-1e-8-0-12977#3|0x1.fdb896d5d2184p+3: signal/D 1.16, |te_Q|/e' 0.818, knots 1, V/pi 19
- VKR5 (SKS, knots >= 5): refuses 82/86 understating and 2/1328 bounded leaves
  - 5-19|g|60-1e3#062: signal/D 1.88, |te_Q|/e' 0.231, knots 5, V/pi 114
  - 5-19|g|60-1e3#106: signal/D 1.73, |te_Q|/e' 0.122, knots 11, V/pi 93
- VCKR (SCK, knots >= 1): refuses 84/86 understating and 54/1328 bounded leaves
  - 1-4|g|10-20#035: signal/D 1.01, |te_Q|/e' 0.758, knots 1, V/pi 10
  - 1-4|g|10-20#047: signal/D 1.39, |te_Q|/e' 0.616, knots 1, V/pi 14
  - 1-4|g|20-60#000: signal/D 1.47, |te_Q|/e' 0.00832, knots 3, V/pi 45
  - 1-4|g|20-60#017: signal/D 1.83, |te_Q|/e' 0.0179, knots 4, V/pi 45
  - 1-4|g|20-60#030: signal/D 2.4, |te_Q|/e' 0.0787, knots 1, V/pi 21
  - 1-4|g|20-60#042: signal/D 5.8, |te_Q|/e' 0.112, knots 3, V/pi 57
  - 1-4|g|20-60#045: signal/D 2.09, |te_Q|/e' 0.0106, knots 4, V/pi 52
  - 1-4|g|20-60#047: signal/D 1.24, |te_Q|/e' 0.00449, knots 3, V/pi 43
  - 1-4|g|60-1e3#013: signal/D 4.73e+05, |te_Q|/e' 0.0434, knots 2, V/pi 222
  - 1-4|g|60-1e3#034: signal/D 6.69, |te_Q|/e' 0.233, knots 3, V/pi 85
  - 1-4|g|60-1e3#041: signal/D 1.66, |te_Q|/e' 0.101, knots 4, V/pi 65
  - 5-19|g|60-1e3#002: signal/D 6.39, |te_Q|/e' 0.075, knots 10, V/pi 211
  - 5-19|g|60-1e3#003: signal/D 1.08, |te_Q|/e' 0.336, knots 7, V/pi 89
  - 5-19|g|60-1e3#008: signal/D 1.37, |te_Q|/e' 0.15, knots 5, V/pi 98
  - 5-19|g|60-1e3#030: signal/D 1.32, |te_Q|/e' 0.0417, knots 7, V/pi 122
  - 5-19|g|60-1e3#037: signal/D 3.28, |te_Q|/e' 0.0473, knots 8, V/pi 298
  - 5-19|g|60-1e3#044: signal/D 2.85, |te_Q|/e' 0.0569, knots 9, V/pi 173
  - 1-4|a|60-1e3#068: signal/D 1.07, |te_Q|/e' 0.127, knots 3, V/pi 91
  - 1-4|a|60-1e3#097: signal/D 2.37e+07, |te_Q|/e' 0.0551, knots 3, V/pi 108
  - 1-4|a|60-1e3#098: signal/D 6.41e+07, |te_Q|/e' 0.287, knots 1, V/pi 76
  - 1-4|g|60-1e3#066: signal/D 2.14, |te_Q|/e' 0.0394, knots 3, V/pi 67
  - 1-4|g|60-1e3#068: signal/D 1.79, |te_Q|/e' 0.259, knots 4, V/pi 65
  - 1-4|g|60-1e3#107: signal/D 668, |te_Q|/e' 0.063, knots 4, V/pi 233
  - 5-19|g|60-1e3#052: signal/D 3.94, |te_Q|/e' 0.261, knots 10, V/pi 161
  - 5-19|g|60-1e3#058: signal/D 6.65, |te_Q|/e' 0.211, knots 7, V/pi 121
  - 5-19|g|60-1e3#062: signal/D 1.13, |te_Q|/e' 0.231, knots 5, V/pi 114
  - 5-19|g|60-1e3#077: signal/D 1.41, |te_Q|/e' 0.104, knots 8, V/pi 148
  - 5-19|g|60-1e3#095: signal/D 1.53, |te_Q|/e' 0.129, knots 17, V/pi 342
  - 5-19|g|60-1e3#098: signal/D 1.98, |te_Q|/e' 0.0515, knots 8, V/pi 210
  - 5-19|g|60-1e3#099: signal/D 1.26, |te_Q|/e' 0.0975, knots 13, V/pi 288
  - 5-19|g|60-1e3#103: signal/D 1.33, |te_Q|/e' 0.0946, knots 16, V/pi 335
  - 5-19|g|60-1e3#106: signal/D 1.73, |te_Q|/e' 0.122, knots 11, V/pi 93
  - 5-19|g|60-1e3#110: signal/D 1.26, |te_Q|/e' 0.0508, knots 5, V/pi 118
  - 5-19|g|60-1e3#111: signal/D 1.89, |te_Q|/e' 0.182, knots 7, V/pi 198
  - 5-19|g|60-1e3#122: signal/D 1.6e+04, |te_Q|/e' 0.0147, knots 6, V/pi 378
  - 5-19|g|60-1e3#132: signal/D 1.9, |te_Q|/e' 0.124, knots 11, V/pi 163
  - carrier|h-1e-7-0-12591#5|0x1.0b70ba8bc282fp+4: signal/D 1.31, |te_Q|/e' 0.307, knots 6, V/pi 111
  - carrier|h-1e-7-0-12591#5|0x1.16c37227e6cb2p+4: signal/D 1.33, |te_Q|/e' 0.0211, knots 4, V/pi 28
  - carrier|h-1e-7-0-12977#3|0x1.06c1e44e4726ep+4: signal/D 1.82, |te_Q|/e' 0.735, knots 2, V/pi 11
  - carrier|h-1e-7-0-12977#3|0x1.f7674fb986cfap+3: signal/D 1.56, |te_Q|/e' 0.176, knots 5, V/pi 89
  - carrier|h-1e-7-0-12977#3|0x1.fa1c6e335deecp+3: signal/D 2.25, |te_Q|/e' 0.0247, knots 2, V/pi 42
  - carrier|h-1e-7-0-12977#3|0x1.fdb896d5d2184p+3: signal/D 1.11, |te_Q|/e' 0.818, knots 1, V/pi 19
  - carrier|h-1e-7-0-12977#3|0x1.fe9fa0fe6f229p+3: signal/D 1.45, |te_Q|/e' 0.443, knots 1, V/pi 18
  - carrier|h-1e-7-0-13757#5|0x1.4f3c95657999ep+4: signal/D 3.57, |te_Q|/e' 0.0788, knots 6, V/pi 112
  - carrier|h-1e-7-0-13757#5|0x1.52c8dba751b0ap+4: signal/D 4.4, |te_Q|/e' 0.04, knots 3, V/pi 46
  - carrier|h-1e-8-0-12591#5|0x1.0b70ba8bc282fp+4: signal/D 1.31, |te_Q|/e' 0.307, knots 6, V/pi 111
  - carrier|h-1e-8-0-12591#5|0x1.16c37227e6cb2p+4: signal/D 1.33, |te_Q|/e' 0.0211, knots 4, V/pi 28
  - carrier|h-1e-8-0-12977#3|0x1.06c1e44e4726ep+4: signal/D 1.82, |te_Q|/e' 0.735, knots 2, V/pi 11
  - carrier|h-1e-8-0-12977#3|0x1.f7674fb986cfap+3: signal/D 1.56, |te_Q|/e' 0.176, knots 5, V/pi 89
  - carrier|h-1e-8-0-12977#3|0x1.fa1c6e335deecp+3: signal/D 2.25, |te_Q|/e' 0.0247, knots 2, V/pi 42
  - carrier|h-1e-8-0-12977#3|0x1.fdb896d5d2184p+3: signal/D 1.11, |te_Q|/e' 0.818, knots 1, V/pi 19
  - carrier|h-1e-8-0-12977#3|0x1.fe9fa0fe6f229p+3: signal/D 1.45, |te_Q|/e' 0.443, knots 1, V/pi 18
  - carrier|h-1e-8-0-13757#5|0x1.4f3c95657999ep+4: signal/D 3.57, |te_Q|/e' 0.0788, knots 6, V/pi 112
  - carrier|h-1e-8-0-13757#5|0x1.52c8dba751b0ap+4: signal/D 4.4, |te_Q|/e' 0.04, knots 3, V/pi 46
- VN2R (SN48, knots >= 0): refuses 68/86 understating and 10/1328 bounded leaves
  - 60+|g|20-60#011: signal/D 1.73, |te_Q|/e' 0.514, knots 151, V/pi 46
  - 60+|g|60-1e3#019: signal/D 2.39, |te_Q|/e' 0.165, knots 178, V/pi 144
  - 60+|g|60-1e3#022: signal/D 2.68, |te_Q|/e' 0.626, knots 97, V/pi 316
  - unread|a|20-60#025: signal/D 1.03, |te_Q|/e' 0.417, knots None, V/pi 20
  - 0|g|10-20#077: signal/D 1.59, |te_Q|/e' 0.587, knots 0, V/pi 11
  - 0|g|10-20#103: signal/D 1.92, |te_Q|/e' 0.846, knots 0, V/pi 17
  - 60+|g|60-1e3#067: signal/D 1.12, |te_Q|/e' 0.586, knots 128, V/pi 435
  - 60+|g|60-1e3#125: signal/D 1.04, |te_Q|/e' 0.367, knots 114, V/pi 294
  - 60+|g|60-1e3#129: signal/D 2.56, |te_Q|/e' 0.501, knots 150, V/pi 260
  - carrier|h-1e-7-0-12977#5|0x1.1a6301419ec84p+4: signal/D 3.07, |te_Q|/e' 0.285, knots 157, V/pi 508
- VKD / VKDV refuse nothing; on 1068 bounded leaves with K formed, (D + |K - Q|)/D: median 1.022, 90th percentile 1.378, max 2.881
