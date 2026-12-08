# levin-phase-floor 08 Part C, sine-component leaves: the population

Census checkpoint `8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22`; units by status {'done': 18560}.

## Every analytic call: the census's label against the component carrying its knots (X10's reading)

| rtol | label | f1 only | f0 only | both | none | unread |
|---|---|---|---|---|---|---|
| 1e-07 | J | 0 | 21,964 | 0 | 31,744 | 0 |
| 1e-07 | Y | 21,964 | 0 | 0 | 31,744 | 0 |
| 1e-08 | J | 0 | 21,964 | 0 | 31,744 | 0 |
| 1e-08 | Y | 21,964 | 0 | 0 | 31,744 | 0 |

Acted calls (`num_knot_checks` > 0) only:

| rtol | label | f1 only | f0 only | both | none | unread |
|---|---|---|---|---|---|---|
| 1e-07 | J | 0 | 9,663 | 0 | 0 | 0 |
| 1e-07 | Y | 9,566 | 0 | 0 | 0 | 0 |
| 1e-08 | J | 0 | 9,667 | 0 | 0 | 0 |
| 1e-08 | Y | 9,568 | 0 | 0 | 0 | 0 |

## Returned trusted Levin leaves over >= 1 knot, calls of class f[1] (the prompt's sine component)

| knots | rtol | <10 | 10-20 | 20-60 | 60-1e3 | >=1e3 | unknown | all |
|---|---|---|---|---|---|---|---|---|
| 1-4 | 1e-07 | 0 | 500 | 208 | 3,291 | 3,623 | 0 | 7,622 |
| 1-4 | 1e-08 | 0 | 500 | 218 | 3,727 | 4,512 | 0 | 8,957 |
| 1-4 | both | 0 | 1,000 | 426 | 7,018 | 8,135 | 0 | 16,579 |
| 5-19 | 1e-07 | 0 | 655 | 979 | 1,091 | 214 | 0 | 2,939 |
| 5-19 | 1e-08 | 0 | 655 | 982 | 1,095 | 237 | 0 | 2,969 |
| 5-19 | both | 0 | 1,310 | 1,961 | 2,186 | 451 | 0 | 5,908 |

## Returned trusted Levin leaves over >= 1 knot, calls of class f[0] (the prompt's cosine component)

| knots | rtol | <10 | 10-20 | 20-60 | 60-1e3 | >=1e3 | unknown | all |
|---|---|---|---|---|---|---|---|---|
| 1-4 | 1e-07 | 0 | 548 | 224 | 3,325 | 3,721 | 0 | 7,818 |
| 1-4 | 1e-08 | 0 | 548 | 235 | 3,768 | 4,535 | 0 | 9,086 |
| 1-4 | both | 0 | 1,096 | 459 | 7,093 | 8,256 | 0 | 16,904 |
| 5-19 | 1e-07 | 0 | 653 | 1,065 | 1,152 | 218 | 0 | 3,088 |
| 5-19 | 1e-08 | 0 | 653 | 1,065 | 1,160 | 242 | 0 | 3,120 |
| 5-19 | both | 0 | 1,306 | 2,130 | 2,312 | 460 | 0 | 6,208 |

V not found: {}. X9 identities failing: 0.
Leaves by class and label: {'f0|analytic J': 23112, 'f1|analytic Y': 22487}.
Re-solved leaves outside the population (class, type, trusted, value kind, phase-limited): {'f0|0|-1|0|True': 3126, 'f1|0|-1|0|True': 3269}.
