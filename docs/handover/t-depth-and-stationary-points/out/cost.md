# What the points cost (Q12; scripts/d29a_record.py, from the 120 cells)

Medians (largest). Evaluations are the integrator's own count; the numerical quadrature of a row records none. Seconds were taken with up to five calls at once.

| class | cosmology | calls | the call: evaluations | seconds | the row, new: evaluations | seconds | the row, today: evaluations | seconds |
|---|---|---|---|---|---|---|---|---|
| early | LambdaCDM | 8 | 21.5 (29) | 0.626 (1.44) | 320 (759) | 1.57 (3.56) | 392 (1.08e+03) | 1.03 (3.67) |
| early | QCD_Consistent | 8 | 49.5 (301) | 0.79 (3.3) | 459 (1.37e+03) | 3.8 (8.97) | 396 (1.54e+03) | 3.37 (9.12) |
| early | QCD_Cosmology | 8 | 34 (422) | 1.53 (18.6) | 1.79e+03 (9.84e+03) | 40.8 (191) | 1.35e+03 (9.75e+03) | 32.7 (181) |
| partial | LambdaCDM | 6 | 14 (38) | 0.0322 (0.0717) | 358 (896) | 1.3 (2.99) | 288 (849) | 1.12 (2.44) |
| partial | QCD_Consistent | 6 | 14 (22) | 0.0718 (0.103) | 344 (1.37e+03) | 3.26 (7.85) | 660 (1.4e+03) | 3.35 (7.9) |
| partial | QCD_Cosmology | 6 | 14 (14) | 0.885 (1.06) | 1.13e+03 (5.42e+03) | 37.1 (96.8) | 1.06e+03 (5.83e+03) | 32.9 (106) |
| several | LambdaCDM | 8 | 244 (290) | 1.43 (1.79) | 984 (1.13e+03) | 3.48 (3.7) | 1.14e+03 (1.27e+03) | 2.8 (3.28) |
| several | QCD_Consistent | 8 | 66.5 (370) | 2.73 (4.3) | 904 (1.46e+03) | 7.73 (9.56) | 947 (2.59e+03) | 7.3 (11.8) |
| several | QCD_Cosmology | 8 | 43 (757) | 1.69 (35.1) | 1.82e+03 (9.46e+03) | 75.4 (202) | 1.8e+03 (9.39e+03) | 69.1 (199) |
| near an end | LambdaCDM | 4 | 18 (38) | 0.0418 (0.0699) | 48 (80) | 0.11 (0.138) | 0 (0) | 0.00114 (0.00126) |
| near an end | QCD_Consistent | 4 | 22 (86) | 0.152 (1.42) | 82 (912) | 0.637 (7.03) | 3.5 (655) | 0.0162 (5.69) |
| near an end | QCD_Cosmology | 4 | 118 (166) | 5.38 (7.26) | 525 (8.97e+03) | 12 (190) | 0 (9.05e+03) | 0.00198 (191) |
| near-miss | LambdaCDM | 4 | 14 (29) | 0.724 (1.48) | 228 (719) | 1.83 (3.62) | 392 (825) | 1.37 (3.02) |
| near-miss | QCD_Consistent | 4 | 7 (269) | 0.0456 (1.94) | 409 (973) | 3.23 (8.25) | 616 (1.32e+03) | 3.88 (8.31) |
| near-miss | QCD_Cosmology | 4 | 7 (7) | 0.529 (0.532) | 1.58e+03 (3.13e+03) | 38.7 (81.7) | 1.3e+03 (2.69e+03) | 27.9 (63.4) |
| late | LambdaCDM | 6 | 374 (428) | 1.3 (1.96) | 1.08e+03 (1.45e+03) | 3.64 (4.3) | 1.03e+03 (1.24e+03) | 3.26 (3.43) |
| late | QCD_Consistent | 6 | 348 (516) | 4.04 (4.98) | 1.53e+03 (1.64e+03) | 9.36 (10.4) | 1.6e+03 (1.89e+03) | 8.8 (10) |
| late | QCD_Cosmology | 6 | 416 (892) | 3.79 (8.69) | 5.98e+03 (1.1e+04) | 122 (225) | 6e+03 (1.08e+04) | 125 (220) |
| none | LambdaCDM | 4 | 7 (7) | 0.0159 (0.0161) | 61 (81) | 0.0902 (0.123) | 0 (0) | 0.00117 (0.0021) |
| none | QCD_Consistent | 4 | 7 (7) | 0.0386 (0.0391) | 65 (81) | 0.161 (0.185) | 0 (0) | 0.00213 (0.00272) |
| none | QCD_Cosmology | 4 | 7 (23) | 0.487 (0.747) | 106 (207) | 1.17 (3.64) | 0 (0) | 0.00328 (0.00509) |
