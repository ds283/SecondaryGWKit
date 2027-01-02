# The verdicts (scripts/d29a_record.py, from out/refs_scores.json)

## Ordinary calls

| cosmology | class | calls | confirmed | undecided | missed | largest error / declared | largest reference error / declared |
|---|---|---|---|---|---|---|---|
| LambdaCDM | early | 8 | 8 | 0 | 0 | 0.0125 (LambdaCDM__05) | 3.21e-05 |
| LambdaCDM | partial | 6 | 6 | 0 | 0 | 0.00083 (LambdaCDM__13) | 0.000428 |
| LambdaCDM | several | 4 | 4 | 0 | 0 | 0.000296 (LambdaCDM__14) | 5.66e-07 |
| LambdaCDM | near an end | 4 | 4 | 0 | 0 | 0.000794 (LambdaCDM__25) | 0.000147 |
| LambdaCDM | near-miss | 4 | 4 | 0 | 0 | 0.00407 (LambdaCDM__27) | 3.05e-06 |
| LambdaCDM | late | 1 | 1 | 0 | 0 | 0.000336 (LambdaCDM__32) | 1.6e-07 |
| LambdaCDM | none | 4 | 4 | 0 | 0 | 0.00583 (LambdaCDM__38) | 4.02e-06 |
| LambdaCDM | all | 31 | 31 | 0 | 0 | 0.0125 (LambdaCDM__05) | 0.000428 |
| QCD_Consistent | early | 8 | 8 | 0 | 0 | 0.0115 (QCD_Consistent__01) | 0.000965 |
| QCD_Consistent | partial | 6 | 6 | 0 | 0 | 0.000853 (QCD_Consistent__11) | 0.00136 |
| QCD_Consistent | several | 7 | 7 | 0 | 0 | 0.0122 (QCD_Consistent__18) | 9e-06 |
| QCD_Consistent | near an end | 4 | 4 | 0 | 0 | 0.00126 (QCD_Consistent__24) | 0.000209 |
| QCD_Consistent | near-miss | 4 | 4 | 0 | 0 | 0.00153 (QCD_Consistent__27) | 1.25e-06 |
| QCD_Consistent | late | 1 | 1 | 0 | 0 | 0.000286 (QCD_Consistent__32) | 1.49e-06 |
| QCD_Consistent | none | 4 | 4 | 0 | 0 | 0.000481 (QCD_Consistent__36) | 7.68e-06 |
| QCD_Consistent | all | 34 | 34 | 0 | 0 | 0.0122 (QCD_Consistent__18) | 0.00136 |
| QCD_Cosmology | early | 8 | 7 | 1 | 0 | 0.0313 (QCD_Cosmology__00) | 1.88 |
| QCD_Cosmology | partial | 6 | 6 | 0 | 0 | 0.000509 (QCD_Cosmology__10) | 0.000349 |
| QCD_Cosmology | several | 8 | 8 | 0 | 0 | 0.0028 (QCD_Cosmology__14) | 1.04e-07 |
| QCD_Cosmology | near an end | 4 | 3 | 1 | 0 | 0.787 (QCD_Cosmology__23) | 5.32 |
| QCD_Cosmology | near-miss | 4 | 4 | 0 | 0 | 0.00118 (QCD_Cosmology__26) | 2.9e-07 |
| QCD_Cosmology | late | 1 | 0 | 1 | 0 | 0.352 (QCD_Cosmology__32) | 2.35 |
| QCD_Cosmology | none | 4 | 4 | 0 | 0 | 0.0179 (QCD_Cosmology__36) | 0.00715 |
| QCD_Cosmology | all | 35 | 32 | 3 | 0 | 0.787 (QCD_Cosmology__23) | 5.32 |

## Long calls (more than 1e7 rad)

The reference of a long call rests on the FCC rule alone over the whole call (two resolutions, and both again with every segment halved). QAWO was read only on the stretches round the points.

| cosmology | class | calls | confirmed | undecided | missed | largest error / declared | largest reference error / declared |
|---|---|---|---|---|---|---|---|
| LambdaCDM | several | 4 | 4 | 0 | 0 | 0.00462 (LambdaCDM__21) | 9.14e-06 |
| LambdaCDM | late | 5 | 5 | 0 | 0 | 0.0183 (LambdaCDM__35) | 1.28e-05 |
| LambdaCDM | all | 9 | 9 | 0 | 0 | 0.0183 (LambdaCDM__35) | 1.28e-05 |
| QCD_Consistent | several | 1 | 1 | 0 | 0 | 0.000761 (QCD_Consistent__21) | 3.99e-09 |
| QCD_Consistent | late | 5 | 5 | 0 | 0 | 0.00246 (QCD_Consistent__30) | 1.23e-06 |
| QCD_Consistent | all | 6 | 6 | 0 | 0 | 0.00246 (QCD_Consistent__30) | 1.23e-06 |
| QCD_Cosmology | late | 5 | 2 | 2 | 1 | 1.2e+03 (QCD_Cosmology__30) | 573 |
| QCD_Cosmology | all | 5 | 2 | 2 | 1 | 1.2e+03 (QCD_Cosmology__30) | 573 |

## Call by call

err and e_ref are over the declared error. "in total" is the error over the source integral's total. near/far: the response just later than the point, or much later.

### Ordinary calls: both rules over the whole call

| call | class | k, q, r | z_r | near/far | group | roots | phase, rad | err | e_ref | verdict | in total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM__00 | early | 8.366e+05, 7.105e+05, 8.366e+05 | 4.711e+10 | near | G+q+r | 1 | 0.0498 | 0.000171 | 1.55e-05 | confirmed | 5.76e-15 |
| LambdaCDM__01 | early | 1.633e+05, 1e+05, 1.922e+05 | 7.613e+04 | far | G+q+r | 1 | 2.18e+04 | 0.000482 | 1.21e-06 | confirmed | 4.71e-13 |
| LambdaCDM__02 | early | 5.943e+06, 5.048e+06, 5.943e+06 | 3.187e+11 | near | G+q+r | 1 | 0.0561 | 0.000491 | 1e-05 | confirmed | 1.77e-13 |
| LambdaCDM__03 | early | 9.851e+05, 6.034e+05, 1.16e+06 | 2.3e+05 | far | G+q+r | 1 | 5.87e+04 | 0.00178 | 1.57e-06 | confirmed | 9.62e-13 |
| LambdaCDM__04 | early | 4.223e+07, 3.586e+07, 4.223e+07 | 2.206e+12 | near | G+q+r | 1 | 0.06 | 0.000196 | 3.18e-06 | confirmed | 5.34e-14 |
| LambdaCDM__05 | early | 6.998e+06, 4.287e+06, 8.241e+06 | 5.27e+05 | far | G+q+r | 1 | 1.95e+05 | 0.0125 | 1.89e-06 | confirmed | 2.93e-11 |
| LambdaCDM__06 | early | 3e+08, 2.548e+08, 3e+08 | 1.527e+13 | near | G+q+r | 1 | 0.0646 | 0.000598 | 3.21e-05 | confirmed | 8.19e-14 |
| LambdaCDM__07 | early | 4.972e+07, 3.045e+07, 5.855e+07 | 1.592e+06 | far | G+q+r | 1 | 4.76e+05 | 0.000279 | 2.94e-06 | confirmed | 1.78e-13 |
| LambdaCDM__08 | partial | 1.633e+05, 2.665e+05, 3.139e+05 | 2.774e+10 | near | G+r | 1 | 0.00478 | 4.68e-05 | 0.000187 | confirmed | 9.17e-17 |
| LambdaCDM__09 | partial | 6.034e+05, 8.366e+05, 1.16e+06 | 3.032e+05 | far | G+r | 1 | 0.0144 | 3.8e-05 | 3.19e-05 | confirmed | 2.15e-15 |
| LambdaCDM__10 | partial | 2.23e+06, 2.23e+06, 4.287e+06 | 3.187e+11 | near | G+r | 1 | 0.0142 | 5.61e-05 | 2.57e-05 | confirmed | 1.86e-15 |
| LambdaCDM__11 | partial | 6.998e+06, 1.143e+07, 1.345e+07 | 1.208e+06 | far | G+r | 1 | 0.00476 | 0.000528 | 5.56e-05 | confirmed | 4.25e-15 |
| LambdaCDM__12 | partial | 2.586e+07, 3.586e+07, 4.972e+07 | 3.834e+12 | near | G+r | 1 | 0.0103 | 2.17e-05 | 0.000428 | confirmed | 4.98e-17 |
| LambdaCDM__13 | partial | 9.558e+07, 9.558e+07, 1.838e+08 | 4.809e+06 | far | G+r | 1 | 0.0783 | 0.00083 | 1.53e-05 | confirmed | 3.32e-14 |
| LambdaCDM__14 | several | 1.633e+05, 1e+05, 1.922e+05 | 4.38e+04 | near | G+q+r | 2 | 2.51e+04 | 0.000296 | 1.64e-07 | confirmed | 7.37e-12 |
| LambdaCDM__16 | several | 2.264e+05, 1.387e+05, 2.665e+05 | 4.38e+04 | near | G+q+r | 2 | 3.48e+04 | 4.64e-05 | 4.04e-07 | confirmed | 9.35e-13 |
| LambdaCDM__18 | several | 2.264e+05, 1.922e+05, 2.264e+05 | 1.912e+04 | near | G+q+r | 2 | 1.47e+05 | 0.000262 | 5.66e-07 | confirmed | 6.97e-12 |
| LambdaCDM__20 | several | 3.586e+07, 2.197e+07, 4.223e+07 | 4.38e+04 | near | G+q+r | 2 | 5.51e+06 | 4.6e-07 | 1.48e-07 | confirmed | 2.84e-13 |
| LambdaCDM__22 | near an end | 4.287e+06, 4.287e+06, 8.241e+06 | 7.302e+11 | near | G+r | 1 | 0.00496 | 0.000757 | 1.92e-05 | confirmed | 2.86e-15 |
| LambdaCDM__23 | near an end | 1.561e+08, 1.561e+08, 3e+08 | 2.654e+13 | near | G+r | 1 | 0.00484 | 0.000352 | 0.000147 | confirmed | 1.71e-15 |
| LambdaCDM__24 | near an end | 1.633e+05, 1.633e+05, 3.139e+05 | 2.774e+10 | near | G+r | 1 | 0.00478 | 0.000137 | 0.000145 | confirmed | 4.71e-16 |
| LambdaCDM__25 | near an end | 3.045e+07, 1.865e+07, 3.586e+07 | 1.269e+12 | near | G+q+r | 1 | 0.0582 | 0.000794 | 1.88e-06 | confirmed | 7.99e-13 |
| LambdaCDM__26 | near-miss | 3e+08, 2.164e+08, 3e+08 | 5.054e+12 | near | G+q+r | 0 | 0.615 | 0.000145 | 6.14e-08 | confirmed | 2.85e-12 |
| LambdaCDM__27 | near-miss | 2.548e+08, 1.838e+08, 2.548e+08 | 2.099e+06 | far | G+q+r | 0 | 3.74e+05 | 0.00407 | 3.05e-06 | confirmed | 6.18e-12 |
| LambdaCDM__28 | near-miss | 2.164e+08, 1.561e+08, 2.164e+08 | 3.834e+12 | near | G+q+r | 0 | 0.602 | 0.000742 | 3.78e-08 | confirmed | 2.05e-12 |
| LambdaCDM__29 | near-miss | 1.838e+08, 1.325e+08, 1.838e+08 | 2.099e+06 | far | G+q+r | 0 | 2.7e+05 | 0.00039 | 1.41e-06 | confirmed | 1.13e-12 |
| LambdaCDM__32 | late | 1.894e+06, 1.366e+06, 2.23e+06 | 1.45e+04 | near | G+q+r | 1 | 2.37e+06 | 0.000336 | 1.6e-07 | confirmed | 2.77e-11 |
| LambdaCDM__36 | none | 7.105e+05, 7.105e+05, 8.366e+05 | 4.711e+10 | near | G+q+r | 0 | 0.406 | 0.000147 | 3.89e-07 | confirmed | 2.18e-13 |
| LambdaCDM__37 | none | 5.048e+06, 5.048e+06, 5.943e+06 | 3.187e+11 | near | G+q+r | 0 | 0.474 | 0.000593 | 7.33e-07 | confirmed | 6.48e-13 |
| LambdaCDM__38 | none | 3.586e+07, 3.586e+07, 4.223e+07 | 2.206e+12 | near | G+q+r | 0 | 0.511 | 0.00583 | 4.02e-06 | confirmed | 1.03e-12 |
| LambdaCDM__39 | none | 2.548e+08, 2.548e+08, 3e+08 | 1.527e+13 | near | G+q+r | 0 | 0.55 | 0.000167 | 6.09e-07 | confirmed | 2.23e-13 |
| QCD_Consistent__00 | early | 9.851e+05, 7.105e+05, 1.16e+06 | 7.266e+10 | near | G+q+r | 1 | 0.00631 | 0.000484 | 0.000965 | confirmed | 4.4e-15 |
| QCD_Consistent__01 | early | 2.23e+06, 1.894e+06, 2.23e+06 | 4.013e+05 | far | G+q+r | 1 | 1.68e+05 | 0.0115 | 5.36e-07 | confirmed | 3.42e-11 |
| QCD_Consistent__02 | early | 8.241e+06, 9.703e+06, 1.143e+07 | 1.14e+12 | near | G+q+r | 1 | 0.00761 | 0.000491 | 1.16e-05 | confirmed | 6.9e-14 |
| QCD_Consistent__03 | early | 5.943e+06, 5.048e+06, 5.943e+06 | 5.291e+05 | far | G+q+r | 1 | 3.42e+05 | 0.000159 | 5.22e-07 | confirmed | 2.35e-12 |
| QCD_Consistent__04 | early | 9.703e+06, 8.241e+06, 1.345e+07 | 8.647e+11 | near | G+q+r | 1 | 0.0398 | 0.00025 | 6.59e-07 | confirmed | 2.22e-13 |
| QCD_Consistent__05 | early | 1.345e+07, 1.143e+07, 1.345e+07 | 6.976e+05 | far | G+q+r | 1 | 5.92e+05 | 0.000953 | 1.55e-08 | confirmed | 1.63e-10 |
| QCD_Consistent__06 | early | 1.584e+07, 1.143e+07, 2.586e+07 | 1.309e+12 | near | G+q+r | 1 | 0.00641 | 0.000403 | 3.77e-06 | confirmed | 6.2e-14 |
| QCD_Consistent__07 | early | 3.586e+07, 3.045e+07, 3.586e+07 | 9.198e+05 | far | G+q+r | 1 | 1.2e+06 | 0.00246 | 2.6e-10 | confirmed | 3.4e-08 |
| QCD_Consistent__08 | partial | 1.387e+05, 1.922e+05, 2.665e+05 | 2.377e+10 | near | G+r | 1 | 0.00751 | 0.00049 | 0.00136 | confirmed | 4.79e-16 |
| QCD_Consistent__09 | partial | 3.696e+05, 3.696e+05, 7.105e+05 | 3.044e+05 | far | G+r | 1 | 0.0832 | 2.03e-05 | 8.45e-07 | confirmed | 5.35e-15 |
| QCD_Consistent__10 | partial | 1.366e+06, 1.366e+06, 2.626e+06 | 1.467e+11 | near | G+r | 1 | 0.0623 | 0.000306 | 3.34e-05 | confirmed | 6.36e-14 |
| QCD_Consistent__11 | partial | 5.048e+06, 6.998e+06, 1.143e+07 | 1.213e+06 | far | G+r | 1 | 0.119 | 0.000853 | 7.5e-08 | confirmed | 7.46e-12 |
| QCD_Consistent__12 | partial | 2.197e+07, 2.586e+07, 4.223e+07 | 3.607e+12 | near | G+r | 1 | 0.088 | 8.48e-05 | 2.45e-06 | confirmed | 4.63e-14 |
| QCD_Consistent__13 | partial | 9.558e+07, 1.126e+08, 1.838e+08 | 4.831e+06 | far | G+r | 1 | 0.0266 | 1.9e-05 | 4.62e-05 | confirmed | 1.32e-15 |
| QCD_Consistent__14 | several | 4.972e+07, 4.223e+07, 4.972e+07 | 2.932e+12 | near | G+q+r | 2 | 0.265 | 0.00105 | 1.21e-08 | confirmed | 7.37e-10 |
| QCD_Consistent__15 | several | 6.894e+07, 6.894e+07, 8.118e+07 | 1.213e+06 | far | G+q+r | 2 | 6.74e+06 | 0.000327 | 4.33e-11 | confirmed | 1.44e-08 |
| QCD_Consistent__16 | several | 3.586e+07, 2.197e+07, 4.972e+07 | 1.828e+12 | near | G+q+r | 3 | 0.0651 | 0.000323 | 5.66e-08 | confirmed | 1.94e-11 |
| QCD_Consistent__17 | several | 4.223e+07, 3.586e+07, 4.972e+07 | 1.599e+06 | far | G+q+r | 4 | 2.07e+06 | 0.000722 | 7.87e-10 | confirmed | 7.06e-10 |
| QCD_Consistent__18 | several | 8.366e+05, 3.696e+05, 1.16e+06 | 4.028e+08 | near | G+q+r | 2 | 15.1 | 0.0122 | 2.18e-07 | confirmed | 2.7e-11 |
| QCD_Consistent__19 | several | 3.092e+06, 1.366e+06, 4.287e+06 | 2.529e+04 | far | G+q+r | 4 | 1.31e+06 | 0.00383 | 9e-06 | confirmed | 4.48e-10 |
| QCD_Consistent__20 | several | 4.287e+06, 3.092e+06, 5.048e+06 | 1.455e+04 | near | G+q+r | 2 | 5.35e+06 | 0.000894 | 4.23e-07 | confirmed | 2.78e-11 |
| QCD_Consistent__22 | near an end | 1.366e+06, 1.16e+06, 1.366e+06 | 8.838e+10 | near | G+q+r | 1 | 0.0881 | 0.000325 | 1.25e-06 | confirmed | 7.9e-14 |
| QCD_Consistent__23 | near an end | 9.851e+05, 7.105e+05, 1.16e+06 | 3.044e+05 | far | G+q+r | 1 | 1.39e+05 | 0.000838 | 5.51e-07 | confirmed | 6.73e-12 |
| QCD_Consistent__24 | near an end | 3.045e+07, 1.345e+07, 4.223e+07 | 5.845e+11 | near | G+q+r | 1 | 1.88 | 0.00126 | 1.54e-09 | confirmed | 2.16e-09 |
| QCD_Consistent__25 | near an end | 3.139e+05, 3.139e+05, 6.034e+05 | 5.838e+10 | near | G+r | 1 | 0.00501 | 0.0003 | 0.000209 | confirmed | 1.79e-15 |
| QCD_Consistent__26 | near-miss | 1.143e+07, 1.143e+07, 2.197e+07 | 2.329e+12 | near | G+r | 0 | 0.023 | 0.000145 | 1.37e-08 | confirmed | 1.21e-12 |
| QCD_Consistent__27 | near-miss | 1.345e+07, 1.865e+07, 3.045e+07 | 2.108e+06 | far | G+r | 0 | 0.0745 | 0.00153 | 3.26e-08 | confirmed | 2.07e-11 |
| QCD_Consistent__28 | near-miss | 2.586e+07, 3.045e+07, 4.972e+07 | 6.271e+12 | near | G+r | 0 | 0.0116 | 0.000277 | 1.25e-06 | confirmed | 1.01e-14 |
| QCD_Consistent__29 | near-miss | 5.943e+06, 3.045e+07, 3.586e+07 | 2.108e+06 | far | G-q+r | 0 | 6.21e+05 | 0.000749 | 9.96e-10 | confirmed | 3.35e-10 |
| QCD_Consistent__32 | late | 1.894e+06, 1.366e+06, 2.23e+06 | 1.455e+04 | near | G+q+r | 2 | 2.36e+06 | 0.000286 | 1.49e-06 | confirmed | 2.16e-11 |
| QCD_Consistent__36 | none | 8.366e+05, 7.105e+05, 1.16e+06 | 7.266e+10 | near | G+q+r | 0 | 0.109 | 0.000481 | 7.68e-06 | confirmed | 5.19e-15 |
| QCD_Consistent__37 | none | 6.998e+06, 9.703e+06, 1.143e+07 | 1.14e+12 | near | G+q+r | 0 | 0.0555 | 0.000268 | 1.1e-06 | confirmed | 1.17e-14 |
| QCD_Consistent__38 | none | 8.241e+06, 8.241e+06, 1.345e+07 | 8.647e+11 | near | G+q+r | 0 | 0.178 | 0.000169 | 4.93e-09 | confirmed | 2.01e-12 |
| QCD_Consistent__39 | none | 1.865e+07, 1.143e+07, 2.586e+07 | 1.309e+12 | near | G+q+r | 0 | 0.136 | 1.21e-05 | 4.14e-08 | confirmed | 1.12e-14 |
| QCD_Cosmology__00 | early | 7.105e+05, 7.105e+05, 7.105e+05 | 7.688e+10 | near | G+q+r | 1 | 0.00131 | 0.0313 | 1.88 | undecided | 4.75e-17 |
| QCD_Cosmology__01 | early | 2.23e+06, 2.23e+06, 2.23e+06 | 5.05e+05 | far | G+q+r | 1 | 13 | 5.17e-06 | 1.48e-08 | confirmed | 2.76e-13 |
| QCD_Cosmology__02 | early | 9.703e+06, 8.241e+06, 1.345e+07 | 9.579e+11 | near | G+q+r | 1 | 0.00773 | 0.000441 | 2.22e-06 | confirmed | 1.83e-13 |
| QCD_Cosmology__03 | early | 9.703e+06, 9.703e+06, 9.703e+06 | 8.778e+05 | far | G+q+r | 1 | 60.5 | 0.00178 | 0.0123 | confirmed | 2.08e-10 |
| QCD_Cosmology__04 | early | 1.143e+07, 6.998e+06, 1.584e+07 | 7.786e+11 | near | G+q+r | 1 | 0.00564 | 1.36e-05 | 2.32e-05 | confirmed | 6.61e-16 |
| QCD_Cosmology__05 | early | 1.345e+07, 1.345e+07, 1.345e+07 | 8.778e+05 | far | G+q+r | 1 | 84.2 | 0.000586 | 0.00408 | confirmed | 5.34e-10 |
| QCD_Cosmology__06 | early | 1.584e+07, 9.703e+06, 2.197e+07 | 8.695e+11 | near | G+q+r | 1 | 0.256 | 3.6e-05 | 6.99e-09 | confirmed | 1.16e-11 |
| QCD_Cosmology__07 | early | 2.586e+07, 2.586e+07, 2.586e+07 | 1.157e+06 | far | G+q+r | 1 | 0.804 | 0.00102 | 4.52e-09 | confirmed | 1.74e-10 |
| QCD_Cosmology__08 | partial | 1.387e+05, 1.633e+05, 2.665e+05 | 2.544e+10 | near | G+r | 1 | 0.00562 | 0.000128 | 0.000349 | confirmed | 1.67e-16 |
| QCD_Cosmology__09 | partial | 3.139e+05, 3.139e+05, 6.034e+05 | 2.905e+05 | far | G+r | 1 | 0.0787 | 9.05e-05 | 2.12e-05 | confirmed | 1.07e-14 |
| QCD_Cosmology__10 | partial | 7.105e+05, 9.851e+05, 1.366e+06 | 1.111e+11 | near | G+r | 1 | 0.0297 | 0.000509 | 1.61e-05 | confirmed | 1.96e-14 |
| QCD_Cosmology__11 | partial | 3.64e+06, 6.998e+06, 8.241e+06 | 1.157e+06 | far | G+r | 1 | 0.0111 | 0.000232 | 2.4e-05 | confirmed | 3.94e-15 |
| QCD_Cosmology__12 | partial | 3.045e+07, 3.045e+07, 5.855e+07 | 5.33e+12 | near | G+r | 1 | 0.0455 | 0.000456 | 1.86e-05 | confirmed | 2.43e-13 |
| QCD_Cosmology__13 | partial | 9.558e+07, 1.325e+08, 1.838e+08 | 4.61e+06 | far | G+r | 1 | 0.0143 | 8.75e-05 | 0.000168 | confirmed | 2.47e-15 |
| QCD_Cosmology__14 | several | 2.548e+08, 1.838e+08, 3e+08 | 2.121e+12 | near | G+q+r | 4 | 2.25 | 0.0028 | 1.39e-11 | confirmed | 2.16e-07 |
| QCD_Cosmology__15 | several | 1.561e+08, 1.126e+08, 2.164e+08 | 1.157e+06 | far | G+q+r | 4 | 7.56 | 0.000643 | 1.04e-11 | confirmed | 2.42e-08 |
| QCD_Cosmology__16 | several | 8.118e+07, 5.855e+07, 1.126e+08 | 1.369e+12 | near | G+q+r | 3 | 2.63 | 0.000641 | 2.06e-11 | confirmed | 8.04e-08 |
| QCD_Cosmology__17 | several | 1.561e+08, 6.894e+07, 2.164e+08 | 2.012e+06 | far | G+q+r | 2 | 7.85 | 0.00143 | 2.44e-11 | confirmed | 1.28e-06 |
| QCD_Cosmology__18 | several | 3.045e+07, 2.586e+07, 3.586e+07 | 1.764e+12 | near | G+q+r | 2 | 0.0452 | 0.0004 | 1.04e-07 | confirmed | 2.19e-11 |
| QCD_Cosmology__19 | several | 1.894e+06, 1.366e+06, 2.23e+06 | 2.413e+04 | far | G+q+r | 2 | 1.75e+03 | 7.13e-07 | 1.62e-08 | confirmed | 3.8e-14 |
| QCD_Cosmology__20 | several | 2.197e+07, 1.584e+07, 2.586e+07 | 3.756e+08 | near | G+q+r | 2 | 657 | 3.76e-08 | 1.8e-08 | confirmed | 2.46e-15 |
| QCD_Cosmology__21 | several | 2.197e+07, 1.345e+07, 2.586e+07 | 1.831e+04 | far | G+q+r | 2 | 7.97e+03 | 1.19e-05 | 5.66e-09 | confirmed | 8.47e-12 |
| QCD_Cosmology__22 | near an end | 1.584e+07, 1.345e+07, 2.197e+07 | 1.075e+12 | near | G+q+r | 1 | 0.202 | 0.000803 | 1.58e-08 | confirmed | 7.67e-11 |
| QCD_Cosmology__23 | near an end | 1.143e+07, 9.703e+06, 1.345e+07 | 8.594e+11 | near | G+q+r | 1 | 3.67e-05 | 0.787 | 5.32 | undecided | 1.64e-09 |
| QCD_Cosmology__24 | near an end | 1.345e+07, 1.345e+07, 1.345e+07 | 8.594e+11 | near | G+q+r | 1 | 3.91e-05 | 0.000907 | 4.69e-09 | confirmed | 3.4e-13 |
| QCD_Cosmology__25 | near an end | 1.894e+06, 1.608e+06, 2.23e+06 | 5.05e+05 | far | G+q+r | 1 | 12 | 5.47e-05 | 1.06e-08 | confirmed | 3.42e-12 |
| QCD_Cosmology__26 | near-miss | 1.584e+07, 1.584e+07, 3.045e+07 | 2.609e+12 | near | G+r | 0 | 0.0563 | 0.00118 | 2.9e-07 | confirmed | 9.79e-13 |
| QCD_Cosmology__27 | near-miss | 9.703e+06, 9.703e+06, 1.865e+07 | 1.526e+06 | far | G+r | 0 | 0.339 | 0.000267 | 1.28e-08 | confirmed | 2.99e-11 |
| QCD_Cosmology__28 | near-miss | 1.143e+07, 1.143e+07, 2.197e+07 | 1.764e+12 | near | G+r | 0 | 0.0992 | 7.49e-06 | 1.8e-08 | confirmed | 1.06e-13 |
| QCD_Cosmology__29 | near-miss | 1.865e+07, 1.865e+07, 3.586e+07 | 2.012e+06 | far | G+r | 0 | 0.0859 | 0.000502 | 7.11e-09 | confirmed | 1.6e-11 |
| QCD_Cosmology__32 | late | 1.894e+06, 1.366e+06, 2.23e+06 | 1.388e+04 | near | G+q+r | 1 | 2.4e+06 | 0.352 | 2.35 | undecided | 3.02e-09 |
| QCD_Cosmology__36 | none | 6.034e+05, 7.105e+05, 7.105e+05 | 7.688e+10 | near | G+q+r | 0 | 0.0332 | 0.0179 | 0.00715 | confirmed | 1.89e-17 |
| QCD_Cosmology__37 | none | 8.241e+06, 8.241e+06, 1.345e+07 | 9.579e+11 | near | G+q+r | 0 | 0.0644 | 0.000175 | 1.98e-06 | confirmed | 1.7e-13 |
| QCD_Cosmology__38 | none | 9.703e+06, 6.998e+06, 1.584e+07 | 7.786e+11 | near | G+q+r | 0 | 0.108 | 0.000582 | 4.23e-07 | confirmed | 1.44e-15 |
| QCD_Cosmology__39 | none | 1.865e+07, 9.703e+06, 2.197e+07 | 8.695e+11 | near | G+q+r | 0 | 0.79 | 9.85e-05 | 2.2e-08 | confirmed | 7.31e-13 |

### Long calls: reference by FCC alone over the whole call

| call | class | k, q, r | z_r | near/far | group | roots | phase, rad | err | e_ref | verdict | in total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LambdaCDM__15 | several | 1.922e+05, 1.178e+05, 2.264e+05 | 229.6 | far | G+q+r | 2 | 8.1e+07 | 1.55e-05 | 1.06e-07 | confirmed | 4.73e-13 |
| LambdaCDM__17 | several | 2.665e+05, 1.633e+05, 3.139e+05 | 229.6 | far | G+q+r | 2 | 1.12e+08 | 2.3e-05 | 1.78e-07 | confirmed | 7.87e-13 |
| LambdaCDM__19 | several | 5.943e+06, 3.64e+06, 6.998e+06 | 229.6 | far | G+q+r | 2 | 2.5e+09 | 0.000818 | 9.14e-06 | confirmed | 2.94e-12 |
| LambdaCDM__21 | several | 5.855e+07, 4.972e+07, 5.855e+07 | 174.1 | far | G+q+r | 2 | 3.05e+10 | 0.00462 | 1.81e-07 | confirmed | 1.59e-09 |
| LambdaCDM__30 | late | 1.633e+05, 5.048e+06, 5.048e+06 | 1.586 | near | G+q+r | 1 | 4.13e+09 | 0.00153 | 8.08e-07 | confirmed | 5.43e-13 |
| LambdaCDM__31 | late | 6.034e+05, 3.139e+05, 8.366e+05 | 132.1 | far | G+q+r | 1 | 3.88e+08 | 7.48e-06 | 5.46e-07 | confirmed | 3.77e-13 |
| LambdaCDM__33 | late | 5.943e+06, 5.048e+06, 6.998e+06 | 100.2 | far | G+q+r | 1 | 4.6e+09 | 0.000967 | 1.28e-05 | confirmed | 2.24e-11 |
| LambdaCDM__34 | late | 1.865e+07, 3.045e+07, 4.223e+07 | 693.5 | near | G+q+r | 1 | 2.95e+09 | 0.00439 | 1.62e-06 | confirmed | 4.4e-11 |
| LambdaCDM__35 | late | 8.118e+07, 6.894e+07, 1.325e+08 | 57.64 | far | G+q+r | 1 | 8.68e+10 | 0.0183 | 1.51e-06 | confirmed | 4.14e-09 |
| QCD_Consistent__21 | several | 3.045e+07, 2.197e+07, 4.223e+07 | 76.13 | far | G+q+r | 3 | 2.86e+10 | 0.000761 | 3.99e-09 | confirmed | 3.16e-08 |
| QCD_Consistent__30 | late | 1.633e+05, 5.048e+06, 5.048e+06 | 1.587 | near | G+q+r | 1 | 4.13e+09 | 0.00246 | 3.49e-07 | confirmed | 9.18e-12 |
| QCD_Consistent__31 | late | 6.034e+05, 3.139e+05, 8.366e+05 | 132.3 | far | G+q+r | 1 | 3.87e+08 | 0.000121 | 1.23e-06 | confirmed | 2.96e-12 |
| QCD_Consistent__33 | late | 5.943e+06, 5.048e+06, 6.998e+06 | 100.4 | far | G+q+r | 1 | 4.59e+09 | 0.000126 | 1.03e-06 | confirmed | 4.95e-12 |
| QCD_Consistent__34 | late | 1.865e+07, 3.045e+07, 4.223e+07 | 695.1 | near | G+q+r | 1 | 2.95e+09 | 2.86e-05 | 1.7e-09 | confirmed | 9.22e-11 |
| QCD_Consistent__35 | late | 8.118e+07, 6.894e+07, 1.325e+08 | 57.74 | far | G+q+r | 1 | 8.67e+10 | 8.78e-05 | 1.35e-08 | confirmed | 3.72e-09 |
| QCD_Cosmology__30 | late | 1.633e+05, 5.048e+06, 5.048e+06 | 1.551 | near | G+q+r | 1 | 4.13e+09 | 1.2e+03 | 573 | missed | 1.13e-07 |
| QCD_Cosmology__31 | late | 6.034e+05, 3.139e+05, 8.366e+05 | 129.3 | far | G+q+r | 1 | 3.95e+08 | 0.34 | 2.13 | undecided | 1.1e-10 |
| QCD_Cosmology__33 | late | 5.943e+06, 5.048e+06, 6.998e+06 | 98.05 | far | G+q+r | 1 | 4.68e+09 | 0.0496 | 0.31 | confirmed | 9.93e-10 |
| QCD_Cosmology__34 | late | 1.865e+07, 3.045e+07, 4.223e+07 | 679 | near | G+q+r | 1 | 2.96e+09 | 0.447 | 1.78 | undecided | 3.61e-08 |
| QCD_Cosmology__35 | late | 8.118e+07, 6.894e+07, 1.325e+08 | 56.41 | far | G+q+r | 1 | 8.83e+10 | 0.271 | 0.629 | confirmed | 2.71e-08 |
