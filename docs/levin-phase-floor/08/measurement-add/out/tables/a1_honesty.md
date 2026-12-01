# levin-phase-floor 08 Part A″: table A1, honesty (as table 4), on Part A's scored set

Columns: state/columns_tables_add.md. Scored set: Part A's, 493 calls. The rule's own set over tree and VKD, VKDV, VKDH5, VKDH20, VKDH60: 493 calls; entering 0, leaving 0.

## Reproduction of Part A's VKD and VKDV (section 9.2.4 item 3)

- VKD: {'equal': 2534, 'not compared': 1760}
- VKDV: {'equal': 2534, 'not compared': 1760}
- differing: none

## Verdicts

| code | honest | dishonest | unconverged | conv lost / gained (4,294) | touched | qualifies | new dishonest | carriers dishonest |
|---|---|---|---|---|---|---|---|---|
| tree | 480 | 12 | 1 | – | – | – |  |  |
| VKD | 492 | 0 | 1 | 0 / 0 | 812 | yes |  |  |
| VKDV | 492 | 0 | 1 | 0 / 0 | 1244 | yes |  |  |
| VKDH5 | 492 | 0 | 1 | 0 / 0 | 970 | yes |  |  |
| VKDH20 | 492 | 0 | 1 | 0 / 0 | 812 | yes |  |  |
| VKDH60 | 492 | 0 | 1 | 0 / 0 | 812 | yes |  |  |
| VKD(A) | 492 | 0 | 1 | 0 / 0 | 770 | yes |  |  |
| VKDV(A) | 492 | 0 | 1 | 0 / 0 | 968 | yes |  |  |

### By set

- **Ra**: tree 60/0/0; VKD 60/0/0; VKDV 60/0/0; VKDH5 60/0/0; VKDH20 60/0/0; VKDH60 60/0/0; VKD(A) 60/0/0; VKDV(A) 60/0/0
- **Rb**: tree 58/2/0; VKD 60/0/0; VKDV 60/0/0; VKDH5 60/0/0; VKDH20 60/0/0; VKDH60 60/0/0; VKD(A) 60/0/0; VKDV(A) 60/0/0
- **Rt**: tree 60/0/0; VKD 60/0/0; VKDV 60/0/0; VKDH5 60/0/0; VKDH20 60/0/0; VKDH60 60/0/0; VKD(A) 60/0/0; VKDV(A) 60/0/0
- **refs7**: tree 8/6/0; VKD 14/0/0; VKDV 14/0/0; VKDH5 14/0/0; VKDH20 14/0/0; VKDH60 14/0/0; VKD(A) 14/0/0; VKDV(A) 14/0/0
- **regression**: tree 294/0/1; VKD 294/0/1; VKDV 294/0/1; VKDH5 294/0/1; VKDH20 294/0/1; VKDH60 294/0/1; VKD(A) 294/0/1; VKDV(A) 294/0/1
- **regression R2-28**: tree 0/4/0; VKD 4/0/0; VKDV 4/0/0; VKDH5 4/0/0; VKDH20 4/0/0; VKDH60 4/0/0; VKD(A) 4/0/0; VKDV(A) 4/0/0

### The carriers (ratio |v − ref| / abserr, verdict)

| call | tree | VKD | VKDV | VKDH5 | VKDH20 | VKDH60 | VKD(A) | VKDV(A) |
|---|---|---|---|---|---|---|---|---|
| R:a:R2-28 | 1.1 dish | 0.515 hone | 0.000168 hone | 0.000132 hone | 0.00013 hone | 0.00866 hone | 0.515 hone | 0.000168 hone |
| R:a:R2-28~o | 1.1 dish | 0.515 hone | 0.000169 hone | 0.000133 hone | 0.00013 hone | 0.00866 hone | 0.515 hone | 0.000169 hone |
| R:a:W2-0-12977-5 | 0.0498 hone | 0.0473 hone | 0.00033 hone | 0.00033 hone | 0.000239 hone | 0.000261 hone | 0.0473 hone | 0.00033 hone |
| R:a:W2-0-12977-5~o | 0.00531 hone | 0.00525 hone | 0.00256 hone | 0.00215 hone | 0.000831 hone | 6.03e-05 hone | 0.00525 hone | 0.00256 hone |
| R:c-1e-7-0-13757-5 | 1.1 dish | 0.515 hone | 0.000168 hone | 0.000132 hone | 0.00013 hone | 0.00866 hone | 0.515 hone | 0.000168 hone |
| R:c-1e-8-0-13757-5 | 1.1 dish | 0.515 hone | 0.000169 hone | 0.000133 hone | 0.00013 hone | 0.00866 hone | 0.515 hone | 0.000169 hone |
| h-1e-7-0-12591|g5 | 0.851 hone | 0.46 hone | 1.43e-05 hone | 4.1e-06 hone | 1.21e-06 hone | 9.62e-06 hone | 0.46 hone | 1.43e-05 hone |
| h-1e-7-0-12977|g3 | 2.35 dish | 0.000125 hone | 0.000183 hone | 0.000149 hone | 0.000213 hone | 0.000125 hone | 0.000125 hone | 0.000183 hone |
| h-1e-7-0-33699|g4 | 0.344 hone | 0.00621 hone | 9.9e-07 hone | 9.9e-07 hone | 2.36e-06 hone | 0.00621 hone | 0.00621 hone | 9.9e-07 hone |
| h-1e-7-0-33853|g4 | 0.418 hone | 5.19e-07 hone | 6.51e-06 hone | 2.83e-05 hone | 5.19e-07 hone | 5.19e-07 hone | 5.19e-07 hone | 6.51e-06 hone |
| h-1e-7-3-13905|g2 | 0.536 hone | 0.000621 hone | 2.63e-05 hone | 1.18e-05 hone | 4.84e-05 hone | 4.48e-05 hone | 0.000621 hone | 2.63e-05 hone |
| h-1e-7-3-13905|g3 | 0.536 hone | 0.000621 hone | 2.63e-05 hone | 1.18e-05 hone | 4.84e-05 hone | 4.48e-05 hone | 0.000621 hone | 2.63e-05 hone |
| h-1e-7-3-37337|g1 | 1.12 dish | 0.528 hone | 8.23e-05 hone | 8.48e-05 hone | 5.72e-05 hone | 0.000647 hone | 0.528 hone | 8.23e-05 hone |
| h-1e-8-0-12591|g5 | 2.87 dish | 0.0892 hone | 0.000119 hone | 4.05e-05 hone | 0.000112 hone | 0.000177 hone | 0.0892 hone | 0.000119 hone |
| h-1e-8-0-12977|g3 | 0.000267 hone | 0.000265 hone | 0.000937 hone | 0.000637 hone | 0.0011 hone | 0.000273 hone | 0.000265 hone | 0.000937 hone |
| h-1e-8-0-33699|g4 | 1.68 dish | 0.0444 hone | 9.4e-05 hone | 9.4e-05 hone | 5.96e-05 hone | 0.0444 hone | 0.0444 hone | 9.4e-05 hone |
| h-1e-8-0-33853|g4 | 4.18 dish | 0.000441 hone | 0.000998 hone | 0.00072 hone | 0.000441 hone | 0.000441 hone | 0.000441 hone | 0.000998 hone |
| h-1e-8-3-13905|g2 | 0.000917 hone | 0.000915 hone | 2.31e-05 hone | 0.00016 hone | 0.000944 hone | 0.000902 hone | 0.000915 hone | 2.31e-05 hone |
| h-1e-8-3-13905|g3 | 0.000917 hone | 0.000915 hone | 2.31e-05 hone | 0.00016 hone | 0.000944 hone | 0.000902 hone | 0.000915 hone | 2.31e-05 hone |
| h-1e-8-3-37337|g1 | 2.99 dish | 0.00273 hone | 0.0003 hone | 0.000311 hone | 1.06e-05 hone | 0.00273 hone | 0.00273 hone | 0.0003 hone |

### (Rb) (scored where spread < min abserr / 10, Part A's flag)

| call | scored | spread | tree | VKD | VKDV | VKDH5 | VKDH20 | VKDH60 | VKD(A) | VKDV(A) |
|---|---|---|---|---|---|---|---|---|---|---|
| h-1e-7-0-13761|g4 | True | 1.2e-43 | 0.0271 hone | 0.0263 hone | 0.000254 hone | 0.000252 hone | 0.00027 hone | 0.000272 hone | 0.0263 hone | 0.000254 hone |
| h-1e-7-0-1866|g3 | True | 3.5e-43 | 0.00196 hone | 0.00196 hone | 0.00212 hone | 0.00212 hone | 0.00211 hone | 0.00209 hone | 0.00196 hone | 0.00212 hone |
| h-1e-7-0-1872|g3 | True | 1.3e-40 | 0.00798 hone | 0.00787 hone | 0.011 hone | 0.00589 hone | 0.00785 hone | 0.00786 hone | 0.00787 hone | 0.011 hone |
| h-1e-7-0-33648|g6 | True | 2.3e-42 | 0.0107 hone | 0.0104 hone | 0.00723 hone | 0.00995 hone | 0.00255 hone | 0.0104 hone | 0.0104 hone | 0.00723 hone |
| h-1e-7-0-33786|g5 | True | 1.3e-38 | 8.46e-05 hone | 8.46e-05 hone | 7.8e-06 hone | 7.8e-06 hone | 7.8e-06 hone | 8.46e-05 hone | 8.46e-05 hone | 7.8e-06 hone |
| h-1e-7-0-34038|g2 | True | 5.9e-43 | 1.69e-06 hone | 1.69e-06 hone | 2.9e-08 hone | 2.9e-08 hone | 9.36e-07 hone | 1.69e-06 hone | 1.69e-06 hone | 2.9e-08 hone |
| h-1e-7-1-10768|g2 | True | 1.3e-42 | 0.00659 hone | 0.0065 hone | 0.00026 hone | 0.000145 hone | 0.00649 hone | 0.0065 hone | 0.0065 hone | 0.00026 hone |
| h-1e-7-1-10772|g4 | True | 7.7e-40 | 6.56e-05 hone | 6.56e-05 hone | 1.36e-05 hone | 1.36e-05 hone | 1.36e-05 hone | 6.56e-05 hone | 6.56e-05 hone | 1.36e-05 hone |
| h-1e-7-1-11053|g1 | True | 9.8e-42 | 0.0374 hone | 0.0357 hone | 0.000124 hone | 0.000185 hone | 0.00279 hone | 0.0357 hone | 0.0357 hone | 0.000124 hone |
| h-1e-7-1-14044|g1 | True | 5.3e-43 | 0.00346 hone | 0.00299 hone | 0.132 hone | 0.003 hone | 0.003 hone | 0.00299 hone | 0.00299 hone | 0.132 hone |
| h-1e-7-1-1743|g1 | True | 5.2e-43 | 0.0534 hone | 0.0522 hone | 0.0744 hone | 0.0522 hone | 0.0522 hone | 0.0522 hone | 0.0522 hone | 0.0744 hone |
| h-1e-7-1-2023|g4 | True | 4.6e-43 | 0.916 hone | 0.477 hone | 0.000139 hone | 0.000142 hone | 8.98e-05 hone | 0.000691 hone | 0.477 hone | 0.000139 hone |
| h-1e-7-1-2167|g2 | True | 1.7e-45 | 0.0112 hone | 0.0111 hone | 3.54e-06 hone | 9.92e-06 hone | 3.94e-06 hone | 0.000148 hone | 0.0111 hone | 3.54e-06 hone |
| h-1e-7-1-34607|g2 | True | 1.8e-42 | 0.0196 hone | 0.0192 hone | 4.96e-06 hone | 2.27e-05 hone | 0.000434 hone | 0.0192 hone | 0.0192 hone | 4.96e-06 hone |
| h-1e-7-1-35481|g3 | True | 6.7e-46 | 0.00263 hone | 0.00263 hone | 0.00283 hone | 0.00282 hone | 0.0028 hone | 0.00263 hone | 0.00263 hone | 0.00283 hone |
| h-1e-7-1-35510|g3 | True | 8.8e-45 | 0.00695 hone | 0.0069 hone | 0.00017 hone | 0.000169 hone | 0.000174 hone | 0.0069 hone | 0.0069 hone | 0.00017 hone |
| h-1e-7-2-1330|g5 | True | 1e-44 | 0.676 hone | 0.427 hone | 0.0725 hone | 0.0725 hone | 0.0669 hone | 0.425 hone | 0.427 hone | 0.0725 hone |
| h-1e-7-2-13630|g5 | True | 2.5e-46 | 0.00378 hone | 0.00376 hone | 9.51e-05 hone | 9.61e-05 hone | 9.87e-05 hone | 0.00397 hone | 0.00376 hone | 9.51e-05 hone |
| h-1e-7-2-13663|g4 | True | 3.9e-47 | 0.00209 hone | 0.00208 hone | 0.000253 hone | 0.000253 hone | 0.000309 hone | 0.00203 hone | 0.00208 hone | 0.000253 hone |
| h-1e-7-2-1437|g2 | True | 1.1e-44 | 0.0521 hone | 0.0442 hone | 4.48e-05 hone | 4.52e-06 hone | 0.003 hone | 0.0442 hone | 0.0442 hone | 4.48e-05 hone |
| h-1e-7-2-21570|g5 | True | 3.9e-45 | 0.0314 hone | 0.028 hone | 0.00466 hone | 0.00466 hone | 0.00841 hone | 0.028 hone | 0.028 hone | 0.00466 hone |
| h-1e-7-2-21710|g3 | True | 2.8e-40 | 1.1 dish | 0.523 hone | 6.36e-05 hone | 6.36e-05 hone | 6.36e-05 hone | 6.64e-05 hone | 0.523 hone | 6.36e-05 hone |
| h-1e-7-2-21924|g3 | True | 2e-42 | 0.00477 hone | 0.00477 hone | 0.0047 hone | 0.0047 hone | 0.00472 hone | 0.00477 hone | 0.00477 hone | 0.0047 hone |
| h-1e-7-2-21957|g6 | True | 7.6e-39 | 0.0771 hone | 0.0707 hone | 0.0208 hone | 0.0187 hone | 0.00684 hone | 0.0707 hone | 0.0707 hone | 0.0208 hone |
| h-1e-7-2-35016|g3 | True | 4.8e-40 | 0.000478 hone | 0.000478 hone | 9.06e-06 hone | 1.04e-05 hone | 0.000201 hone | 0.000154 hone | 0.000478 hone | 9.06e-06 hone |
| h-1e-7-2-37528|g5 | True | 3.2e-44 | 0.0348 hone | 0.0344 hone | 0.0215 hone | 0.0215 hone | 0.0215 hone | 0.0344 hone | 0.0344 hone | 0.0215 hone |
| h-1e-7-3-34403|g3 | True | 8.5e-38 | 0.00413 hone | 0.00411 hone | 4.69e-05 hone | 5.21e-05 hone | 5e-05 hone | 0.00407 hone | 0.00411 hone | 4.69e-05 hone |
| h-1e-7-3-37320|g4 | True | 8.6e-41 | 9.74e-05 hone | 9.74e-05 hone | 2.82e-05 hone | 2.14e-05 hone | 6.04e-05 hone | 9.74e-05 hone | 9.74e-05 hone | 2.82e-05 hone |
| h-1e-7-3-843|g2 | True | 3e-41 | 8.12e-06 hone | 8.12e-06 hone | 1.09e-05 hone | 1.09e-05 hone | 1.09e-05 hone | 8.12e-06 hone | 8.12e-06 hone | 1.09e-05 hone |
| h-1e-7-3-985|g4 | True | 1.8e-38 | 1.11e-05 hone | 1.11e-05 hone | 1.05e-06 hone | 1.05e-06 hone | 4.68e-06 hone | 1.11e-05 hone | 1.11e-05 hone | 1.05e-06 hone |
| h-1e-8-0-13761|g4 | True | 1.2e-43 | 0.0271 hone | 0.0263 hone | 0.000254 hone | 0.000252 hone | 0.00027 hone | 0.000271 hone | 0.0263 hone | 0.000254 hone |
| h-1e-8-0-1866|g3 | True | 3.5e-43 | 0.00196 hone | 0.00196 hone | 0.00212 hone | 0.00212 hone | 0.00211 hone | 0.00208 hone | 0.00196 hone | 0.00212 hone |
| h-1e-8-0-1872|g3 | True | 1.3e-40 | 0.00798 hone | 0.00787 hone | 0.011 hone | 0.00589 hone | 0.00785 hone | 0.00786 hone | 0.00787 hone | 0.011 hone |
| h-1e-8-0-33648|g6 | True | 2.3e-42 | 0.0107 hone | 0.0104 hone | 0.00723 hone | 0.00995 hone | 0.00255 hone | 0.0104 hone | 0.0104 hone | 0.00723 hone |
| h-1e-8-0-33786|g5 | True | 1.3e-38 | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone |
| h-1e-8-0-34038|g2 | True | 5.9e-43 | 1.69e-06 hone | 1.69e-06 hone | 2.9e-08 hone | 2.9e-08 hone | 9.36e-07 hone | 1.69e-06 hone | 1.69e-06 hone | 2.9e-08 hone |
| h-1e-8-1-10768|g2 | True | 1.3e-42 | 0.00659 hone | 0.0065 hone | 0.00026 hone | 0.000145 hone | 0.00649 hone | 0.0065 hone | 0.0065 hone | 0.00026 hone |
| h-1e-8-1-10772|g4 | True | 7.7e-40 | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone |
| h-1e-8-1-11053|g1 | True | 9.8e-42 | 0.0374 hone | 0.0357 hone | 0.000124 hone | 0.000185 hone | 0.00279 hone | 0.0357 hone | 0.0357 hone | 0.000124 hone |
| h-1e-8-1-14044|g1 | True | 5.3e-43 | 0.00346 hone | 0.00299 hone | 0.132 hone | 0.003 hone | 0.003 hone | 0.00299 hone | 0.00299 hone | 0.132 hone |
| h-1e-8-1-1743|g1 | True | 5.2e-43 | 0.0534 hone | 0.0522 hone | 0.0744 hone | 0.0522 hone | 0.0522 hone | 0.0522 hone | 0.0522 hone | 0.0744 hone |
| h-1e-8-1-2023|g4 | True | 4.6e-43 | 0.916 hone | 0.477 hone | 0.000139 hone | 0.000142 hone | 8.96e-05 hone | 0.000691 hone | 0.477 hone | 0.000139 hone |
| h-1e-8-1-2167|g2 | True | 1.7e-45 | 0.0112 hone | 0.0111 hone | 1.42e-06 hone | 4.96e-06 hone | 1.02e-06 hone | 0.000153 hone | 0.0111 hone | 1.42e-06 hone |
| h-1e-8-1-34607|g2 | True | 1.8e-42 | 0.0196 hone | 0.0192 hone | 4.96e-06 hone | 2.27e-05 hone | 0.000434 hone | 0.0192 hone | 0.0192 hone | 4.96e-06 hone |
| h-1e-8-1-35481|g3 | True | 6.7e-46 | 0.00263 hone | 0.00263 hone | 0.00283 hone | 0.00282 hone | 0.0028 hone | 0.00263 hone | 0.00263 hone | 0.00283 hone |
| h-1e-8-1-35510|g3 | True | 8.8e-45 | 0.00695 hone | 0.0069 hone | 0.000169 hone | 0.000168 hone | 0.000174 hone | 0.0069 hone | 0.0069 hone | 0.000169 hone |
| h-1e-8-2-1330|g5 | True | 1e-44 | 0.676 hone | 0.427 hone | 0.0725 hone | 0.0725 hone | 0.0669 hone | 0.425 hone | 0.427 hone | 0.0725 hone |
| h-1e-8-2-13630|g5 | True | 2.5e-46 | 0.00378 hone | 0.00376 hone | 9.53e-05 hone | 9.63e-05 hone | 9.9e-05 hone | 0.00397 hone | 0.00376 hone | 9.53e-05 hone |
| h-1e-8-2-13663|g4 | True | 3.9e-47 | 0.00209 hone | 0.00208 hone | 0.000254 hone | 0.000254 hone | 0.00031 hone | 0.00203 hone | 0.00208 hone | 0.000254 hone |
| h-1e-8-2-1437|g2 | True | 1.1e-44 | 0.0521 hone | 0.0442 hone | 4.48e-05 hone | 4.52e-06 hone | 0.003 hone | 0.0442 hone | 0.0442 hone | 4.48e-05 hone |
| h-1e-8-2-21570|g5 | True | 3.9e-45 | 0.0314 hone | 0.028 hone | 0.00466 hone | 0.00466 hone | 0.00841 hone | 0.028 hone | 0.028 hone | 0.00466 hone |
| h-1e-8-2-21710|g3 | True | 2.8e-40 | 1.1 dish | 0.523 hone | 6.36e-05 hone | 6.36e-05 hone | 6.36e-05 hone | 6.64e-05 hone | 0.523 hone | 6.36e-05 hone |
| h-1e-8-2-21924|g3 | True | 2e-42 | 0.00477 hone | 0.00477 hone | 0.0047 hone | 0.0047 hone | 0.00472 hone | 0.00477 hone | 0.00477 hone | 0.0047 hone |
| h-1e-8-2-21957|g6 | True | 7.6e-39 | 0.0771 hone | 0.0707 hone | 0.0208 hone | 0.0187 hone | 0.00684 hone | 0.0707 hone | 0.0707 hone | 0.0208 hone |
| h-1e-8-2-35016|g3 | True | 4.8e-40 | 0.000535 hone | 0.000535 hone | 2.79e-05 hone | 3.21e-05 hone | 0.000647 hone | 0.000496 hone | 0.000535 hone | 2.79e-05 hone |
| h-1e-8-2-37528|g5 | True | 3.2e-44 | 0.0348 hone | 0.0344 hone | 0.0215 hone | 0.0215 hone | 0.0215 hone | 0.0344 hone | 0.0344 hone | 0.0215 hone |
| h-1e-8-3-34403|g3 | True | 8.5e-38 | 0.0294 hone | 0.0285 hone | 6.67e-05 hone | 2.99e-05 hone | 6.24e-05 hone | 0.0285 hone | 0.0285 hone | 6.67e-05 hone |
| h-1e-8-3-37320|g4 | True | 8.6e-41 | 9.66e-05 hone | 9.66e-05 hone | 2.89e-05 hone | 2.22e-05 hone | 5.96e-05 hone | 9.67e-05 hone | 9.66e-05 hone | 2.89e-05 hone |
| h-1e-8-3-843|g2 | True | 3e-41 | 8.12e-06 hone | 8.12e-06 hone | 1.09e-05 hone | 1.09e-05 hone | 1.09e-05 hone | 8.12e-06 hone | 8.12e-06 hone | 1.09e-05 hone |
| h-1e-8-3-985|g4 | True | 1.8e-38 | 7.38e-05 hone | 7.38e-05 hone | 0.000207 hone | 0.000207 hone | 5.46e-05 hone | 7.38e-05 hone | 7.38e-05 hone | 0.000207 hone |
