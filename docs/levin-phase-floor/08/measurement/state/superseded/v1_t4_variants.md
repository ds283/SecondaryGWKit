# levin-phase-floor 08 Part A: table 4, the variants on the referenced calls, the carriers and (Rb)

| code | honest | dishonest | unconverged | conv lost / gained | qualifies | new dishonest | carriers dishonest |
|---|---|---|---|---|---|---|---|
| tree | 480 | 12 | 1 | – / – | – |  |  |
| VKR | 492 | 0 | 1 | – / – | yes |  |  |
| VKR5 | 492 | 0 | 1 | – / – | yes |  |  |
| VKD | 492 | 0 | 1 | – / – | yes |  |  |
| VKDV | 492 | 0 | 1 | – / – | yes |  |  |
| VCKR | 478 | 0 | 15 | 16 / – | yes |  |  |
| VN2R | 488 | 4 | 1 | – / – | no |  | R:a:R2-28, R:a:R2-28~o, R:c-1e-7-0-13757-5, R:c-1e-8-0-13757-5 |

### By set (scored calls)

- Ra: tree {'honest': 60}; VKR {'honest': 60}; VKR5 {'honest': 60}; VKD {'honest': 60}; VKDV {'honest': 60}; VCKR {'honest': 60}; VN2R {'honest': 60}
- Rb: tree {'honest': 58, 'dishonest': 2}; VKR {'honest': 60}; VKR5 {'honest': 60}; VKD {'honest': 60}; VKDV {'honest': 60}; VCKR {'honest': 60}; VN2R {'honest': 60}
- Rt: tree {'honest': 60}; VKR {'honest': 60}; VKR5 {'honest': 60}; VKD {'honest': 60}; VKDV {'honest': 60}; VCKR {'honest': 60}; VN2R {'honest': 60}
- refs7: tree {'honest': 8, 'dishonest': 6}; VKR {'honest': 14}; VKR5 {'honest': 14}; VKD {'honest': 14}; VKDV {'honest': 14}; VCKR {'honest': 14}; VN2R {'honest': 14}
- regression: tree {'honest': 294, 'unconverged': 1}; VKR {'honest': 294, 'unconverged': 1}; VKR5 {'honest': 294, 'unconverged': 1}; VKD {'honest': 294, 'unconverged': 1}; VKDV {'honest': 294, 'unconverged': 1}; VCKR {'honest': 280, 'unconverged': 15}; VN2R {'honest': 294, 'unconverged': 1}
- regression R2-28: tree {'dishonest': 4}; VKR {'honest': 4}; VKR5 {'honest': 4}; VKD {'honest': 4}; VKDV {'honest': 4}; VCKR {'honest': 4}; VN2R {'dishonest': 4}

### The carriers (ratio |v - ref| / abserr, verdict)

| call | tree | VKR | VKR5 | VKD | VKDV | VCKR | VN2R |
|---|---|---|---|---|---|---|---|
| R:a:R2-28 | 1.1 dish | 0.0285 hone | 0.0285 hone | 0.515 hone | 0.000168 hone | 0.028 hone | 1.1 dish |
| R:a:R2-28~o | 1.1 dish | 0.0285 hone | 0.0285 hone | 0.515 hone | 0.000169 hone | 0.028 hone | 1.1 dish |
| R:a:W2-0-12977-5 | 0.0498 hone | 0.0498 hone | 0.0498 hone | 0.0473 hone | 0.00033 hone | 0.0865 hone | 0.0299 hone |
| R:a:W2-0-12977-5~o | 0.00531 hone | 0.00531 hone | 0.00531 hone | 0.00525 hone | 0.00256 hone | 0.00533 hone | 0.00531 hone |
| R:c-1e-7-0-13757-5 | 1.1 dish | 0.0285 hone | 0.0285 hone | 0.515 hone | 0.000168 hone | 0.028 hone | 1.1 dish |
| R:c-1e-8-0-13757-5 | 1.1 dish | 0.0285 hone | 0.0285 hone | 0.515 hone | 0.000169 hone | 0.028 hone | 1.1 dish |
| h-1e-7-0-12591|g5 | 0.851 hone | 0.0966 hone | 0.0966 hone | 0.46 hone | 1.43e-05 hone | 0.0966 hone | 0.108 hone |
| h-1e-7-0-12977|g3 | 2.35 dish | 0.000116 hone | 0.000125 hone | 0.000125 hone | 0.000183 hone | 0.000118 hone | 0.000125 hone |
| h-1e-7-0-33699|g4 | 0.344 hone | 0.00625 hone | 0.00625 hone | 0.00621 hone | 9.9e-07 hone | 0.00625 hone | 0.00625 hone |
| h-1e-7-0-33853|g4 | 0.418 hone | 5.19e-07 hone | 5.19e-07 hone | 5.19e-07 hone | 6.51e-06 hone | 5.19e-07 hone | 5.19e-07 hone |
| h-1e-7-3-13905|g2 | 0.536 hone | 0.000622 hone | 0.000622 hone | 0.000621 hone | 2.63e-05 hone | 0.000608 hone | 0.000622 hone |
| h-1e-7-3-13905|g3 | 0.536 hone | 0.000622 hone | 0.000622 hone | 0.000621 hone | 2.63e-05 hone | 0.000608 hone | 0.000622 hone |
| h-1e-7-3-37337|g1 | 1.12 dish | 0.000664 hone | 0.000664 hone | 0.528 hone | 8.23e-05 hone | 0.000657 hone | 0.000663 hone |
| h-1e-8-0-12591|g5 | 2.87 dish | 0.00297 hone | 0.00298 hone | 0.0892 hone | 0.000119 hone | 0.00297 hone | 0.098 hone |
| h-1e-8-0-12977|g3 | 0.000267 hone | 0.000347 hone | 0.000266 hone | 0.000265 hone | 0.000937 hone | 0.000329 hone | 0.000267 hone |
| h-1e-8-0-33699|g4 | 1.68 dish | 0.0465 hone | 0.0465 hone | 0.0444 hone | 9.4e-05 hone | 0.0465 hone | 0.0465 hone |
| h-1e-8-0-33853|g4 | 4.18 dish | 0.000442 hone | 0.000442 hone | 0.000441 hone | 0.000998 hone | 0.000442 hone | 0.000442 hone |
| h-1e-8-3-13905|g2 | 0.000917 hone | 0.000917 hone | 0.000917 hone | 0.000915 hone | 2.31e-05 hone | 0.000926 hone | 0.000917 hone |
| h-1e-8-3-13905|g3 | 0.000917 hone | 0.000917 hone | 0.000917 hone | 0.000915 hone | 2.31e-05 hone | 0.000926 hone | 0.000917 hone |
| h-1e-8-3-37337|g1 | 2.99 dish | 0.00274 hone | 0.00274 hone | 0.00273 hone | 0.0003 hone | 0.00272 hone | 0.00274 hone |

### (Rb) (scored: spread < min abserr / 10)

| call | scored | spread | tree | VKR | VKR5 | VKD | VKDV | VCKR | VN2R |
|---|---|---|---|---|---|---|---|---|---|
| h-1e-7-0-13761|g4 | True | 1.2e-43 | 0.0271 hone | 0.000228 hone | 0.000231 hone | 0.0263 hone | 0.000254 hone | 0.000223 hone | 0.000231 hone |
| h-1e-7-0-1866|g3 | True | 3.5e-43 | 0.00196 hone | 0.00196 hone | 0.00196 hone | 0.00196 hone | 0.00212 hone | 0.00196 hone | 0.00196 hone |
| h-1e-7-0-1872|g3 | True | 1.3e-40 | 0.00798 hone | 0.0073 hone | 0.00718 hone | 0.00787 hone | 0.011 hone | 0.00962 hone | 0.00683 hone |
| h-1e-7-0-33648|g6 | True | 2.3e-42 | 0.0107 hone | 0.00989 hone | 0.0107 hone | 0.0104 hone | 0.00723 hone | 0.00989 hone | 0.0107 hone |
| h-1e-7-0-33786|g5 | True | 1.3e-38 | 8.46e-05 hone | 8.46e-05 hone | 8.46e-05 hone | 8.46e-05 hone | 7.8e-06 hone | 8.46e-05 hone | 8.46e-05 hone |
| h-1e-7-0-34038|g2 | True | 5.9e-43 | 1.69e-06 hone | 1.69e-06 hone | 1.69e-06 hone | 1.69e-06 hone | 2.9e-08 hone | 1.69e-06 hone | 1.69e-06 hone |
| h-1e-7-1-10768|g2 | True | 1.3e-42 | 0.00659 hone | 0.00659 hone | 0.00659 hone | 0.0065 hone | 0.00026 hone | 0.00659 hone | 0.00659 hone |
| h-1e-7-1-10772|g4 | True | 7.7e-40 | 6.56e-05 hone | 6.56e-05 hone | 6.56e-05 hone | 6.56e-05 hone | 1.36e-05 hone | 6.56e-05 hone | 6.56e-05 hone |
| h-1e-7-1-11053|g1 | True | 9.8e-42 | 0.0374 hone | 0.0374 hone | 0.0374 hone | 0.0357 hone | 0.000124 hone | 0.0374 hone | 0.0374 hone |
| h-1e-7-1-14044|g1 | True | 5.3e-43 | 0.00346 hone | 0.00346 hone | 0.00346 hone | 0.00299 hone | 0.132 hone | 0.00194 hone | 0.00346 hone |
| h-1e-7-1-1743|g1 | True | 5.2e-43 | 0.0534 hone | 0.0534 hone | 0.0534 hone | 0.0522 hone | 0.0744 hone | 0.00643 hone | 0.0534 hone |
| h-1e-7-1-2023|g4 | True | 4.6e-43 | 0.916 hone | 0.000552 hone | 0.000552 hone | 0.477 hone | 0.000139 hone | 0.000564 hone | 0.000561 hone |
| h-1e-7-1-2167|g2 | True | 1.7e-45 | 0.0112 hone | 0.000217 hone | 0.000217 hone | 0.0111 hone | 3.54e-06 hone | 0.000217 hone | 0.0112 hone |
| h-1e-7-1-34607|g2 | True | 1.8e-42 | 0.0196 hone | 0.0196 hone | 0.0196 hone | 0.0192 hone | 4.96e-06 hone | 0.0196 hone | 0.0196 hone |
| h-1e-7-1-35481|g3 | True | 6.7e-46 | 0.00263 hone | 0.00276 hone | 0.00276 hone | 0.00263 hone | 0.00283 hone | 0.00276 hone | 0.00276 hone |
| h-1e-7-1-35510|g3 | True | 8.8e-45 | 0.00695 hone | 0.000103 hone | 0.000103 hone | 0.0069 hone | 0.00017 hone | 0.000102 hone | 0.000103 hone |
| h-1e-7-2-1330|g5 | True | 1e-44 | 0.676 hone | 0.0664 hone | 0.0762 hone | 0.427 hone | 0.0725 hone | 0.243 hone | 0.0768 hone |
| h-1e-7-2-13630|g5 | True | 2.5e-46 | 0.00378 hone | 0.00378 hone | 0.00378 hone | 0.00376 hone | 9.51e-05 hone | 0.00376 hone | 0.00378 hone |
| h-1e-7-2-13663|g4 | True | 3.9e-47 | 0.00209 hone | 0.00209 hone | 0.00209 hone | 0.00208 hone | 0.000253 hone | 0.0021 hone | 0.00209 hone |
| h-1e-7-2-1437|g2 | True | 1.1e-44 | 0.0521 hone | 0.000425 hone | 0.000425 hone | 0.0442 hone | 4.48e-05 hone | 0.000425 hone | 0.0521 hone |
| h-1e-7-2-21570|g5 | True | 3.9e-45 | 0.0314 hone | 0.0314 hone | 0.0314 hone | 0.028 hone | 0.00466 hone | 0.0314 hone | 0.0314 hone |
| h-1e-7-2-21710|g3 | True | 2.8e-40 | 1.1 dish | 1.96e-05 hone | 1.96e-05 hone | 0.523 hone | 6.36e-05 hone | 1.96e-05 hone | 1.96e-05 hone |
| h-1e-7-2-21924|g3 | True | 2e-42 | 0.00477 hone | 0.00477 hone | 0.00477 hone | 0.00477 hone | 0.0047 hone | 0.00477 hone | 0.00477 hone |
| h-1e-7-2-21957|g6 | True | 7.6e-39 | 0.0771 hone | 0.037 hone | 0.0405 hone | 0.0707 hone | 0.0208 hone | 0.0305 hone | 0.0724 hone |
| h-1e-7-2-35016|g3 | True | 4.8e-40 | 0.000478 hone | 0.000478 hone | 0.000478 hone | 0.000478 hone | 9.06e-06 hone | 0.000468 hone | 0.000478 hone |
| h-1e-7-2-37528|g5 | True | 3.2e-44 | 0.0348 hone | 0.0348 hone | 0.0348 hone | 0.0344 hone | 0.0215 hone | 0.0354 hone | 0.0348 hone |
| h-1e-7-3-34403|g3 | True | 8.5e-38 | 0.00413 hone | 0.00413 hone | 0.00413 hone | 0.00411 hone | 4.69e-05 hone | 0.00412 hone | 0.00413 hone |
| h-1e-7-3-37320|g4 | True | 8.6e-41 | 9.74e-05 hone | 9.91e-05 hone | 9.73e-05 hone | 9.74e-05 hone | 2.82e-05 hone | 8.44e-05 hone | 9.79e-05 hone |
| h-1e-7-3-843|g2 | True | 3e-41 | 8.12e-06 hone | 8.12e-06 hone | 8.12e-06 hone | 8.12e-06 hone | 1.09e-05 hone | 8.12e-06 hone | 8.12e-06 hone |
| h-1e-7-3-985|g4 | True | 1.8e-38 | 1.11e-05 hone | 1.11e-05 hone | 1.11e-05 hone | 1.11e-05 hone | 1.05e-06 hone | 1.11e-05 hone | 1.11e-05 hone |
| h-1e-8-0-13761|g4 | True | 1.2e-43 | 0.0271 hone | 0.000229 hone | 0.000231 hone | 0.0263 hone | 0.000254 hone | 0.000223 hone | 0.000231 hone |
| h-1e-8-0-1866|g3 | True | 3.5e-43 | 0.00196 hone | 0.00196 hone | 0.00196 hone | 0.00196 hone | 0.00212 hone | 0.00196 hone | 0.00196 hone |
| h-1e-8-0-1872|g3 | True | 1.3e-40 | 0.00798 hone | 0.0073 hone | 0.00718 hone | 0.00787 hone | 0.011 hone | 0.00962 hone | 0.00683 hone |
| h-1e-8-0-33648|g6 | True | 2.3e-42 | 0.0107 hone | 0.00989 hone | 0.0107 hone | 0.0104 hone | 0.00723 hone | 0.00989 hone | 0.0107 hone |
| h-1e-8-0-33786|g5 | True | 1.3e-38 | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone | 0.000108 hone |
| h-1e-8-0-34038|g2 | True | 5.9e-43 | 1.69e-06 hone | 1.69e-06 hone | 1.69e-06 hone | 1.69e-06 hone | 2.9e-08 hone | 1.69e-06 hone | 1.69e-06 hone |
| h-1e-8-1-10768|g2 | True | 1.3e-42 | 0.00659 hone | 0.00659 hone | 0.00659 hone | 0.0065 hone | 0.00026 hone | 0.00659 hone | 0.00659 hone |
| h-1e-8-1-10772|g4 | True | 7.7e-40 | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone | 0.000476 hone |
| h-1e-8-1-11053|g1 | True | 9.8e-42 | 0.0374 hone | 0.0374 hone | 0.0374 hone | 0.0357 hone | 0.000124 hone | 0.0374 hone | 0.0374 hone |
| h-1e-8-1-14044|g1 | True | 5.3e-43 | 0.00346 hone | 0.00346 hone | 0.00346 hone | 0.00299 hone | 0.132 hone | 0.00194 hone | 0.00346 hone |
| h-1e-8-1-1743|g1 | True | 5.2e-43 | 0.0534 hone | 0.0534 hone | 0.0534 hone | 0.0522 hone | 0.0744 hone | 0.00643 hone | 0.0534 hone |
| h-1e-8-1-2023|g4 | True | 4.6e-43 | 0.916 hone | 0.000552 hone | 0.000552 hone | 0.477 hone | 0.000139 hone | 0.000565 hone | 0.000561 hone |
| h-1e-8-1-2167|g2 | True | 1.7e-45 | 0.0112 hone | 0.000213 hone | 0.000213 hone | 0.0111 hone | 1.42e-06 hone | 0.000213 hone | 0.0112 hone |
| h-1e-8-1-34607|g2 | True | 1.8e-42 | 0.0196 hone | 0.0196 hone | 0.0196 hone | 0.0192 hone | 4.96e-06 hone | 0.0196 hone | 0.0196 hone |
| h-1e-8-1-35481|g3 | True | 6.7e-46 | 0.00263 hone | 0.00276 hone | 0.00276 hone | 0.00263 hone | 0.00283 hone | 0.00276 hone | 0.00276 hone |
| h-1e-8-1-35510|g3 | True | 8.8e-45 | 0.00695 hone | 0.000102 hone | 0.000102 hone | 0.0069 hone | 0.000169 hone | 0.000102 hone | 0.000102 hone |
| h-1e-8-2-1330|g5 | True | 1e-44 | 0.676 hone | 0.0664 hone | 0.0762 hone | 0.427 hone | 0.0725 hone | 0.243 hone | 0.0768 hone |
| h-1e-8-2-13630|g5 | True | 2.5e-46 | 0.00378 hone | 0.00378 hone | 0.00378 hone | 0.00376 hone | 9.53e-05 hone | 0.00376 hone | 0.00378 hone |
| h-1e-8-2-13663|g4 | True | 3.9e-47 | 0.00209 hone | 0.00209 hone | 0.00209 hone | 0.00208 hone | 0.000254 hone | 0.0021 hone | 0.00209 hone |
| h-1e-8-2-1437|g2 | True | 1.1e-44 | 0.0521 hone | 0.000425 hone | 0.000425 hone | 0.0442 hone | 4.48e-05 hone | 0.000425 hone | 0.0521 hone |
| h-1e-8-2-21570|g5 | True | 3.9e-45 | 0.0314 hone | 0.0314 hone | 0.0314 hone | 0.028 hone | 0.00466 hone | 0.0314 hone | 0.0314 hone |
| h-1e-8-2-21710|g3 | True | 2.8e-40 | 1.1 dish | 1.96e-05 hone | 1.96e-05 hone | 0.523 hone | 6.36e-05 hone | 1.96e-05 hone | 1.96e-05 hone |
| h-1e-8-2-21924|g3 | True | 2e-42 | 0.00477 hone | 0.00477 hone | 0.00477 hone | 0.00477 hone | 0.0047 hone | 0.00477 hone | 0.00477 hone |
| h-1e-8-2-21957|g6 | True | 7.6e-39 | 0.0771 hone | 0.037 hone | 0.0405 hone | 0.0707 hone | 0.0208 hone | 0.0305 hone | 0.0724 hone |
| h-1e-8-2-35016|g3 | True | 4.8e-40 | 0.000535 hone | 0.000535 hone | 0.000535 hone | 0.000535 hone | 2.79e-05 hone | 0.000504 hone | 0.000535 hone |
| h-1e-8-2-37528|g5 | True | 3.2e-44 | 0.0348 hone | 0.0348 hone | 0.0348 hone | 0.0344 hone | 0.0215 hone | 0.0354 hone | 0.0348 hone |
| h-1e-8-3-34403|g3 | True | 8.5e-38 | 0.0294 hone | 0.0294 hone | 0.0294 hone | 0.0285 hone | 6.67e-05 hone | 0.0292 hone | 0.0294 hone |
| h-1e-8-3-37320|g4 | True | 8.6e-41 | 9.66e-05 hone | 9.83e-05 hone | 9.66e-05 hone | 9.66e-05 hone | 2.89e-05 hone | 8.36e-05 hone | 9.71e-05 hone |
| h-1e-8-3-843|g2 | True | 3e-41 | 8.12e-06 hone | 8.12e-06 hone | 8.12e-06 hone | 8.12e-06 hone | 1.09e-05 hone | 8.12e-06 hone | 8.12e-06 hone |
| h-1e-8-3-985|g4 | True | 1.8e-38 | 7.38e-05 hone | 7.38e-05 hone | 7.38e-05 hone | 7.38e-05 hone | 0.000207 hone | 7.38e-05 hone | 7.38e-05 hone |
