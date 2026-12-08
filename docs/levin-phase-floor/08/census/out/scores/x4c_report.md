# levin-phase-floor 08 census: X4 on Part A''s scored set

<!-- levin-phase-floor 08: X4 on Part A''s scored set (493), from 08's census -->
<!-- written 2026-12-04T09:47:38Z on mps026298.phys.susx.ac.uk -->
<!-- script score_x4_partA2_08.py sha256 c56957cdee2c5cfccc7f3c26ad041d724be876a0a683807e8e7db72e9f478011 -->
<!-- tree h: /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43 HEAD 2fe8c438e754b73642c482762c6b0c369f0c2a59 (status --short: empty) -->
<!-- main checkout: /Users/ds283/Documents/Code/SecondaryGWKit HEAD 28ebaf0743e0555fb2c4512ce714884005a60eff (status --short: empty) -->
<!-- input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/measurement/out/tables/scores_07d.json sha256 e3e332d1f7bff669841e15b1e2b53f99cd6c1555f911df5c11e2ee1c2016d421 -->
<!-- input /Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43/docs/levin-phase-floor/07d/refs7/out/scores.json sha256 ebc3bfc749f371f3a23db6f42b61ce9455bb7e32d260be1ea3f2fefd2ec26f3d -->
<!-- input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/refs/rb_refs.json sha256 3156701ed2acdec108a548ef1508c69533d6847978dcad2ea884d27c129ec90b -->
<!-- input /Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/measurement/out/tables/t4_variants.json sha256 f71b2c020960ec07ff2ac300b284ca875680dc3133088c754cb75f98c1d2d272 -->
<!-- input out/stop3/census_calls.jsonl sha256 d7cc4fddf1cc9a28c313f8d61e193546ea1e09c5443f22155b99fb4f7d7d1fe6 -->
<!-- input out/stop3/compare_census_calls.calls.jsonl sha256 f5d4a29b3ad467f3ce52463865a7ab9cff6db9f72a74c1e801f88f689d3dd09a -->

492 scored calls (487 distinct census calls): 08 {'honest': 491, 'unconverged': 1}; 07d's census {'honest': 479, 'dishonest': 12, 'unconverged': 1}.
By set: {'regression': {'honest': 293, 'unconverged': 1}, 'regression R2-28': {'honest': 4}, 'Rt': {'honest': 60}, 'Ra': {'honest': 60}, 'refs7': {'honest': 14}, 'Rb': {'honest': 60}}. Largest honest ratio 0.8878.
In Part A's scored set but not a census call (not scored here): [{'file': 'a2_R_r31.json', 'sid': 'a2:R_r31', 'name': 'R:r31', 'census': 'r32:h-1e-7-3-122', 'set': 'regression'}].

| carrier | census call | ratio 08 | verdict | ratio 07d | verdict 07d | checks/values/solves |
|---|---|---|---|---|---|---|
| R:a:R2-28 | h-1e-7-0-13757|group|5 | 0.000132 | honest | 1.1 | dishonest | 15/9/488 |
| R:a:R2-28~o | h-1e-8-0-13757|group|5 | 0.000133 | honest | 1.1 | dishonest | 14/8/282 |
| R:a:W2-0-12977-5 | h-1e-7-0-12977|group|5 | 0.00033 | honest | 0.0498 | honest | 15/14/848 |
| R:a:W2-0-12977-5~o | h-1e-8-0-12977|group|5 | 0.00215 | honest | 0.00531 | honest | 35/29/1012 |
| R:c-1e-7-0-13757-5 | h-1e-7-0-13757|group|5 | 0.000132 | honest | 1.1 | dishonest | 15/9/488 |
| R:c-1e-8-0-13757-5 | h-1e-8-0-13757|group|5 | 0.000133 | honest | 1.1 | dishonest | 14/8/282 |
| h-1e-7-0-12591|g5 | h-1e-7-0-12591|group|5 | 4.1e-06 | honest | 0.851 | honest | 15/9/406 |
| h-1e-7-0-12977|g3 | h-1e-7-0-12977|group|3 | 0.000149 | honest | 2.35 | dishonest | 59/43/1111 |
| h-1e-7-0-33699|g4 | h-1e-7-0-33699|group|4 | 9.9e-07 | honest | 0.344 | honest | 12/12/389 |
| h-1e-7-0-33853|g4 | h-1e-7-0-33853|group|4 | 2.83e-05 | honest | 0.418 | honest | 20/16/371 |
| h-1e-7-3-13905|g2 | h-1e-7-3-13905|group|2 | 1.18e-05 | honest | 0.536 | honest | 40/32/1089 |
| h-1e-7-3-13905|g3 | h-1e-7-3-13905|group|3 | 1.18e-05 | honest | 0.536 | honest | 40/32/1089 |
| h-1e-7-3-37337|g1 | h-1e-7-3-37337|group|1 | 8.48e-05 | honest | 1.12 | dishonest | 42/28/1139 |
| h-1e-8-0-12591|g5 | h-1e-8-0-12591|group|5 | 4.05e-05 | honest | 2.87 | dishonest | 23/17/427 |
| h-1e-8-0-12977|g3 | h-1e-8-0-12977|group|3 | 0.000637 | honest | 0.000267 | honest | 55/39/946 |
| h-1e-8-0-33699|g4 | h-1e-8-0-33699|group|4 | 9.4e-05 | honest | 1.68 | dishonest | 9/9/244 |
| h-1e-8-0-33853|g4 | h-1e-8-0-33853|group|4 | 0.00072 | honest | 4.18 | dishonest | 15/11/255 |
| h-1e-8-3-13905|g2 | h-1e-8-3-13905|group|2 | 0.00016 | honest | 0.000917 | honest | 40/32/1034 |
| h-1e-8-3-13905|g3 | h-1e-8-3-13905|group|3 | 0.00016 | honest | 0.000917 | honest | 40/32/1034 |
| h-1e-8-3-37337|g1 | h-1e-8-3-37337|group|1 | 0.000311 | honest | 2.99 | dishonest | 43/29/1115 |
