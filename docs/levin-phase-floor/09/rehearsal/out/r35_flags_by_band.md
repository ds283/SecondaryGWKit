# R35's numeric_quad_converged and total_within_request False counts by response band

levin-phase-floor 09 Part C (prompt 09 section 8.3: a record, not a prediction; R35 holds 864 rows, not the census's 9,280). Band edges on s = 1 + z_response as Part A's Table 1. Census columns: Part A, rtol 1e-7, docs/levin-phase-floor/09/measurement/out/tables_09.md: rows from Table 1.1; total_within_request False is Table 3's F3a false; numeric_quad_converged False is 0 in every band, since Table 3.3 lists no quad message at 1e-7. R35 is built at rtol 1e-7.

| band | R35 rows | R35 rows with a numeric_quad sub-interval | R35 numeric_quad_converged False | R35 total_within_request False | R35 total_converged False | census rows | census numeric_quad_converged False | census total_within_request False (F3a) |
|---|---|---|---|---|---|---|---|---|
| B1 | 0 | 0 | 0 | 0 | 0 | 1,088 | 0 | 169 |
| B2 | 54 | 0 | 0 | 30 | 0 | 1,088 | 0 | 170 |
| B3 | 144 | 0 | 0 | 75 | 0 | 1,024 | 0 | 147 |
| B4 | 225 | 0 | 0 | 125 | 0 | 1,600 | 0 | 248 |
| B5 | 153 | 108 | 0 | 75 | 0 | 1,088 | 0 | 169 |
| B6 | 162 | 162 | 0 | 5 | 0 | 1,088 | 0 | 35 |
| B7 | 126 | 126 | 0 | 0 | 0 | 2,304 | 0 | 0 |
| all | 864 | 396 | 0 | 310 | 0 | 9,280 | 0 | 938 |
