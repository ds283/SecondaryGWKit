"""perturbation-sound-speed prompt 02 (Q5): the per-row times and Levin evaluation counts that the
QuadSourceIntegral rows themselves record, summed over each reading.

Usage: q5_row_times.py BEFORE.jsonl.gz AFTER.jsonl.gz NAME"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdlib import Reading

pa, pb, name = sys.argv[1:]
A, B = Reading(pa, {"QuadSourceIntegral"}), Reading(pb, {"QuadSourceIntegral"})
ra, rb = A.rows("QuadSourceIntegral"), B.rows("QuadSourceIntegral")
print(f"# Q5, sums over the QuadSourceIntegral rows, pair {name}")
print(f"# before {pa} sha256 {A.sha256}\n# after {pb} sha256 {B.sha256}")
print(f"rows before {len(ra)}, after {len(rb)}")
print("column | sum before | sum after | after/before")
for col in (
    "compute_time",
    "analytic_compute_time",
    "WKB_Levin_elapsed",
    "numeric_quad_compute_time",
    "WKB_Levin_evaluations",
    "WKB_Levin_num_regions",
):
    a = sum(v[col] or 0 for v in ra.values())
    b = sum(v[col] or 0 for v in rb.values())
    print(f"{col} | {a:.6g} | {b:.6g} | {b / a:.4f}" if a else f"{col} | {a} | {b} | -")
