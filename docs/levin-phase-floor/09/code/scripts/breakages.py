"""
levin-phase-floor 09 Part B, prompt section 8.2 item 4: apply each breakage to the working tree, run the tests that
must catch it, record the result, and revert the file byte for byte (its SHA-256 checked before and after).

  (i)   the shares not scaled by 1 + z_response;
  (ii)  (1 + z_response) * atol in place of the shares' sum;
  (iii) a quad message ignored by the row (numeric_quad_converged not ANDed with it);
  (iii') a quad message dropped by _quadrature_quad_impl;
  (iv)  < for <= in total_within_request;
  (v)   a column not read back by the factory (build() hands None for total_within_request).

Run from the repository root, after the seven test roots' after-run:

    PYTHONPATH=. ./venv/bin/python docs/levin-phase-floor/09/code/scripts/breakages.py OUT_DIR
"""

import hashlib
import subprocess
import sys
from pathlib import Path

PYTHON = "./venv/bin/python"
TESTS = [
    "ComputeTargets.tests.test_quadsource_row_flags",
    "ObjectFactories.tests.test_quadsource_row_flag_columns",
    "ObjectFactories.tests.test_factory_select_columns",
]
QSI = "ComputeTargets/QuadSourceIntegral.py"
SQ = "Quadrature/simple_quadrature.py"
OF = "ObjectFactories/QuadSourceIntegral.py"

BREAKAGES = [
    (
        "i",
        "the shares not scaled by 1 + z_response",
        QSI,
        "    A_row = (1.0 + z_resp) * fsum(atol_shares)\n",
        "    A_row = fsum(atol_shares)\n",
    ),
    (
        "ii",
        "(1 + z_response) * atol in place of the shares' sum",
        QSI,
        "    A_row = (1.0 + z_resp) * fsum(atol_shares)\n",
        "    A_row = (1.0 + z_resp) * atol\n",
    ),
    (
        "iii",
        "a quad message ignored by the row",
        QSI,
        '                    numeric_quad_converged and not payload["quad_message_returned"]\n',
        "                    numeric_quad_converged\n",
    ),
    (
        "iii-prime",
        "a quad message dropped by _quadrature_quad_impl",
        SQ,
        "            message = result[3] if len(result) > 3 else None\n",
        "            message = None\n",
    ),
    (
        "iv",
        "< for <= in total_within_request",
        QSI,
        "    total_within_request = total_abserr <= max(\n",
        "    total_within_request = total_abserr < max(\n",
    ),
    (
        "v",
        "a column not read back by the factory",
        OF,
        '                "total_within_request": row_data.total_within_request,\n',
        '                "total_within_request": None,\n',
    ),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    own = sha(__file__)
    summary = [f"script sha256: {own}", ""]
    for label, what, path, old, new in BREAKAGES:
        original = Path(path).read_bytes()
        before = sha(path)
        text = original.decode()
        if text.count(old) != 1:
            raise SystemExit(
                f"({label}): the line to break occurs {text.count(old)} times in {path}"
            )
        Path(path).write_text(text.replace(old, new))
        broken = sha(path)
        try:
            result = subprocess.run(
                [PYTHON, "-m", "unittest", "-v", *TESTS], capture_output=True, text=True
            )
        finally:
            Path(path).write_bytes(original)
        after = sha(path)
        if after != before:
            raise SystemExit(f"({label}): {path} not restored")
        lines = result.stderr.splitlines()
        failing = [l for l in lines if l.startswith(("FAIL:", "ERROR:"))]
        tail = [l for l in lines if l.startswith(("Ran ", "OK", "FAILED"))]
        (out / f"breakage_{label}.out").write_text(
            f"breakage ({label}): {what}\n{path}: {before} -> {broken} -> restored {after}\n"
            f"- {old}+ {new}\nexit {result.returncode}\n\n{result.stderr}"
        )
        summary.append(f"({label}) {what}: exit {result.returncode}, {' '.join(tail)}")
        summary += [f"    {l}" for l in failing]
        summary.append(f"    {path} restored: {after == before} ({after})")
    clean = subprocess.run(
        [PYTHON, "-m", "unittest", *TESTS], capture_output=True, text=True
    )
    summary += [
        "",
        f"reverted tree: exit {clean.returncode}, "
        + " ".join(
            l
            for l in clean.stderr.splitlines()
            if l.startswith(("Ran ", "OK", "FAILED"))
        ),
    ]
    (out / "summary.out").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
