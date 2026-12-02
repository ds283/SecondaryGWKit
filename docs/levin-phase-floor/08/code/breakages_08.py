"""
levin-phase-floor prompt 08, Part B, section 3 as amended by section 9.3: the deliberate breakages (i)-(viii). Each is
applied to AdaptiveLevin/levin_quadrature.py or ComputeTargets/QuadSourceIntegral.py as text replacements (each must
match the number of times stated), the two modules holding section 3's tests, AdaptiveLevin/tests/test_levin_knots.py
and ComputeTargets/tests/test_quadsource_knots.py, are run, the failing tests are recorded, and the file's original
bytes are written back (not `git checkout --`, which would discard the uncommitted change under test); after each,
both files' SHA-256 are checked against the ones they had at the start, and `git status --short` of the repository
against what it was at the start.
Writes out/breakages_summary.txt (and out/breakages/breakage_<name>.txt, each run's unittest output).

  (i)    K returned with the declaration left at D                                   -> (a)'s bound must fail
  (ii)   Q returned on every leaf, D + |K - Q| declared (VKD)                         -> (a)'s and (c)'s value kind
                                                                                        and value must fail
  (iii)  adaptive_levin_sincos not passing knots to the driver                       -> (a) must fail
  (iv)   _LEVIN_KNOT_MIN_KNOTS set to 2                                              -> (c) must fail
  (v)    the interval solves made through the driver's _solve(), so counted in
         num_cc_solves and the driver's own solve counts                             -> (d) must fail
  (vi)   QuadSourceIntegral passing no knots                                         -> (e) must fail
  (vii)  _LEVIN_KNOT_VALUE_MIN_KNOTS set to 1 (VKDV), and separately to 6             -> (c) must fail each time
  (viii) QuadSourceIntegral reading only f[0] on analytic calls (Part A's reader:
         the Y calls, whose f[0] is the constant 0, get no knots)                    -> (e)'s sine-component case
                                                                                        must fail

Run from the repository root:  ./venv/bin/python docs/levin-phase-floor/08/code/breakages_08.py
No Ray and no datastore.
"""

import hashlib
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
LQ = REPO / "AdaptiveLevin/levin_quadrature.py"
QSI = REPO / "ComputeTargets/QuadSourceIntegral.py"
OUT = Path(__file__).resolve().parent / "out"
(OUT / "breakages").mkdir(parents=True, exist_ok=True)
MODULES = (
    "AdaptiveLevin.tests.test_levin_knots",
    "ComputeTargets.tests.test_quadsource_knots",
)

INTERVAL_SOLVE = """                        _adaptive_levin_subregion(
                            (interval_lo, interval_hi),
                            f,
                            BasisData,
                            id_label=id_label,
                            chebyshev_order=chebyshev_order,
                            rtol=rtol,
                            notify_label=notify_label,
                            build_p_sample=build_p_sample,
                            diagnostics_path=resolved_diagnostics_path,
                            vectorize_cache=vectorize_cache,
                            force_direct=False,
                            guard_rates=guard_rates,
                            guard_sign_change_phases=guard_sign_change_phases,
                        )["value"]
"""


def status():
    return subprocess.run(
        ["git", "status", "--short"], cwd=REPO, capture_output=True, text=True
    ).stdout


# name -> (file, [(old, new, count)])
B = {
    "i": (
        LQ,
        [
            (
                "region._declared_resolution = region._declared_resolution + knot_term\n",
                "region._declared_resolution = region._declared_resolution\n",
                1,
            )
        ],
    ),
    "ii": (
        LQ,
        [
            (
                '_set_value(leaf, knot_value, "knots")\n',
                '_set_value(leaf, quarters_sum, "quarters")\n',
                1,
            )
        ],
    ),
    "iii": (
        LQ,
        [
            (
                "        diagnostics_path=diagnostics_path,\n        knots=knots,\n    )\n",
                "        diagnostics_path=diagnostics_path,\n    )\n",
                1,
            )
        ],
    ),
    "iv": (LQ, [("_LEVIN_KNOT_MIN_KNOTS = 1\n", "_LEVIN_KNOT_MIN_KNOTS = 2\n", 1)]),
    "v": (
        LQ,
        [
            (
                INTERVAL_SOLVE,
                '                        _solve((interval_lo, interval_hi), "knot interval")["value"]\n',
                1,
            )
        ],
    ),
    "vi": (
        QSI,
        [
            (
                "            knots=_phase_group_knots(x_span, regime, group.signs, Gk_f, Tq_f, Tr_f),\n",
                "            knots=None,\n",
                1,
            ),
            ("        knots=knots,\n", "        knots=None,\n", 8),
        ],
    ),
    "vii_1": (
        LQ,
        [("_LEVIN_KNOT_VALUE_MIN_KNOTS = 5\n", "_LEVIN_KNOT_VALUE_MIN_KNOTS = 1\n", 1)],
    ),
    "vii_6": (
        LQ,
        [("_LEVIN_KNOT_VALUE_MIN_KNOTS = 5\n", "_LEVIN_KNOT_VALUE_MIN_KNOTS = 6\n", 1)],
    ),
    "viii": (
        QSI,
        [
            (
                f'        knots=knots,\n        notify_label="analytic Y{n}",\n',
                f'        knots=None,\n        notify_label="analytic Y{n}",\n',
                1,
            )
            for n in (1, 2, 3, 4)
        ],
    ),
}
EXPECT = {
    "i": "(a)'s bound",
    "ii": "(a)'s and (c)'s value kind and value",
    "iii": "(a)",
    "iv": "(c)",
    "v": "(d)",
    "vi": "(e)",
    "vii_1": "(c)",
    "vii_6": "(c)",
    "viii": "(e)'s sine-component case",
}


def main():
    originals = {path: path.read_bytes() for path in (LQ, QSI)}
    shas = {path: hashlib.sha256(b).hexdigest() for path, b in originals.items()}
    status0 = status()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    lines = [
        f"script sha256 {script_sha}; git HEAD {head}; with this commit's change: levin_quadrature.py sha256 "
        f"{shas[LQ]}, QuadSourceIntegral.py sha256 {shas[QSI]}",
        f"tests: {', '.join(MODULES)}",
    ]
    for name, (path, edits) in B.items():
        text = originals[path].decode()
        for old, new, count in edits:
            assert text.count(old) == count, (name, old, text.count(old))
            text = text.replace(old, new)
        try:
            path.write_text(text)
            proc = subprocess.run(
                ["./venv/bin/python", "-m", "unittest", "-v", *MODULES],
                cwd=REPO,
                env={"PYTHONPATH": "."},
                capture_output=True,
                text=True,
            )
        finally:
            path.write_bytes(originals[path])
        for p, sha in shas.items():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
        assert status() == status0
        (OUT / "breakages" / f"breakage_{name}.txt").write_text(proc.stderr)
        failed = sorted(
            set(
                m.group(1) + (f" [{m.group(2)}]" if m.group(2) else "")
                for m in re.finditer(
                    r"^(?:FAIL|ERROR): (test_\w+) \([\w.]+\)(?: \((.*)\))?$",
                    proc.stderr,
                    re.M,
                )
            )
        )
        summary = re.findall(r"^(Ran .*|OK.*|FAILED.*)$", proc.stderr, re.M)
        lines.append(
            f"({name}) {path.name}; expected to fail: {EXPECT[name]}; {' '.join(summary)}; failing: "
            + ("; ".join(failed) if failed else "NONE")
        )
    lines.append(
        f"files restored after each: levin_quadrature.py sha256 {shas[LQ]}, QuadSourceIntegral.py sha256 "
        f"{shas[QSI]}; git status --short as at the start after each"
    )
    (OUT / "breakages_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
