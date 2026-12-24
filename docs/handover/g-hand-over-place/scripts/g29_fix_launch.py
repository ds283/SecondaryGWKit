"""handover prompt 29, Part C: g29_launch.py, unedited, with the fixture's driver.   python -B g29_fix_launch.py checks|checks-phase|checks-turns|fixture --workers N"""

import sys

import g29_launch as L

STAGE = sys.argv[1]
L.DRIVER = L.HERE / "g29_fix_driver.py"
SLUG = {"checks": "g-fixture-checks", "checks-phase": "g-fixture-checks-phase", "checks-turns": "g-fixture-checks-turns", "fixture": "g-fixture"}
if __name__ == "__main__":
    import runregistrykit

    import g29_fix_driver as D

    n = len(D.units_of(STAGE))
    real = runregistrykit.begin

    def begin(**kw):
        w = sys.argv[sys.argv.index("--workers") + 1]
        kw.update(argv=[sys.executable, "-B", str(L.DRIVER), "--run-dir", "<run dir>", "--stage", STAGE, "--workers", w], unit="cells" if STAGE == "fixture" else "checks",
                  expected_units=n, scope=f"prompt 25's fixture, N_T = 1.5, and 1 and 2.25 in section 3.3; {w} processes")
        return real(**kw)

    runregistrykit.begin = begin
    L.STAGES[STAGE] = dict(slug=SLUG[STAGE], script="-", stamp="-", models="-", n=n,
                           purpose="Part C: G's term of D against N_G on prompt 25's fixture" if STAGE == "fixture" else "section 3.4: the checks before Part C, at every (b, N_G)" + (", on whole-phase rows" if STAGE == "checks-phase" else ", on whole-phase rows at b = 0.2 with stand-in 6" if STAGE == "checks-turns" else ""))
    real_quote = L.shlex.quote
    L.subprocess = type("S", (), dict(DEVNULL=L.subprocess.DEVNULL, Popen=staticmethod(
        lambda cmd, _P=L.subprocess.Popen, **kw: _P([*cmd[:3], cmd[3].replace("--script - --stamp - --models -", f"--stage {STAGE}")], **kw))))
    L.main()
