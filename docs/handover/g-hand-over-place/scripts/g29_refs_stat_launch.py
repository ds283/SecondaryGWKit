"""handover prompt 29, log stop 19: launch g29_refs_stat_driver.py detached and registered, by g29_launch.py unedited.   PYTHONPATH=. python -B g29_refs_stat_launch.py --workers 4 --after PID"""

import sys

import g29_launch as L

L.DRIVER = L.HERE / "g29_refs_stat_driver.py"
if __name__ == "__main__":
    import runregistrykit

    real = runregistrykit.begin
    w = sys.argv[sys.argv.index("--workers") + 1]
    i = sys.argv.index("--after")
    AFTER = sys.argv[i + 1]
    del sys.argv[i : i + 2]

    def begin(**kw):
        kw.update(argv=[sys.executable, "-B", str(L.DRIVER), "--run-dir", "<run dir>", "--workers", w, "--after", AFTER], unit="units", expected_units=66,
                  scope=f"N_T = 1, b = 0, together 980 and 1e8, whole-phase row, N_G = 0.5, 1.5, 2.5; {w} at once, one while pid {AFTER} lives")
        return real(**kw)

    runregistrykit.begin = begin
    L.STAGES["refs"] = dict(slug="g-refs-stationary", script="-", stamp="-", models="-", n=66, purpose="the stationary point of G+q+r at N_T = 1: its Filon references, and the guard on every cell")
    L.subprocess = type("S", (), dict(DEVNULL=L.subprocess.DEVNULL, Popen=staticmethod(
        lambda cmd, _P=L.subprocess.Popen, **kw: _P([*cmd[:3], cmd[3].replace("--script - --stamp - --models - ", f"--after {AFTER} ")], **kw))))
    sys.argv = [sys.argv[0], "refs", *sys.argv[1:]]
    L.main()
