"""handover prompt 29, section 3.5: launch g29_refs_driver.py detached and registered, by g29_launch.py unedited.   PYTHONPATH=. python -B g29_refs_launch.py --workers 2"""

import sys

import g29_launch as L

L.DRIVER = L.HERE / "g29_refs_driver.py"
if __name__ == "__main__":
    import runregistrykit

    real = runregistrykit.begin
    w = sys.argv[sys.argv.index("--workers") + 1]

    def begin(**kw):
        kw.update(argv=[sys.executable, "-B", str(L.DRIVER), "--run-dir", "<run dir>", "--workers", w], unit="readings", expected_units=128,
                  scope=f"N_T = 1.5, whole-phase rows, together and q-smooth 980, b = 0 and 0.2, N_G = -0.5 and 1.5; one reading at a time, {w} workers")
        return real(**kw)

    runregistrykit.begin = begin
    L.STAGES["refs"] = dict(slug="g-refs", script="-", stamp="-", models="-", n=128, purpose="section 3.5: Filon references for R's four G+-q+-r calls")
    L.subprocess = type("S", (), dict(DEVNULL=L.subprocess.DEVNULL, Popen=staticmethod(
        lambda cmd, _P=L.subprocess.Popen, **kw: _P([*cmd[:3], cmd[3].replace("--script - --stamp - --models - ", "")], **kw))))
    sys.argv = [sys.argv[0], "refs", *sys.argv[1:]]
    L.main()
