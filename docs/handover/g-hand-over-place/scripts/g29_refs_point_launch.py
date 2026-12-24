"""handover prompt 29, addition 4 to the terms: launch g29_refs_point_driver.py detached and registered, by g29_launch.py unedited.   PYTHONPATH=. python -B g29_refs_point_launch.py --workers 5"""

import sys

import g29_launch as L

L.DRIVER = L.HERE / "g29_refs_point_driver.py"
if __name__ == "__main__":
    import runregistrykit

    from g29_refs_point_driver import UNITS

    real = runregistrykit.begin
    w = sys.argv[sys.argv.index("--workers") + 1]

    def begin(**kw):
        kw.update(argv=[sys.executable, "-B", str(L.DRIVER), "--run-dir", "<run dir>", "--workers", w], unit="units", expected_units=len(UNITS),
                  scope=f"R's G-q+r call on T-first, b = 0.2, whole-phase row: 14 calls at 980 and 1e7, 16 at x_resp <= 100; {w} at once")
        return real(**kw)

    runregistrykit.begin = begin
    L.STAGES["refs"] = dict(slug="g-refs-point", script="-", stamp="-", models="-", n=len(UNITS), purpose="the stationary point of G-q+r on T-first at b = 0.2: its Filon references, and the guard's record")
    L.subprocess = type("S", (), dict(DEVNULL=L.subprocess.DEVNULL, Popen=staticmethod(
        lambda cmd, _P=L.subprocess.Popen, **kw: _P([*cmd[:3], cmd[3].replace("--script - --stamp - --models - ", "")], **kw))))
    sys.argv = [sys.argv[0], "refs", *sys.argv[1:]]
    L.main()
