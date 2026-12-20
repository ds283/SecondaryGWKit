"""
handover prompt 28 §2.7: rebuild one of R's four-factor group calls at (b, N), for
tools/filon_reference. The successor of prompt 25's
`docs/handover/residue-25/scripts/build_r25.py` (a record, not edited), changed only in that the
cell is `d28_cells.run_cell(b, N, "together", x, "R")` -- this prompt's R at depth N and
background b, the object the registered run's R cells ran (with its in-process exit-time swap) --
and the cache key carries (b, N).

``call(b, N, x, label)`` runs the cell with every ``G±q±r`` group call cut to ``depth_max = 1``,
captures each such call's arguments (``x_span``, the integrands, the phase and the keywords as the
cell passed them), and returns the one named. The integrand and the phase do not depend on
``depth_max``, so the captured call is the call the full cell makes. A spawned Filon worker
rebuilds its call this way (``call_source = ("build_d28", "call", (b, N, x, label))``).

**The edges** (``edges_of``): build_r25's, unchanged -- the knots production passes this call
(``_phase_group_knots``), with the span's ends; B2-AT-HEAD's patched walk ``tolerant_edges`` is
tried beside them and its agreement recorded.

No Ray, no datastore, no lock.
"""

import contextlib
import importlib
import inspect
import io
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28_cells as C  # noqa: E402  (puts the repository on sys.path)

from tools import filon_reference as FR  # noqa: E402

LABELS = ("G+q+r", "G+q-r", "G-q+r", "G-q-r")
SHAPE = "together"

_src = inspect.getsource(FR.production_edges)
for old, new in (
    (
        "tables.append(ph._leading._table)",
        "tables.append(ph._leading._table) if hasattr(ph._leading, '_table') else None",
    ),
    (
        "xs.update(float(t) for t in ph._spline.t)",
        "xs.update(float(t) for t in ph._spline.t) if hasattr(ph, '_spline') else None",
    ),
    (
        "tables.append(f._f._friction_F._table)",
        "tables.append(f._f._friction_F._table) if hasattr(f._f._friction_F, '_table') else None",
    ),
    (
        "xs.update(float(t) for t in G._Gk.sin_amplitude._spline.t)",
        "xs.update(float(t) for t in G._Gk.sin_amplitude._spline.t) if hasattr(G._Gk.sin_amplitude, '_spline') else None",
    ),
):
    _src = _src.replace(old, new)
_ns = {}
exec(_src.replace("def production_edges", "def tolerant_edges"), FR.__dict__, _ns)
tolerant_edges = _ns["tolerant_edges"]

_cache = {}


def call(b, N, x, label):
    key = (float(b), float(N), str(x), label)
    if key in _cache:
        return _cache[key]
    warnings.simplefilter("ignore")
    Q = importlib.import_module("ComputeTargets.QuadSourceIntegral")
    real = Q.adaptive_levin_sincos
    caps = {}

    def wrap(x_span, f, theta=None, **kw):
        g = kw.get("notify_label", "").rsplit("group ", 1)[-1]
        if g in LABELS:
            caps[g] = {"x_span": x_span, "f": f, "theta": theta, "kw": dict(kw)}
            kw = dict(kw)
            kw["depth_max"] = 1
        return real(x_span, f, theta=theta, **kw)

    Q.adaptive_levin_sincos = wrap
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            C.run_cell(float(b), float(N), SHAPE, float(x), "R", instrument=False)
    finally:
        Q.adaptive_levin_sincos = real
    for g, c in caps.items():
        _cache[(float(b), float(N), str(x), g)] = c
    return _cache[key]


def edges_of(c):
    """(edges, a record of where they came from)."""
    a, b = (float(v) for v in c["x_span"])
    lo, hi = min(a, b), max(a, b)
    knots = c["kw"].get("knots")
    rec = {"source": None, "production_knots": None, "tolerant": None}
    try:
        t_edges, ntab = tolerant_edges(c)
        rec["tolerant"] = {"n_edges": len(t_edges), "n_tables": ntab}
    except Exception as exc:  # noqa: BLE001
        t_edges = None
        rec["tolerant"] = {"error": f"{type(exc).__name__}: {exc}"}
    if knots is not None:
        inner = sorted(float(v) for v in knots if lo < float(v) < hi)
        edges = [lo] + inner + [hi]
        rec["source"] = "the call's own knots (_phase_group_knots)"
        rec["production_knots"] = len(inner)
        if t_edges is not None:
            rec["tolerant"]["same_as_knots"] = [float(v) for v in t_edges] == edges
        return edges, rec
    if t_edges is None:
        raise RuntimeError(f"build_d28: no edges for this call: {rec}")
    rec["source"] = "tolerant_edges (B2-AT-HEAD's patched production_edges)"
    return t_edges, rec
