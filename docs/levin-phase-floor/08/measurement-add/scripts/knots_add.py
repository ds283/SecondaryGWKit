"""levin-phase-floor prompt 08, Part A'' (section 9.2.4 item 1): the call's table knots, read on every analytic
component. New in the addendum.

``call_knots_add`` is Part A's reader, 07d Part A''s ``leafref_v4.call_knots`` (``scripts/from_07d_a2/leafref_v4.py``,
copied byte for byte from Part A's records; the function's text is reproduced here), changed only where marked
"prompt 08 addendum" (the diff of the two functions' text is ``out/diff_call_knots_add.txt``):
- a group call is read by ``tools.filon_reference.production_edges``, as before;
- an analytic (three-Bessel) call is read **on every component** ``f[i]``, not on ``f[0]`` alone. A component's
  amplitude objects are found in its closure: directly (``mod_Gk``, ``mod_Tk``, ``k``, ``q``, ``r``, ``cs`` among its
  free variables: the J calls' ``f[0]``, ``Levin_f`` itself), or one level down, through a free variable ``Levin_f``
  (the Y calls' ``f[1]``, ``lambda x: -Levin_f(x)``). A component with no closure (``lambda x: 0.0``) reads nothing.
  Each readable component is read exactly as Part A read ``f[0]`` (the same objects: the group's phases and
  coefficients, ``mod_Gk`` at ``k``, ``mod_Tk`` at ``q cs`` and ``r cs``; the same x_star crossings and breakpoints);
  the call's knots are the union of the components' (sorted, distinct, strictly inside the span, with the span's ends,
  as before). Where ``f[0]`` is readable and ``f[1]`` is not, this is Part A's list, value for value.
- it returns, besides Part A's three values, each component's reading (how it was found, its knots, its tables).
"""

import math

import numpy as np


def _component_closure(fn):  # prompt 08 addendum
    """(closure dict holding the amplitude objects, how) for one component, or (None, why not)."""
    if getattr(fn, "__closure__", None) is None:
        return None, "no closure (constant component)"
    cl = dict(zip(fn.__code__.co_freevars, [c_.cell_contents for c_ in fn.__closure__]))
    if "mod_Gk" in cl:
        return cl, "direct"
    inner = cl.get("Levin_f")
    if inner is not None and getattr(inner, "__closure__", None) is not None:
        cl2 = dict(zip(inner.__code__.co_freevars, [c_.cell_contents for c_ in inner.__closure__]))
        if "mod_Gk" in cl2:
            return cl2, "via Levin_f"
    return None, f"closure without the amplitudes ({sorted(cl)})"


def call_knots_add(rec, xs0, xs1):
    """(edges_all or None, n_tables, note, components): Part A's reading of the call's knots, on every component."""
    from tools.filon_reference import production_edges

    f = rec["f"]
    th = rec["theta"]
    try:
        edges_all, n_tables = production_edges(rec)
        return edges_all, n_tables, None, None  # prompt 08 addendum: no per-component reading on a group call
    except Exception as e:  # noqa: BLE001
        edges_all, n_tables, edges_err = None, None, repr(e)[:300]
    components = []  # prompt 08 addendum
    try:
        grp = th["theta"].__self__
        lo_, hi_ = min(xs0, xs1), max(xs0, xs1)
        all_ks, n_ts = [], []  # prompt 08 addendum
        for i_, fn_ in enumerate(f):  # prompt 08 addendum: every component
            cl0, how_ = _component_closure(fn_)  # prompt 08 addendum
            if cl0 is None:  # prompt 08 addendum
                components.append({"component": i_, "how": how_, "knots": None, "n_tables": None})
                continue
            objs = list(zip(grp.phases, grp.coefficients)) + [
                (cl0["mod_Gk"], cl0["k"].k), (cl0["mod_Tk"], cl0["q"].k * cl0["cs"]),
                (cl0["mod_Tk"], cl0["r"].k * cl0["cs"])]
            ks, n_t = [], 0
            for o, c_ in objs:
                co_ = o._corrections
                xst = co_.x_star
                if xst > 0:
                    ks.append(math.log(xst / c_))
                reached = co_.near is not None and c_ * math.exp(lo_) < xst
                if reached:
                    n_t += 1
                    for interp in (co_._r_interp, co_._ell_interp):
                        if interp is not None:
                            ks.extend(float(B) - math.log(c_) for B in np.asarray(interp.breakpoints).ravel())
            comp_knots = sorted(set(k_ for k_ in ks if lo_ < k_ < hi_))  # prompt 08 addendum
            components.append({"component": i_, "how": how_, "knots": comp_knots, "n_tables": n_t})
            all_ks.extend(ks)  # prompt 08 addendum
            n_ts.append(n_t)  # prompt 08 addendum
        if not n_ts:  # prompt 08 addendum: no component readable
            raise RuntimeError("no component's closure holds the amplitudes: "
                               + "; ".join(f"f[{c['component']}] {c['how']}" for c in components))
        edges_all = sorted(set([lo_, hi_] + [k_ for k_ in all_ks if lo_ < k_ < hi_]))
        n_t = max(n_ts)  # prompt 08 addendum: each component reads the same objects; the largest count
        return edges_all, n_t, ("analytic block: near-region interpolants reached by " + str(n_t) +
                                " objects; edges are their breakpoints and the x_star crossings; components read: "
                                + ", ".join(f"f[{c['component']}] {c['how']}" for c in components)), components
    except Exception as e:  # noqa: BLE001
        return None, None, (edges_err or "") + f"; analytic reader: {repr(e)[:200]}", components
