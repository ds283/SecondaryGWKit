"""
The integrand of the Liouville-Green phase's residual, and the node range it is defined on: what
``main.py``'s ``source_grid_spacing_profile`` builds the source grid's density from (prompt 15 of
``prompts/qcd-background-audit``, ``docs/qcd-background-verification.md`` §10).

Until handover prompt 23 these lived in ``ComputeTargets/phase_residual.py``, beside the
cumulative residual table ``rho``, its cache and its Gauss order, which the WKB phase was built
from. Prompt 23 retired that path (both sectors are on the exact phase,
``ComputeTargets/exact_phase.py``) and moved the two functions here, **byte for byte**: the source
grid is built from them, and every node of it must stay what it was
(``[22-phase-residual-integrand-builds-the-source-grid-and-must-outlive-phase-residual]``; prompt
23's Q6 compares both models' grids in ``float.hex``). Their error messages still name
``phase_residual``, the name they were written under; they are part of the moved bytes.

**The identity the integrand serves.** Write the Liouville-Green frequency as a leading part and a
correction,

    omega^2 = omega_0^2 + C,      omega_0 = k/H      (Green's function, ``sector="Gk"``)
    omega_T^2 = omega_{T,0}^2 + C_T, omega_{T,0} = k c_s/H  (transfer function, ``sector="Tk"``)

with ``C`` the **non-leading terms of** ``Gk_omegaEff_sq``/``Tk_omegaEff_sq`` evaluated directly
(``Gk_omegaEff_sq_correction``, ``Tk_omegaEff_sq_correction``), never as ``omega^2 - omega_0^2``.
The integrand is ``C/(omega + omega_0)``: the rationalised denominator avoids the cancelling
difference ``omega - omega_0``. The source grid's criterion reads it as the non-leading part of
the phase's rate (``main.py``'s ``source_grid_spacing_profile`` docstring).

No Ray and no datastore.
"""

from math import sqrt
from typing import Callable, Sequence

import numpy as np

from ComputeTargets.WKB_Gk import Gk_omegaEff_sq_correction, Gk_omegaEff_sq_leading
from ComputeTargets.WKB_Tk import Tk_omegaEff_sq_correction, Tk_omegaEff_sq_leading

SECTORS = ("Gk", "Tk")

_SECTOR_FUNCTIONS = {
    "Gk": (Gk_omegaEff_sq_leading, Gk_omegaEff_sq_correction),
    "Tk": (Tk_omegaEff_sq_leading, Tk_omegaEff_sq_correction),
}


def _check_sector(sector: str) -> str:
    if sector not in _SECTOR_FUNCTIONS:
        raise ValueError(
            f"phase_residual: unknown sector '{sector}' (expected one of {SECTORS})"
        )
    return sector


def phase_residual_integrand(model, k: float, sector: str) -> Callable[[float], float]:
    """
    The residual integrand ``C/(omega + omega_0)`` in ``z``, for one background model, one
    wavenumber and one sector.

    This is the function ``CumulativeTable`` accumulates, and it is handed over *unsigned*: the
    table holds ``R(z) = int_z^{z_top} C/(omega + omega_0) dz'``, so
    ``R.delta(z_i, z) = int_z^{z_i} C/(omega + omega_0) dz'`` is the ``rho`` of the identity in
    the module docstring with no sign flip anywhere.

    :param model: anything exposing ``.functions`` (a ``BackgroundModel``, or one of the
        campaign's stand-ins)
    :param k: the comoving wavenumber, in the model's units
    :param sector: ``"Gk"`` or ``"Tk"``
    :raises ValueError: if ``omega^2 <= 0`` at the requested redshift (the Liouville-Green region
        has ``omega^2 > 0`` by construction; outside it the phase is not defined and
        ``WKB_phase_function`` raises in the same way), or if the leading term is negative (a
        ``c_s^2 < 0`` stand-in in the ``Tk`` sector)
    """
    _check_sector(sector)
    leading_fn, correction_fn = _SECTOR_FUNCTIONS[sector]
    k = float(k)

    def f(z: float) -> float:
        leading = leading_fn(model, k, z)
        correction = correction_fn(model, k, z)
        omega_sq = leading + correction

        if leading < 0.0 or omega_sq <= 0.0:
            raise ValueError(
                f"phase_residual[{sector}]: the Liouville-Green frequency is not positive at "
                f"z = {z:.8g} for k = {k:.8g} (leading = {leading:.8g}, "
                f"correction = {correction:.8g}, omega^2 = {omega_sq:.8g}) on cosmology "
                f"{type(getattr(model, 'cosmology', None)).__name__} "
                f"(store_id={getattr(getattr(model, 'cosmology', None), 'store_id', None)}); "
                "the residual is only defined inside the WKB region"
            )

        return correction / (sqrt(omega_sq) + sqrt(leading))

    return f


# How far above its turning point the node range is allowed to reach: a node is retained only
# where the frequency keeps at least this fraction of its leading term, ``omega^2 >= margin *
# omega_0^2``. The bare condition ``omega^2 > 0`` is not usable. On ``QCD_Cosmology`` the sign of
# the frequency near the turning point is not resolved by the background: at k = 3e8 the ratio
# ``omega^2/omega_0^2`` scatters by +-0.1 between neighbouring nodes around z ~ 4e15
# ([02-qcd-T-z-spline-node-tolerance]), the sign is not monotone in z -- the Green's-function
# frequency is positive again at the top of the production grid, z >= 1.9e16 -- and a panel whose
# two nodes are both positive can still hold an abscissa where omega^2 < 0, measured at
# z = 3.61e15, where the build raises.
#
# One half is far above that scatter and far below any anchor a producer can hand in. The cut it
# makes lies *above*, in z, the highest node at which the WKB validity criterion
# |d ln omega/dz|/omega <= 1 holds -- measured on both production models, both sectors, at
# k = 1e5 and 3e8 -- and ``WKB_phase_function`` (retired in handover prompt 23) refused an anchor
# where that criterion is violated. So the range covered every anchor the producer accepted, with
# margin: production anchors are three e-folds inside the horizon, where the ratio exceeds 0.99.
# The source grid's density criterion reads the integrand over this range (main.py).
RESIDUAL_WKB_REGION_MARGIN = 0.5


def residual_node_range(
    model,
    k: float,
    z_grid: Sequence[float],
    sector: str,
    margin: float = RESIDUAL_WKB_REGION_MARGIN,
) -> np.ndarray:
    """
    The nodes the residual table for one ``(model, k, sector)`` is built on: the background
    model's own grid, restricted at the top to the **highest node at which the Liouville-Green
    frequency is positive**, by the margin ``RESIDUAL_WKB_REGION_MARGIN`` of its leading term,
    and at the bottom to the lowest grid node.

    The range depends only on ``(model, k, sector)``, never on an object's anchor or sample set,
    so one table serves every object of that wavenumber. The top must be *found*, not assumed:
    ``phase_residual_integrand`` refuses to evaluate where ``omega^2 <= 0``, and how far up the
    grid the frequency stays positive is ``k``-dependent and model-dependent (on ``LambdaCDM``
    the Green's-function correction vanishes in the radiation era and nothing at all is cut; in
    the transfer-function sector the cut removes 250-620 of the production grid's 1,732 nodes,
    landing about 1.25 e-folds inside the horizon).

    It is found by walking the grid **upwards from its lowest node** -- where the mode is deep
    inside the horizon and the frequency is positive by construction -- and stopping at the first
    node where ``leading < 0`` or ``leading + correction < margin * leading``, tested through the
    same split functions the integrand uses so that the test and the integrand cannot disagree.
    The range is therefore the largest run of nodes reaching the bottom of the grid, not merely
    everything below the highest positive node: see ``RESIDUAL_WKB_REGION_MARGIN`` for why the
    difference matters.

    :param model: anything exposing ``.functions``
    :param k: the comoving wavenumber, in the model's units
    :param z_grid: the background model's grid, strictly descending in ``z``
    :param sector: ``"Gk"`` or ``"Tk"``
    :param margin: the fraction of the leading term the frequency must keep at a retained node
    :return: the nodes, strictly descending in ``z``
    :raises ValueError: if the lowest node of the grid already fails the test, or if fewer than
        two nodes remain
    """
    _check_sector(sector)
    leading_fn, correction_fn = _SECTOR_FUNCTIONS[sector]
    k = float(k)
    margin = float(margin)

    z = np.asarray(z_grid, dtype=float)
    if z.ndim != 1 or z.size < 2:
        raise ValueError(
            f"residual_node_range[{sector}]: at least two grid nodes are required "
            f"(got {z.size})"
        )
    if not np.all(np.diff(z) < 0.0):
        raise ValueError(
            f"residual_node_range[{sector}]: the grid must be strictly descending in z"
        )

    z_list = z.tolist()
    top = len(z_list)
    for j in range(len(z_list) - 1, -1, -1):
        z_node = z_list[j]
        leading = leading_fn(model, k, z_node)
        if leading < 0.0:
            break
        if leading + correction_fn(model, k, z_node) < margin * leading:
            break
        top = j

    if top >= len(z_list):
        raise ValueError(
            f"residual_node_range[{sector}]: the Liouville-Green frequency does not keep the "
            f"fraction {margin:.3g} of its leading term even at the lowest node of the grid, "
            f"z = {z[-1]:.8g}, for k = {k:.8g}; no part of the grid lies inside the WKB region "
            "for this wavenumber"
        )

    nodes = z[top:]
    if nodes.size < 2:
        raise ValueError(
            f"residual_node_range[{sector}]: only {nodes.size} node(s) of the grid lie inside "
            f"the WKB region for k = {k:.8g} (from z = {z[top]:.8g}); at least two are required"
        )
    return nodes
