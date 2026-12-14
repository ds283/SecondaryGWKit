"""
Prompt 16, step 7: why L_x and L_z coincide in the hand-over window on production's LambdaCDM
(EXACT-PHASE-PROTOTYPE.md §6). On the model s05 builds, at x = 1e7, 1e4, 400, 19, for both k and both
sectors, it prints 1 - 3 wPerturbations, C/A and (1+z)^2 {x, z}.

It also prints the analytic value. With radiation and matter only, {x, z} = Omega_m^2/(2 Omega_r^2 (1+z)^4)
for T, where x' is proportional to 1/(s (Omega_m + Omega_r s)) and {1/s, s} = 0.

Run:
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s07_lcdm_schwarzian.py
"""

import sys
from math import expm1
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ep_common as ep  # noqa: E402
import s05_lcdm as s5  # noqa: E402

SCRIPT = Path(__file__).resolve()


def main():
    model, units, zend, grid = s5.build_model()
    cosmo = model.cosmology
    om, orad = cosmo.omega_m, cosmo.omega_r
    lines = [
        f"imports s05_lcdm.py sha256 {ep.sha256_of(Path(s5.__file__))}",
        f"Omega_m = {om}, Omega_r = {orad}",
    ]
    for k_inv in s5.K_INV_MPC:
        k = k_inv / units.Mpc
        for sector in ep.SECTORS:
            c = s5.Coord(model, sector, k, zend, float(max(grid.as_float_list())))
            for x in (1.0e7, 1.0e4, 400.0, 19.0):
                z = expm1(c.t_of_x(x))
                s = 1.0 + z
                w = model.functions.wPerturbations(z)
                A = ep.leading(model, sector, k, z)
                C = ep.correction(model, sector, k, z)
                S = ep.schwarzian_x_z_only(model, sector, z)
                pred = om * om / (2.0 * orad * orad * s**4) if sector == "T" else None
                lines.append(
                    f"k={k_inv:.0e}/Mpc {sector} x={x:g}: z={z:.4e} 1-3w={1 - 3 * w:.3e} C/A={C / A:+.3e} "
                    f"(1+z)^2 {{x,z}}={s * s * S:+.4e}"
                    + (
                        ""
                        if pred is None
                        else f"  analytic (radiation + matter) {s * s * pred:+.4e}"
                    )
                )
    ep.write_text("s07_lcdm_schwarzian.txt", lines, SCRIPT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
