"""
Shared pieces of `handover` prompt 16's measurement: the constant-w stand-in models, the
production-shaped arms L_z and L_x, the mpmath Bessel-modulus reference, the reading grids and
the record writer.

Nothing here changes production. Production's functions are imported read-only and called as
the consumers call them. No Ray is started, no store is opened, no lock is taken.

Conventions (prompt 16 §0, §2):

* s = 1 + z; t = ln(1+z), the variable production integrates in.
* At constant w, H = H0 s^p with p = epsilon = 3(1+w)/2 = 1 + m, m = (1+3w)/2, and the conformal
  time is tau = 1/(H0 m s^m), so x = k c tau with c = c_s = sqrt(w) for T and c = 1 for G.
* The arms are compared with the exact phase rate of the code's equation, the Bessel modulus
  phase: d(vartheta)/dx = 2/(pi x (J_nu^2 + Y_nu^2)), vartheta = atan2(J_nu, -Y_nu) (+2 pi n).
  The code's theta increases with z, d(theta)/dz = +omega; so omega_ref = (d vartheta/dx) |dx/dz|.
* The phase error of an arm accumulated from x_s down to x is
  E(x) = int_{z_s}^{z} (omega_arm - omega_ref) dz, positive when the arm runs fast.
"""

import hashlib
import json
import platform
import sys
from fractions import Fraction
from math import log, log1p, sqrt
from pathlib import Path

import mpmath as mp
import numpy as np

from ComputeTargets.BackgroundModel import ModelFunctions
from ComputeTargets.TkSourceFunctions import TkSourceFunctions
from ComputeTargets.WKB_Gk import (
    Gk_d_ln_omegaEff_dz,
    Gk_omegaEff_sq,
    Gk_omegaEff_sq_correction,
    Gk_omegaEff_sq_leading,
)
from ComputeTargets.WKB_Tk import (
    Tk_d_ln_omegaEff_dz,
    Tk_omegaEff_sq,
    Tk_omegaEff_sq_correction,
    Tk_omegaEff_sq_leading,
)
from ComputeTargets.tests.test_gk_wkb_phase import _attach_tables_from_integrands

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent
OUT = RECORDS / "out"

#: working precision of every reference value (prompt 16 §2.2)
REF_DPS = 40

#: the four constant-w models of prompt 16 §2.1, as exact fractions: (label, w)
W_CASES = (
    ("1/3", Fraction(1, 3)),
    ("2/9", Fraction(2, 9)),
    ("1/5", Fraction(1, 5)),
    ("1/9", Fraction(1, 9)),
)

SECTORS = ("T", "G")

#: the reading points of prompt 16 §2.4 items 2 and 3
READ_X = (400.0, 100.0, 19.0, 10.0, 5.0, 2.0)

#: the three columns of prompt 16 §3 item 2
TABLE_X = (400.0, 19.0, 5.0)

#: the hand-over window, x = e^3 .. e^6 (TkNumericIntegration's stop search window)
HANDOVER_X_LO = float(np.exp(3.0))
HANDOVER_X_HI = float(np.exp(6.0))

#: the fit window of prompt 16 §0: 41 values of x from 10 to 1000
FIT_X = tuple(float(v) for v in np.geomspace(1.0e3, 10.0, 41))

#: x(z = 0) of the stand-in, per sector: above every start x_s used (x_prod included)
X_AT_Z0 = {"T": 1.0e9, "G": 1.0e11}


# ------------------------------------------------------------------------------------------
# records
# ------------------------------------------------------------------------------------------


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(script_path) -> dict:
    """Every output names its script's SHA-256, and this module's."""
    return {
        "script": Path(script_path).name,
        "script_sha256": sha256_of(script_path),
        "ep_common_sha256": sha256_of(__file__),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "mpmath": mp.__version__,
        "platform": platform.platform(),
    }


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Fraction):
        return str(o)
    if isinstance(o, mp.mpf):
        return mp.nstr(o, 20)
    raise TypeError(f"not JSON-serialisable: {type(o)}")


def write_json(name: str, payload: dict, script_path) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    body = {"provenance": provenance(script_path)} | payload
    path.write_text(json.dumps(body, indent=1, default=_json_default) + "\n")
    return path


def write_text(name: str, lines, script_path) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    prov = provenance(script_path)
    head = [
        f"# {name}",
        f"# script {prov['script']} sha256 {prov['script_sha256']}",
        f"# ep_common.py sha256 {prov['ep_common_sha256']}",
        f"# python {prov['python']} numpy {prov['numpy']} mpmath {prov['mpmath']}",
        "",
    ]
    path.write_text("\n".join(head + list(lines)) + "\n")
    return path


# ------------------------------------------------------------------------------------------
# the constant-w stand-in (prompt 16 §2.1)
# ------------------------------------------------------------------------------------------


class ConstWModel:
    """
    A constant-w background carrying production's ``ModelFunctions`` names, with closed forms for
    every function and production's ``CumulativeTable``s for ``tau``, ``cs_tau`` and
    ``friction_F`` (``test_gk_wkb_phase._attach_tables_from_integrands``, exactly as
    ``compute_background`` builds them).

    No production ``BackgroundModel`` can carry a constant-w background: ``BackgroundModel``
    is built from a ``BaseCosmology`` through ``compute_background`` and a datastore row, and no
    cosmology class in ``CosmologyModels`` has a constant equation of state. Hence a stand-in, in
    the pattern of ``test_tk_source_functions.FakeModel``.

    ``d3_wPerturbations_dz3`` is an attribute of the stand-in, **not** of ``ModelFunctions``:
    production has no third derivative of ``wPerturbations``. Only L_x's amplitude derivative,
    and K's start from L_x's data, call it (prompt 16 §2.5).
    """

    def __init__(self, w: Fraction, H0: float = 1.0, z_nodes=None):
        self.w_frac = Fraction(w)
        self.w = float(self.w_frac)
        self.H0 = float(H0)
        # the same double the production-shaped FakeModel forms: p = epsilon = 3(1+w)/2
        self.p = 1.5 * (1.0 + self.w)
        self.cosmology = None
        w_ = self.w
        p_ = self.p
        self.functions = ModelFunctions(
            Hubble=self.Hubble,
            epsilon=lambda z: p_,
            d_epsilon_dz=lambda z: 0.0,
            d2_epsilon_dz2=lambda z: 0.0,
            wBackground=lambda z: w_,
            wPerturbations=lambda z: w_,
            tau=self.tau,
            T_photon=lambda z: 0.0,
            d_lnH_dz=lambda z: p_ / (1.0 + z),
            d2_lnH_dz2=lambda z: -p_ / (1.0 + z) ** 2,
            d3_lnH_dz3=lambda z: 2.0 * p_ / (1.0 + z) ** 3,
            d_wPerturbations_dz=lambda z: 0.0,
            d2_wPerturbations_dz2=lambda z: 0.0,
        )
        self.d3_wPerturbations_dz3 = lambda z: 0.0
        if z_nodes is not None:
            _attach_tables_from_integrands(
                self,
                z_nodes,
                lambda z: 1.0 / self.Hubble(z),
                lambda z: sqrt(w_) / self.Hubble(z),
                lambda z: -1.5 * (1.0 + w_) / (1.0 + z),
            )

    def Hubble(self, z: float) -> float:
        return self.H0 * (1.0 + z) ** self.p

    def tau(self, z: float) -> float:
        return 1.0 / (self.H0 * (self.p - 1.0) * (1.0 + z) ** (self.p - 1.0))


def k_for(sector: str, w: Fraction, H0: float = 1.0) -> float:
    """The wavenumber that puts x(z = 0) at X_AT_Z0[sector] on the stand-in (a double)."""
    wf = float(w)
    p = 1.5 * (1.0 + wf)
    m = p - 1.0
    c = sqrt(wf) if sector == "T" else 1.0
    return X_AT_Z0[sector] * H0 * m / c


def table_nodes(
    sector: str, w: Fraction, x_top: float, x_bottom: float, per_decade=100
):
    """
    Production-density nodes for the stand-in's tables: log-spaced in z, ``per_decade`` per decade
    of z (``wavenumber_exit_time.populate_z_sample``'s lattice), descending, spanning x_top..x_bottom
    with one node of margin each end.
    """
    z_top = z_of_x(sector, w, x_bottom) * 1.5
    z_bot = z_of_x(sector, w, x_top) / 1.5
    num = int(round(per_decade * (np.log10(z_top) - np.log10(z_bot)) + 0.5))
    return np.logspace(np.log10(z_top), np.log10(z_bot), num=num)


# ------------------------------------------------------------------------------------------
# x <-> z on the stand-in, exactly
# ------------------------------------------------------------------------------------------


def _mp_params(sector: str, w: Fraction):
    """The stand-in's own doubles, held exactly: w, p, m, c, k, H0."""
    wf = float(w)
    p = 1.5 * (1.0 + wf)
    k = k_for(sector, w)
    return {
        "w": mp.mpf(wf),
        "p": mp.mpf(p),
        "m": mp.mpf(p) - 1,
        "c": mp.sqrt(mp.mpf(wf)) if sector == "T" else mp.mpf(1),
        "k": mp.mpf(k),
        "H0": mp.mpf(1),
    }


def x_of_z_mp(sector: str, w: Fraction, z: float):
    with mp.workdps(REF_DPS + 10):
        q = _mp_params(sector, w)
        s = 1 + mp.mpf(z)
        return q["k"] * q["c"] / (q["H0"] * q["m"] * s ** q["m"])


def z_of_x(sector: str, w: Fraction, x: float) -> float:
    """The double z whose exact x(z) is nearest x; readings use x(z) recomputed from it."""
    with mp.workdps(REF_DPS + 10):
        q = _mp_params(sector, w)
        s = (q["k"] * q["c"] / (q["H0"] * q["m"] * mp.mpf(x))) ** (1 / q["m"])
        return float(s - 1)


# ------------------------------------------------------------------------------------------
# the index nu, from the code's own Q_z
# ------------------------------------------------------------------------------------------


def nu_from_code_Qz(sector: str, w, p):
    """
    nu derived from the code's normal-form coefficient at constant w (prompt 16 §2.2).

    Q_z = A + B + C with A = c^2 k^2/H^2 = m^2 x^2/s^2 and, at constant w (w' = eps' = 0, so
    B = 0), C = c_0/s^2 with
        T: c_0 = (3/2)(1+eps)(1+w) - eps(3 + eps/2)/2 - (9/4)(1+w)^2   (WKB_Tk._Tk_correction_terms)
        G: c_0 = 3 eps/2 - eps^2/4 - 2                                   (WKB_Gk._Gk_correction_terms)
    In x: Q_x = (Q_z - {x,z}/2)/x'^2 with x'^2 = m^2 x^2/s^2 and {x, z} = (1 - m^2)/(2 s^2)
    (x ∝ s^-m), so Q_x = 1 + (c_0 - (1 - m^2)/4)/(m^2 x^2) = 1 - (nu^2 - 1/4)/x^2:
        nu^2 = 1/4 - (c_0 - (1 - m^2)/4)/m^2.
    ``w`` and ``p`` (= eps) may be mpf or Fraction.
    """
    m = p - 1
    if sector == "T":
        c0 = (
            Fraction(3, 2) * (1 + p) * (1 + w)
            - p * (3 + p / 2) / 2
            - Fraction(9, 4) * (1 + w) * (1 + w)
        )
    else:
        c0 = Fraction(3, 2) * p - p * p / 4 - 2
    nu2 = Fraction(1, 4) - (c0 - (1 - m * m) / 4) / (m * m)
    return c0, nu2


# ------------------------------------------------------------------------------------------
# the reference (prompt 16 §2.2)
# ------------------------------------------------------------------------------------------


class Reference:
    """
    The exact solution of the code's equation on the stand-in, at REF_DPS digits: the Bessel
    modulus phase. Built on the stand-in's own doubles (w, p, k), so that the comparison with the
    arms carries no rounding of the background's parameters beyond the stand-in's own
    evaluation of ``s**p``.
    """

    def __init__(self, sector: str, w: Fraction):
        self.sector = sector
        self.w_frac = Fraction(w)
        with mp.workdps(REF_DPS + 10):
            self.q = _mp_params(sector, w)
            q = self.q
            if sector == "T":
                c0 = (
                    mp.mpf(3) / 2 * (1 + q["p"]) * (1 + q["w"])
                    - q["p"] * (3 + q["p"] / 2) / 2
                    - mp.mpf(9) / 4 * (1 + q["w"]) ** 2
                )
            else:
                c0 = mp.mpf(3) / 2 * q["p"] - q["p"] ** 2 / 4 - 2
            m = q["m"]
            self.c0 = c0
            self.nu = mp.sqrt(mp.mpf(1) / 4 - (c0 - (1 - m * m) / 4) / (m * m))
        self._cache = {}

    def at_x(self, x):
        """Bessel-modulus quantities in x: alpha_x, d ln alpha_x/dx, rho = vartheta - x."""
        with mp.workdps(REF_DPS + 10):
            x = mp.mpf(x)
            nu = self.nu
            J = mp.besselj(nu, x)
            Y = mp.bessely(nu, x)
            dJ = mp.besselj(nu, x, 1)
            dY = mp.bessely(nu, x, 1)
            N = J * J + Y * Y
            alpha_x = 2 / (mp.pi * x * N)
            dln_alpha_x = -1 / x - 2 * (J * dJ + Y * dY) / N
            # vartheta = atan2(J, -Y) + 2 pi n, rho = vartheta - x; n fixed against Hankel's
            # expansion rho ~ c_nu + (mu - 1)/(8 x) + (mu - 1)(mu - 25)/(384 x^3), mu = 4 nu^2
            mu = 4 * nu * nu
            c_nu = mp.pi / 4 - mp.pi * nu / 2
            xe = max(x, mp.mpf(2))
            est = c_nu + (mu - 1) / (8 * xe) + (mu - 1) * (mu - 25) / (384 * xe**3)
            raw = mp.atan2(J, -Y) - x
            n = mp.nint((est - raw) / (2 * mp.pi))
            rho = raw + 2 * mp.pi * n
        return {
            "alpha_x": alpha_x,
            "dln_alpha_x": dln_alpha_x,
            "rho": rho,
            "J": J,
            "Y": Y,
        }

    def at_z(self, z: float) -> dict:
        """
        The reference at the double z, with x = x(z) exact: omega_ref = d theta/dz, the code's
        d ln M/dz, and rho_ref(x) = vartheta(x) - x. Cached by z.
        """
        key = float(z)
        if key in self._cache:
            return self._cache[key]
        with mp.workdps(REF_DPS + 10):
            q = self.q
            s = 1 + mp.mpf(z)
            x = q["k"] * q["c"] / (q["H0"] * q["m"] * s ** q["m"])
            b = self.at_x(x)
            dxdz_abs = q["m"] * x / s
            omega = b["alpha_x"] * dxdz_abs
            # d ln omega/dz = (d ln alpha_x/dx) dx/dz + d ln|dx/dz|/dz, dx/dz = -m x/s
            dln_omega = b["dln_alpha_x"] * (-dxdz_abs) + (-q["m"] / s - 1 / s)
            eps = q["p"]
            if self.sector == "T":
                dlnM = -eps / (2 * s) + mp.mpf(3) / 2 * (1 + q["w"]) / s - dln_omega / 2
                dlnM_scale = dlnM
            else:
                dlnM = -eps / (2 * s) - dln_omega / 2
                # G's d ln M/dz is the difference of two parts of size eps/(2s), and vanishes
                # identically at w = 1/3 (G = sin). Its error is scaled by that size instead.
                dlnM_scale = eps / (2 * s)
            out = {
                "z": key,
                "x": x,
                "omega": omega,
                "dln_omega": dln_omega,
                "dlnM": dlnM,
                "dlnM_scale": dlnM_scale,
                "rho": b["rho"],
                "alpha_x": b["alpha_x"],
            }
        self._cache[key] = out
        return out


# ------------------------------------------------------------------------------------------
# production's split, and the arms L_z and L_x (prompt 16 §2.3)
# ------------------------------------------------------------------------------------------

_LEADING = {"T": Tk_omegaEff_sq_leading, "G": Gk_omegaEff_sq_leading}
_CORRECTION = {"T": Tk_omegaEff_sq_correction, "G": Gk_omegaEff_sq_correction}
_OMEGA_SQ = {"T": Tk_omegaEff_sq, "G": Gk_omegaEff_sq}
_DLN_OMEGA = {"T": Tk_d_ln_omegaEff_dz, "G": Gk_d_ln_omegaEff_dz}


def leading(model, sector, k, z):
    return _LEADING[sector](model, k, z)


def correction(model, sector, k, z):
    return _CORRECTION[sector](model, k, z)


def omega_sq(model, sector, k, z):
    return _OMEGA_SQ[sector](model, k, z)


def dln_omega(model, sector, k, z):
    return _DLN_OMEGA[sector](model, k, z)


class _TkConsumerShim:
    """
    ``TkSourceFunctions``' own ``omega`` and ``dlnM_dz``, called unbound on an object carrying only
    the attributes those two methods read, with its WKB-region guard opened to every z. This is
    the consumer's arithmetic, line for line; nothing of TkSourceFunctions is re-implemented.
    """

    def __init__(self, model, k):
        self._model = model
        self._k_float = float(k)
        self._WKB_max_z = float("inf")
        self._WKB_min_z = -1.0
        self._switch_z = float("nan")
        self._z_init = float("nan")

    _check_WKB = TkSourceFunctions._check_WKB
    omega = TkSourceFunctions.omega
    dlnM_dz = TkSourceFunctions.dlnM_dz


def Lz_omega_dlnM(model, sector, k, z):
    """
    The control: production's omega = sqrt(Q_z) and its d ln M/dz, as the consumers form them.

    T: ``TkSourceFunctions.omega`` and ``.dlnM_dz`` themselves. G has no closed-form consumer of
    either (``GkSourcePolicyData`` splines the stored amplitude ``sin_coeff sqrt(H_ratio/omega)``),
    so G's pair is formed from the producer's amplitude ``sqrt(H_init/H/omega)``
    (``GkWKBIntegration.store``): d ln M/dz = -eps/(2s) - (1/2) Gk_d_ln_omegaEff_dz.
    Returns (nan, nan) where omega^2 <= 0.
    """
    Q = omega_sq(model, sector, k, z)
    if not Q > 0.0:
        return float("nan"), float("nan")
    if sector == "T":
        shim = _TkConsumerShim(model, k)
        return shim.omega(z), shim.dlnM_dz(z)
    s = 1.0 + z
    eps = model.functions.epsilon(z)
    return sqrt(Q), -eps / (2.0 * s) - 0.5 * dln_omega(model, sector, k, z)


def schwarzian_x_z(model, sector, z):
    """
    {x, z} and its z-derivative, for x = k tau_s (T) or k tau (G), from the model's functions:
    with g = x''/x' = d ln(c/H)/dz,  {x, z} = g' - g^2/2,  d{x, z}/dz = g'' - g g'.
        T: g = w'/(2w) - eps/s     (needs w, w', w'', and w''' for the derivative)
        G: g = -eps/s              (needs eps, eps', and eps'' for the derivative)
    """
    f = model.functions
    s = 1.0 + z
    eps = f.epsilon(z)
    e1 = f.d_epsilon_dz(z)
    e2 = f.d2_epsilon_dz2(z)
    if sector == "T":
        w = f.wPerturbations(z)
        w1 = f.d_wPerturbations_dz(z)
        w2 = f.d2_wPerturbations_dz2(z)
        w3 = model.d3_wPerturbations_dz3(z)
        g = w1 / (2.0 * w) - eps / s
        g1 = w2 / (2.0 * w) - w1 * w1 / (2.0 * w * w) - e1 / s + eps / (s * s)
        g2 = (
            w3 / (2.0 * w)
            - 1.5 * w1 * w2 / (w * w)
            + w1 * w1 * w1 / (w * w * w)
            - e2 / s
            + 2.0 * e1 / (s * s)
            - 2.0 * eps / (s * s * s)
        )
    else:
        g = -eps / s
        g1 = -e1 / s + eps / (s * s)
        g2 = -e2 / s + 2.0 * e1 / (s * s) - 2.0 * eps / (s * s * s)
    return g1 - 0.5 * g * g, g2 - g * g1


def schwarzian_x_z_only(model, sector, z):
    """{x, z} alone: needs no third derivative of w (T) and no eps'' (G)."""
    f = model.functions
    s = 1.0 + z
    eps = f.epsilon(z)
    e1 = f.d_epsilon_dz(z)
    if sector == "T":
        w = f.wPerturbations(z)
        w1 = f.d_wPerturbations_dz(z)
        w2 = f.d2_wPerturbations_dz2(z)
        g = w1 / (2.0 * w) - eps / s
        g1 = w2 / (2.0 * w) - w1 * w1 / (2.0 * w * w) - e1 / s + eps / (s * s)
    else:
        g = -eps / s
        g1 = -e1 / s + eps / (s * s)
    return g1 - 0.5 * g * g


def Lx_omega(model, sector, k, z):
    """
    L_x's frequency, omega_z^2 = Q_z - {x, z}/2, formed as leading + (correction - {x, z}/2) so that
    nothing large is differenced. nan where it is not positive.
    """
    A = leading(model, sector, k, z)
    rest = correction(model, sector, k, z) - 0.5 * schwarzian_x_z_only(model, sector, z)
    W2 = A + rest
    if not W2 > 0.0:
        return float("nan")
    return sqrt(W2)


def Lx_omega_dlnM(model, sector, k, z):
    """
    L_x's frequency and its matching amplitude derivative, M ∝ (amplitude prefactor) omega_Lx^(-1/2):
    d ln omega_Lx/dz = (dQ_z/dz - (1/2) d{x,z}/dz)/(2 omega_Lx^2), dQ_z/dz = 2 Q_z * *_d_ln_omegaEff_dz.
    """
    W = Lx_omega(model, sector, k, z)
    if W != W:
        return float("nan"), float("nan")
    S, dS = schwarzian_x_z(model, sector, z)
    Q = omega_sq(model, sector, k, z)
    dQ = 2.0 * Q * dln_omega(model, sector, k, z)
    dlnW = (dQ - 0.5 * dS) / (2.0 * W * W)
    f = model.functions
    s = 1.0 + z
    eps = f.epsilon(z)
    if sector == "T":
        cs2 = f.wPerturbations(z)
        dlnM = -eps / (2.0 * s) - 0.5 * dlnW + 1.5 * (1.0 + cs2) / s
    else:
        dlnM = -eps / (2.0 * s) - 0.5 * dlnW
    return W, dlnM


def dlnM_err(value: float, r: dict) -> float:
    """
    The d ln M/dz error: relative, (value - ref)/ref, for T; for G, (value - ref)/(eps/(2s)), the
    size of either of the two parts that cancel in G's d ln M/dz (it is zero at w = 1/3).
    """
    if value != value:
        return float("nan")
    with mp.workdps(REF_DPS):
        return float((mp.mpf(value) - r["dlnM"]) / r["dlnM_scale"])


def rel_err(value: float, ref) -> float:
    """(value - ref)/ref, formed at the reference's precision; nan propagates."""
    if value != value:
        return float("nan")
    with mp.workdps(REF_DPS):
        return float(mp.mpf(value) / ref - 1)


# ------------------------------------------------------------------------------------------
# grids and fits
# ------------------------------------------------------------------------------------------


def reading_grid(x_s: float):
    """41 log-spaced x from x_s down to 1, with the READ_X points at or below x_s; descending."""
    xs = set(float(v) for v in np.geomspace(x_s, 1.0, 41))
    xs.update(v for v in READ_X if v <= x_s)
    return sorted(xs, reverse=True)


def fit_power_law(xs, errs, powers=(2, 4, 6)):
    """
    Least-squares fit err(x) = sum_p c_p x^-p, done as err * x^p0 = sum c_p x^(p0 - p) with p0 the
    lowest power (a relative weighting). Returns {p: c_p} and the rms of the relative residual.
    """
    xs = np.asarray(xs, dtype=float)
    e = np.asarray(errs, dtype=float)
    ok = np.isfinite(e)
    xs, e = xs[ok], e[ok]
    p0 = min(powers)
    A = np.stack([xs ** (p0 - p) for p in powers], axis=1)
    rhs = e * xs**p0
    coef, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    resid = rhs - A @ coef
    scale = np.max(np.abs(rhs)) if np.max(np.abs(rhs)) > 0 else 1.0
    return {int(p): float(c) for p, c in zip(powers, coef)}, float(
        np.sqrt(np.mean(resid**2)) / scale
    )


def gauss_phase_error(
    err_fn, ref: Reference, sector, w, x_hi, x_points, per_efold=8, order=12
):
    """
    E(x) = int_x^{x_hi} e(x') d vartheta/dx' dx' for each x in x_points (descending, below x_hi),
    with e the arm's relative omega error, by Gauss-Legendre in ln x, ``per_efold`` panels per
    e-fold and ``order`` nodes per panel. ``err_fn(z)`` returns the arm's relative error at the
    double z. Because d theta = omega dz, int (omega_arm - omega_ref) dz = int e omega_ref dz =
    int e d vartheta (the arm's error weighted by the exact phase increment).
    """
    nodes, weights = np.polynomial.legendre.leggauss(order)
    out = {}
    acc = 0.0
    upper = x_hi
    for xp in x_points:
        if xp >= upper:
            out[xp] = acc
            continue
        ua, ub = log(xp), log(upper)
        npan = max(1, int(np.ceil((ub - ua) * per_efold)))
        edges = np.linspace(ua, ub, npan + 1)
        seg = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            for t, wgt in zip(nodes, weights):
                u = mid + half * t
                z = z_of_x(sector, w, float(np.exp(u)))
                r = ref.at_z(z)
                e = err_fn(z)
                # d vartheta = alpha_x dx = alpha_x x du
                seg += wgt * half * e * float(r["alpha_x"] * r["x"])
        acc += seg
        out[xp] = acc
        upper = xp
    return out
