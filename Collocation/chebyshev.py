"""
Chebyshev primitives on the Lobatto (extremal) nodes: the nodes and first-derivative matrix, the
Clenshaw-Curtis weights, the coefficients of the interpolant through nodal values, and the
interpolant itself on an interval, for evaluation and integration.

``lobatto_base``, ``lobatto_matrices``, ``cc_weights_base`` and ``cc_weights`` moved here from
``AdaptiveLevin/levin_quadrature.py`` (where they were ``_chebyshev_base``, ``chebyshev_matrices``,
``_cc_weights_base`` and ``_cc_weights``), with their code, caches and read-only flags unchanged
(`handover` prompt 20). ``AdaptiveLevin`` imports them from here under its old names, one way;
this module imports nothing from it.

Conventions:

* **Node count, not degree.** ``lobatto_base(N)`` and ``lobatto_matrices(span, N)`` take the node
  count N; the interpolant through them has degree N - 1. (Trefethen's ``cheb(n)``, and the
  measurement harness's ``cheb_D(n)`` of `handover` prompt 16, take the degree n = N - 1.)
* **The nodes descend.** Node 0 is +1 on the reference interval and the upper end b of a span
  (a, b); node N - 1 is -1 and a. ``lobatto_matrices`` sets its two end nodes to the span's ends
  exactly, bit for bit, after the affine map; the harness's map ``a + (x + 1)(b - a)/2`` did not,
  and its interior nodes round differently too.
* **The cached arrays are read-only and shared,** between ``AdaptiveLevin`` and this package's
  own solvers. Nothing may write to them: every function here forms new arrays from them.
* ``chebyshev_coefficients`` and ``chebyshev_interpolant`` take nodal values in that same
  descending order, value 0 at the upper end.

Imports only the standard library, numpy and scipy (``Collocation/__init__.py``).
"""

from functools import lru_cache
from math import ceil, floor
from typing import Tuple

import numpy as np
from numpy.polynomial import chebyshev as npcheb
from scipy.linalg import toeplitz


@lru_cache(maxsize=32)
def lobatto_base(N: int):
    """
    Compute the Chebyshev spectral collocation points (corresponding to the extremal points)
    and the first order spectral differentiation matrix, on the reference interval [-1, 1].

    Only the affine rescaling to an arbitrary interval depends on the endpoints, so this part of the
    construction is cached: AdaptiveLevin's driver evaluates many subregions at the same Chebyshev
    order, and rebuilding these matrices each time is a significant fraction of the cost of the
    linear solve they feed.

    The returned arrays are marked read-only and shared between callers. lobatto_matrices() below
    only ever forms new arrays from them, so this is safe; do not mutate them in place.

    Based on the implementation by Wiedeman & Reddy (http://dx.doi.org/10.1145/365723.365727)
    and pyddx (https://github.com/ronojoy/pyddx)
    :param N:
    :return:
    """
    n1 = floor(N / 2)
    n2 = ceil(N / 2)

    k = np.arange(N)
    theta = k * np.pi / (N - 1)

    # Compute the Chebyshev collocation points
    # x = np.cos(np.pi*np.linspace(N-1,0,N)/(N-1))                # obvious way
    x = np.sin(
        np.pi * ((N - 1.0) - 2.0 * np.linspace(N - 1.0, 0, N)) / (2.0 * (N - 1.0))
    )  # W&R way
    x = x[::-1]

    # Assemble the differentiation matrices
    T = np.tile(theta / 2, (N, 1))
    DX = 2 * np.sin(T.T + T) * np.sin(T.T - T)  # trigonometric identity
    DX[n1:, :] = -np.flipud(np.fliplr(DX[0:n2, :]))  # flipping trick
    DX[range(N), range(N)] = 1.0  # diagonals of D
    DX = DX.T

    C = toeplitz((-1.0) ** k)  # matrix with entries c(k)/c(j)
    C[0, :] *= 2
    C[-1, :] *= 2
    C[:, 0] *= 0.5
    C[:, -1] *= 0.5

    Z = 1.0 / DX  # Z contains entries 1/(x(k)-x(j))
    Z[range(N), range(N)] = 0.0  # with zeros on the diagonal.

    # set up differentiation matrix on [-1, 1]
    D = np.eye(N)

    D = Z * (C * np.tile(np.diag(D), (N, 1)).T - D)  # off-diagonals
    D[range(N), range(N)] = -np.sum(D, axis=1)  # negative sum trick

    x.setflags(write=False)
    D.setflags(write=False)

    return x, D


def lobatto_matrices(x_span: Tuple[float, float], N: int):
    """
    Compute the Chebyshev spectral collocation points (corresponding to the extremal points)
    and the first order spectral differentiation matrix, rescaled to the interval x_span.

    Note the returned grid is in *descending* order: x[0] is the upper endpoint of x_span and x[-1]
    is the lower endpoint. AdaptiveLevin's endpoint extraction depends on this convention.

    The end nodes are the endpoints exactly: x[0] == b and x[-1] == a, bit for bit (since
    prompts/levin-phase-floor/06e-exact-end-nodes.md). The affine map
    fl((a + b)/2 + fl((b - a)/2 * x_base)) does not give them, although x_base[0] = 1 and
    x_base[-1] = -1 exactly: the rounding of the midpoint, of the half-width and of their sum leaves
    an end node one ulp off its endpoint in about a third of spans
    ([06c-chebyshev-end-nodes-miss-the-span]). A Levin solve then integrates a shifted interval, an
    error of about |f| ulp(x) that is no round-off floor's, and a parent's ends and its halves' fail
    to tile, so the step-(4) residual sees that offset at every depth and AdaptiveLevin's driver
    chased it to depth_max. So the two end nodes are set after the map. The interior nodes and D are
    the map's, unchanged. Since AdaptiveLevin's driver hands both halves of a bisected region the
    same float midpoint, a region and its halves tile exactly.
    :param x_span:
    :param N:
    :return:
    """
    x_base, D_base = lobatto_base(N)

    # rescale for the arbitrary interval. Both operations below form new arrays, so the cached
    # read-only base matrices are left untouched.
    a, b = x_span
    x = (a + b) / 2.0 + (b - a) / 2.0 * x_base
    D = 2.0 * D_base / (b - a)

    # the end nodes are the endpoints exactly (see above): x is a new array, so this cannot touch
    # the cached base.
    x[0] = b
    x[-1] = a

    return x, D


@lru_cache(maxsize=32)
def cc_weights_base(N: int):
    """
    Clenshaw-Curtis quadrature weights for the extremal Chebyshev grid returned by
    lobatto_base(N) -- i.e. for the nodes x_k = cos(k*pi/(N-1)), k = 0, ..., N-1 on
    [-1, 1], in that order (x_0 = +1, x_{N-1} = -1). This is the standard closed-form
    construction (Waldvogel, "Fast construction of the Fejer and Clenshaw-Curtis
    quadrature rules", BIT 46 (2006) 195-202; equivalent to the "clencurt" algorithm of
    Trefethen, Spectral Methods in MATLAB, ch. 12), specialised to real weights via the
    cosine-sum form rather than the FFT, since N here is at most a few dozen.

    Verified in AdaptiveLevin/tests/test_levin_quadrature.py by exact integration of
    polynomials of degree < N and against a known transcendental integral -- see
    prompt 03's log (prompts/levin-refactor/logs/03-total-variation-gate.md) for the
    numbers.

    Cached like lobatto_base(), for the same reason: AdaptiveLevin's driver evaluates many
    fallback regions at the same order. The returned array is read-only and shared
    between callers; form new arrays from it rather than mutating in place.

    :param N: number of points (N >= 2).
    """
    n = N - 1  # number of intervals

    theta = np.pi * np.arange(N) / n

    w = np.zeros(N)
    if n % 2 == 0:
        w[0] = 1.0 / (n * n - 1)
    else:
        w[0] = 1.0 / (n * n)
    w[-1] = w[0]

    if n > 1:
        ii = np.arange(1, n)
        v = np.ones(n - 1)
        if n % 2 == 0:
            for k in range(1, n // 2):
                v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k * k - 1)
            v -= np.cos(n * theta[ii]) / (n * n - 1)
        else:
            for k in range(1, (n - 1) // 2 + 1):
                v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k * k - 1)
        w[ii] = 2.0 * v / n

    w.setflags(write=False)
    return w


def cc_weights(x_span: Tuple[float, float], N: int):
    """
    Clenshaw-Curtis weights for lobatto_matrices(x_span, N)'s grid, i.e. cc_weights_base(N)
    rescaled from [-1, 1] to x_span. Cheap (one array multiply of a cached base array), so not
    itself cached.
    """
    a, b = x_span
    return cc_weights_base(N) * (np.fabs(b - a) / 2.0)


def chebyshev_coefficients(values) -> np.ndarray:
    """
    The Chebyshev coefficients c_0 .. c_n of the degree-n interpolant through ``values`` on the
    n + 1 descending Lobatto nodes x_j = cos(pi j / n) (value 0 at x = +1), so that the interpolant
    is sum_k c_k T_k(x). By the FFT of the even extension, as `handover` prompt 16's
    ``s04_Kc.cheb_coeffs`` computed it (moved here unchanged); numpy's ``chebinterpolate`` is not
    used, so that the interpolant passes through these values exactly.
    """
    n = len(values) - 1
    v = np.asarray(values, dtype=float)
    ext = np.concatenate([v, v[-2:0:-1]])
    F = np.real(np.fft.fft(ext)) / n
    a = F[: n + 1].copy()
    a[0] /= 2.0
    a[n] /= 2.0
    return a


def chebyshev_interpolant(values, t_a: float, t_b: float) -> npcheb.Chebyshev:
    """
    The interpolant through ``values`` on the Lobatto nodes of [t_a, t_b], as a numpy
    ``Chebyshev`` with ``domain=[t_a, t_b]``. The nodes are taken in descending order, value 0 at
    t_b and the last at t_a, as ``lobatto_matrices((t_a, t_b), len(values))`` returns them; numpy
    maps t_b to +1 and t_a to -1. Call it to evaluate; ``.deriv()`` differentiates it and
    ``.integ(lbnd=t_a)`` is its antiderivative vanishing at t_a.
    """
    return npcheb.Chebyshev(chebyshev_coefficients(values), domain=[t_a, t_b])
