"""
``crossover_z`` pinned bit for bit on hand-built ``GkSource``s (handover prompt 27, Part B, §8.2
item 7).

Prompt 27 deletes the second value of ``GkSourcePolicy``'s vocabulary and every branch of ``_classify_crossover`` for a value
other than ``"maximize-WKB"`` (``[03-gksource-policy-accepts-a-value-that-raises]``,
``[03-quadsource-policy-vocabulary-differs]``). What ``"maximize-WKB"`` computes must not change by a
bit: the crossover is ``QuadSourceIntegral``'s partition edge for ``G``. These are the ``GkSource``s
of ``docs/handover/g-policy/scripts/q3_routes.py`` §2 whose route returns a crossover, with the
values that script recorded at ``e59d650ef`` (``docs/handover/g-policy/out/q3_routes.txt``). This
test was written, and seen to pass, before the production change.

Each ``GkSource`` is assembled by the production ``assemble_GkSource_values`` (its undecorated
function; no Ray) from a coverage pattern, lowest node first: ``n`` numeric only, ``w`` WKB only,
``b`` both. The classifier reads only that coverage and the redshifts, so the stand-in values carry
placeholders. The redshifts are literals, not ``numpy.logspace`` output, so that the pins do not
depend on a library's rounding.
"""

import contextlib
import importlib
import io
import unittest
from math import sin
from types import SimpleNamespace

from ComputeTargets.GkNumericIntegration import GkNumericValue
from ComputeTargets.GkSource import GkSource, assemble_GkSource_values
from ComputeTargets.GkWKBIntegration import GkWKBValue
from ComputeTargets.tests.convergence_reference import UNITS, _Proxy, _Wavenumber
from CosmologyConcepts import redshift, redshift_array
from MetadataConcepts import GkSourcePolicy

_policy_data = importlib.import_module("ComputeTargets.GkSourcePolicyData")

# 41 nodes at ten per decade from 1e5 would reach 1e15; the first 30 are enough here. The clearance
# bands are fractions of log(1+z), so this spacing (0.576 in log z) reaches the "good" band
WIDE = [
    100000.0,
    177827.94100389228,
    316227.7660168379,
    562341.3251903491,
    1000000.0,
    1778279.410038923,
    3162277.6601683795,
    5623413.251903491,
    10000000.0,
    17782794.100389227,
    31622776.60168379,
    56234132.51903491,
    100000000.0,
    177827941.00389227,
    316227766.01683795,
    562341325.1903491,
    1000000000.0,
    1778279410.0389228,
    3162277660.1683793,
    5623413251.903491,
    10000000000.0,
    17782794100.38923,
    31622776601.683792,
    56234132519.034904,
    100000000000.0,
    177827941003.89227,
    316227766016.83795,
    562341325190.3491,
    1000000000000.0,
    1778279410038.9229,
]

# a narrow overlap near 4e10, whose interior clearances are all below 0.01 (band 9, the kind of
# A3 v2's one "minimal" row)
NARROW = [
    39000000000.0,
    39382655084.18147,
    39769064653.32333,
    40159265545.18849,
    40553294958.979744,
    40951190458.8865,
    41352989977.66553,
    41758731820.25693,
    42168454667.43618,
    42582197579.50205,
    43000000000.0,
]

FIRST_STORE_ID = 100


def _k_exit():
    # far above every node, so that assemble_GkSource_values's z_e3 / z_e4 warnings do not fire
    return SimpleNamespace(
        k=_Wavenumber(1.0, 1, UNITS),
        store_id=1,
        z_exit=1e30,
        z_exit_subh_e3=1e29,
        z_exit_subh_e4=1e28,
        z_exit_subh_e6=1e27,
    )


def build_source(z_values, pattern) -> GkSource:
    assert len(z_values) == len(pattern)
    zs = [
        redshift(store_id=FIRST_STORE_ID + i, z=float(z))
        for i, z in enumerate(z_values)
    ]
    z_sample = redshift_array(z_array=zs)
    numeric_data, WKB_data = {}, {}
    for z, c in zip(zs, pattern):
        if c in "nb":
            v = GkNumericValue(
                None, zs[0], 0.1, 0.2, analytic_G_rad=0.0, analytic_Gprime_rad=0.0
            )
            v._parent_serial = 1000 + z.store_id
            numeric_data[z.store_id] = v
        if c in "wb":
            v = GkWKBValue(
                None,
                zs[0],
                H_ratio=1.0,
                theta_mod_2pi=1.0,
                theta_div_2pi=0,
                G_WKB=sin(1.0),
                sin_coeff=1.0,
                cos_coeff=0.0,
                analytic_G_rad=0.0,
                analytic_Gprime_rad=0.0,
                theta_residual=0.0,
                amplitude=1.0,
                omega=1.0,
                piece_index=0,
            )
            v._parent_serial = 2000 + z.store_id
            WKB_data[z.store_id] = v
    with contextlib.redirect_stdout(io.StringIO()):
        payload = assemble_GkSource_values._function(
            _k_exit(), zs[0], z_sample, numeric_data, WKB_data
        )
    payload["store_id"] = 1
    payload["metadata"] = {}
    return GkSource(
        payload,
        model=_Proxy(None, UNITS),
        k=_k_exit(),
        z_response=zs[0],
        z_sample=z_sample,
        parents=payload["parents"],
    )


# (name, grid, pattern, type, quality, crossover_z as float.hex, the crossover node's store id)
PINNED = [
    (
        "R4a disjoint regions",
        WIDE[:12],
        "wwwwwwnnnnnn",
        "mixed",
        "incomplete",
        (3162277.6601683795).hex(),
        106,
    ),
    (
        "R4b one shared node",
        WIDE[:11],
        "wwwwwbnnnnn",
        "mixed",
        "incomplete",
        (1778279.410038923).hex(),
        105,
    ),
    (
        "R5 the minimal fallback",
        WIDE[:11],
        "wwwwwbbnnnn",
        "mixed",
        "minimal",
        (3162277.6601683795).hex(),
        106,
    ),
    (
        "R6 band 9, three candidates",
        NARROW,
        "wwwbbbbbnnn",
        "mixed",
        "minimal",
        (41352989977.66553).hex(),
        106,
    ),
    (
        "R7 band 0, fifteen candidates",
        WIDE[:30],
        "w" * 5 + "b" * 20 + "n" * 5,
        "mixed",
        "complete",
        (17782794100.38923).hex(),
        121,
    ),
    (
        "R10 a WKB island above a hole",
        WIDE[:16],
        "wwwwwbbbbnbbbbnn",
        "mixed",
        "acceptable",
        (3162277.6601683795).hex(),
        106,
    ),
]


class TestCrossoverIsPinned(unittest.TestCase):
    def setUp(self):
        self.policy = GkSourcePolicy(
            store_id=1, label="pinned", numeric_policy="maximize-WKB"
        )

    def test_every_pinned_crossover_is_unchanged_by_a_bit(self):
        for name, grid, pattern, type_, quality, cross_hex, node_id in PINNED:
            with self.subTest(name):
                source = build_source(grid, pattern)
                result = _policy_data._classify_crossover(source, self.policy)
                self.assertEqual(result["type"], type_)
                self.assertEqual(result["quality"], quality)
                self.assertEqual(result["crossover_z"].hex(), cross_hex)
                # the float is the node's own z, recovered exactly
                self.assertEqual(
                    [
                        z.store_id
                        for z in source.z_sample
                        if z.z == result["crossover_z"]
                    ],
                    [node_id],
                )

    def test_a_row_with_many_candidates_takes_the_highest(self):
        """R7's band 0 holds fifteen nodes; ``maximize-WKB`` takes the highest, not the lowest
        (``WIDE[7]``, node 107), which is what the deleted lowest-candidate branch would have
        returned."""
        source = build_source(WIDE[:30], "w" * 5 + "b" * 20 + "n" * 5)
        result = _policy_data._classify_crossover(source, self.policy)
        self.assertNotEqual(result["crossover_z"], WIDE[7])
        self.assertEqual(result["crossover_z"], WIDE[21])


if __name__ == "__main__":
    unittest.main()
