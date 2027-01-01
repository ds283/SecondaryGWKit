"""
prompts/levin-phase-floor/08-trust-blind-spot-and-g3-fact-finding.md section 3 test (e): the knots
QuadSourceIntegral supplies to adaptive_levin_sincos (section 1.2) equal, value for value, the lists 08's readers
read from a call's integrand closures, the lists Part A'' measured the fix (VKDH5) with:
  * a phase-group call (phase_group_Levin_integral): the interior edges of tools.filon_reference.production_edges;
  * a three-Bessel call (_three_bessel_Levin): Part A''s extended reader, call_knots_add of
    docs/levin-phase-floor/08/measurement-add/scripts/knots_add.py (loaded from that record by path, its SHA-256
    checked), on the calls whose amplitude is f[0] (J) and those whose f[0] is the constant 0 and whose amplitude
    is f[1] (Y);
and an analytic call whose span reaches no near region gets an empty list, not None.

adaptive_levin_sincos is replaced, in QuadSourceIntegral's namespace, by a recorder that keeps each call's span,
integrand, phase and keywords and returns a stand-in result: nothing is integrated.

The group call is test_quadsource_integral.py's realistic Case (G's phase a PrimitivePhase on a TablePrimitive, each
T a TkSourceFunctions on a table cs_tau), with two of its stand-ins made production's shape so that every kind of
knot production_edges reads is present: G's sine amplitude, a bound method there, is replaced by a ZSplineWrapper
of a spline through its samples (as GkSourcePolicyData builds it), and each T's friction primitive, closed-form
there, by a TablePrimitive on a CumulativeTable with declared breaks (as BackgroundModel builds it), one break within
1e-9 of a node so that the merge is exercised. The three-Bessel calls use bessel_phase's own objects.

No Ray and no datastore.
"""

import hashlib
import importlib
import importlib.util
import unittest
from math import log, sqrt
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.interpolate import make_interp_spline

from ComputeTargets.BackgroundModel import TablePrimitive
from ComputeTargets.cumulative_table import CumulativeTable
from ComputeTargets.spline_wrappers import ZSplineWrapper
from ComputeTargets.tests.test_quadsource_integral import SHAPES, Case, FakeZ
from LiouvilleGreen.bessel_phase import bessel_phase
from tools.filon_reference import production_edges

QSI = importlib.import_module("ComputeTargets.QuadSourceIntegral")
CWI = importlib.import_module("ComputeTargets.ConstantWSourceIntegral")

_REPO = Path(__file__).resolve().parents[2]
READER_PATH = _REPO / "docs/levin-phase-floor/08/measurement-add/scripts/knots_add.py"
READER_SHA256 = "b4c346d626602471eea99d11b21ecec3f133f1568beeba7fb0a2025ba3606a04"


def load_extended_reader():
    """Part A''s knots_add.py, from its record, its SHA-256 checked."""
    digest = hashlib.sha256(READER_PATH.read_bytes()).hexdigest()
    if digest != READER_SHA256:
        raise AssertionError(f"{READER_PATH} has SHA-256 {digest}, not the record's")
    spec = importlib.util.spec_from_file_location("knots_add_08", READER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stand_in_result():
    return {
        "value": 0.0,
        "abserr": 0.0,
        "converged": True,
        "phase_limited": False,
        "num_regions": 1,
        "num_simple_regions": 0,
        "evaluations": 0,
        "elapsed": 0.0,
        "regions": [],
        "stationary_points": [],
        "num_window_pieces": 0,
        "num_guarded_regions": 0,
        "num_guard_at_depth_max": 0,
    }


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, x_span, f, theta, **kwargs):
        self.calls.append(
            {
                "x_span": x_span,
                "f": f,
                "theta": theta,
                "kw": kwargs,
                "label": kwargs.get("notify_label"),
            }
        )
        return stand_in_result()


def hexes(values):
    return [float(v).hex() for v in values]


def interior(edges, x_span):
    lo, hi = min(x_span), max(x_span)
    return [e for e in edges if lo < e < hi]


def friction_table(z_top, z_bottom):
    """A TablePrimitive on a CumulativeTable over [z_bottom, z_top], with declared breaks, one within 1e-9 of a node."""
    z_nodes = np.geomspace(1.0 + z_top, 1.0 + z_bottom, 40) - 1.0
    u = np.log1p(z_nodes)
    breaks = [float(u[7]) + 4.0e-10, float(0.5 * (u[20] + u[21])) + 1.0e-3]
    table = CumulativeTable(
        z_nodes, lambda z: 1.5 / (1.0 + z), 4, break_points=breaks, label="friction F"
    )
    return TablePrimitive(table, "friction F")


class TestGroupCallKnots(unittest.TestCase):
    def test_e1_group_calls(self):
        """
        Every group call of every Levin sub-interval of the realistic Case (regimes (F, F, T), (T, F, T) and (T, T, T))
        is given the interior edges production_edges reads from its integrand, value for value, and a non-empty list.
        """
        case = Case(0.0, SHAPES[0], 100.0, exact=False)
        partition = case.partition()
        G = case.GkPolicy.functions
        # the range G's amplitude has data on: a mixed policy declares the whole span, and
        # production's rows (handover prompt 25) are splined only over their sources
        z_max, z_min = case.gk.WKB_region
        u = np.linspace(log(1.0 + z_min), log(1.0 + z_max), 60)
        samples = [G.sin_amplitude(v, z_is_log=True) for v in u]
        G = G._replace(
            sin_amplitude=ZSplineWrapper(
                make_interp_spline(u, samples),
                "sin amplitude",
                z_max,
                z_min,
                log_z=True,
            )
        )
        recorder = Recorder()
        levin_items = [
            item for item in partition["subintervals"] if item["method"] != "quad"
        ]
        self.assertEqual(
            {tuple(item["regime"]) for item in levin_items},
            {(False, False, True), (True, False, True), (True, True, True)},
        )
        Tq, Tr = levin_items[0]["Tq"], levin_items[0]["Tr"]
        z_top = max(item["z_max"] for item in levin_items)
        with mock.patch.object(
            QSI, "adaptive_levin_sincos", recorder
        ), mock.patch.object(
            Tq, "_friction_F", friction_table(z_top, case.z_resp)
        ), mock.patch.object(
            Tr, "_friction_F", friction_table(z_top, case.z_resp)
        ):
            for item in levin_items:
                self.assertIs(item["Tq"], Tq)
                self.assertIs(item["Tr"], Tr)
                QSI.phase_group_Levin_integral(
                    case.model,
                    case.k.k,
                    case.q.k,
                    case.r.k,
                    item["regime"],
                    G,
                    Tq,
                    Tr,
                    FakeZ(case.z_resp),
                    max_z=item["z_max"],
                    min_z=item["z_min"],
                    atol=1e-25,
                    rtol=1e-10,
                )
            self.assertGreater(len(recorder.calls), 3)
            for call in recorder.calls:
                with self.subTest(label=call["label"]):
                    knots = call["kw"].get("knots")
                    self.assertIsNotNone(knots)
                    edges, _ = production_edges(call)
                    readers = interior(edges, call["x_span"])
                    self.assertGreater(len(readers), 0)
                    self.assertEqual(hexes(knots), hexes(readers))
        print(
            "\n[(e) group calls] "
            + "; ".join(f"{len(c['kw']['knots'])} knots" for c in recorder.calls)
        )


class TestThreeBesselKnots(unittest.TestCase):
    """
    The three-Bessel calls of _three_bessel_Levin at b = 0 (c_s^2 = 1/3), k = 2, q = 1, r = 1.5: G at order 1/2
    (closed form, no near region, x_star 1e-5) and T at order 5/2 (a near region below x_star = 64.5), so the
    knots are T's, read through the Levin amplitude whichever component carries it.
    """

    @classmethod
    def setUpClass(cls):
        cls.reader = load_extended_reader()
        cls.b = 0.0
        cls.cs = sqrt((1.0 - cls.b) / (1.0 + cls.b) / 3.0)
        cls.k, cls.q, cls.r = (FakeK(2.0), FakeK(1.0), FakeK(1.5))
        cls.Gk = bessel_phase(0.5 + cls.b, 2000.0)
        cls.Tk = bessel_phase(2.5 + cls.b, 2000.0)
        cls.x_cut = max(cls.Gk["min_x"], cls.Tk["min_x"], 0.5)

    def run_levin(self, min_eta, max_eta):
        recorder = Recorder()
        with mock.patch.object(CWI, "adaptive_levin_sincos", recorder):
            CWI._three_bessel_Levin(
                self.k,
                self.q,
                self.r,
                min_eta=min_eta,
                max_eta=max_eta,
                b=self.b,
                phase_data_Gk=self.Gk,
                phase_data_Tk=self.Tk,
                x_cut=self.x_cut,
                atol=1e-20,
                rtol=1e-8,
            )
        self.assertEqual(len(recorder.calls), 8)
        return recorder.calls

    def reader_list(self, call):
        lo, hi = min(call["x_span"]), max(call["x_span"])
        edges, _, _, components = self.reader.call_knots_add(call, lo, hi)
        self.assertIsNotNone(edges)
        return [e for e in edges if lo < e < hi], components

    def test_e2_cosine_and_sine_components(self):
        """
        Over a span that reaches T's near region and its crossover: the J calls (amplitude in f[0]) and the Y calls
        (f[0] the constant 0, amplitude in f[1]) are each given the extended reader's list, value for value.
        """
        min_eta = self.x_cut / min(self.k.k, self.q.k, self.r.k) / self.cs
        calls = self.run_levin(min_eta, 200.0)
        seen = set()
        for call in calls:
            label = call["label"]
            with self.subTest(label=label):
                knots = call["kw"].get("knots")
                self.assertIsNotNone(knots)
                readers, components = self.reader_list(call)
                read = {c["component"]: c["how"] for c in components}
                if label.startswith("analytic J"):
                    self.assertEqual(read[0], "direct")
                    self.assertEqual(read[1], "no closure (constant component)")
                else:
                    self.assertEqual(read[0], "no closure (constant component)")
                    self.assertEqual(read[1], "via Levin_f")
                self.assertGreaterEqual(len(readers), 5)
                self.assertEqual(hexes(knots), hexes(readers))
                seen.add(label[len("analytic ")])
        self.assertEqual(seen, {"J", "Y"})
        print(
            f"\n[(e) three-Bessel] {len(calls[0]['kw']['knots'])} knots on each of 8 calls"
        )

    def test_e3_span_reaching_no_near_region(self):
        """A span above every object's near region: each call is given an empty list, not None, as the reader's."""
        x_star = self.Tk["phase"].x_star
        min_eta = 1.05 * x_star / (min(self.q.k, self.r.k) * self.cs)
        calls = self.run_levin(min_eta, 2.0 * min_eta)
        for call in calls:
            with self.subTest(label=call["label"]):
                knots = call["kw"].get("knots")
                self.assertIsNotNone(knots)
                self.assertEqual(knots, [])
                readers, _ = self.reader_list(call)
                self.assertEqual(readers, [])


class FakeK:
    """wavenumber as _three_bessel_Levin reads it: .k."""

    def __init__(self, k):
        self.k = k


if __name__ == "__main__":
    unittest.main()
