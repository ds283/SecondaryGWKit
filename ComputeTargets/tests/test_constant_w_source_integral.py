"""
The constant-w source integral as an object: prompts/constant-w-integral prompt 01, T1 and T3.

  * ``TestSameValueAsTheOldColumn`` (T1) -- the object's value, abserr and converged are, bit for
    bit, the ``analytic_rad`` and ``metadata["analytic"]`` of a ``QuadSourceIntegral``, which are
    computed by the same function until that campaign's prompt 02 removes the column.
  * ``TestAgainstDomenech`` (T3) -- the value is Domenech's formula at finite conformal time. His
    kernel is transcribed from his papers in ``domenech.py`` and integrated there by scipy's quad,
    with no code in common with ``analytic_integral`` but scipy's Bessel functions at small argument.
  * ``TestCompute`` -- what ``compute()`` refuses.

Nine cases at b = 0 and nine at b = 0.2. No Ray: the task's own function is called in its place.
"""

import importlib
import unittest
from types import SimpleNamespace
from unittest import mock

from ComputeTargets import ConstantWSourceIntegral
from ComputeTargets.tests.domenech import total_from_I_rev
from ComputeTargets.tests.test_quadsource_integral import (
    B_VALUES,
    SHAPES,
    X_RESP_VALUES,
    Case,
    FakeZ,
)
from LiouvilleGreen.bessel_phase import bessel_phase

cwi_module = importlib.import_module("ComputeTargets.ConstantWSourceIntegral")

B_RADIATION, B_OTHER = B_VALUES

CASES = [(shape, x_resp) for shape in SHAPES for x_resp in X_RESP_VALUES]


class _Proxy:
    def __init__(self, obj):
        self._obj = obj

    def get(self):
        return self._obj


def make_object(case: Case, atol: float, rtol: float) -> ConstantWSourceIntegral:
    return ConstantWSourceIntegral(
        None,
        model=_Proxy(case.model),
        b=case.b,
        k=case.k.k,
        q=case.q.k,
        r=case.r.k,
        z_response=FakeZ(case.z_resp),
        z_source_max=FakeZ(case.z_source_max),
        atol=SimpleNamespace(tol=atol),
        rtol=SimpleNamespace(tol=rtol),
    )


def compute_and_store(obj: ConstantWSourceIntegral, b, Bessel_0pt5, Bessel_2pt5):
    """compute() and store() as RayWorkPool calls them, with the task run here and not by Ray."""
    task = cwi_module.compute_constant_w_source_integral._function
    with mock.patch.object(
        cwi_module, "compute_constant_w_source_integral", SimpleNamespace(remote=task)
    ), mock.patch.object(
        cwi_module,
        "ray",
        SimpleNamespace(wait=lambda refs, timeout: (refs, []), get=lambda ref: ref),
    ):
        obj.compute(
            {
                "b": b,
                "Bessel_0pt5": _Proxy(Bessel_0pt5),
                "Bessel_2pt5": _Proxy(Bessel_2pt5),
            },
            label="a label",
        )
        assert obj.store()
    return obj


class TestSameValueAsTheOldColumn(unittest.TestCase):
    """T1."""

    def test_bit_for_bit_in_radiation(self):
        self.check(B_RADIATION)

    def test_bit_for_bit_at_another_w(self):
        self.check(B_OTHER)

    def check(self, b):
        atol, rtol = 1e-25, 1e-8
        identical = 0
        for shape, x_resp in CASES:
            with self.subTest(b=b, shape=shape.name, x_resp=x_resp):
                case = Case(b, shape, x_resp, exact=True)
                old = case.run(atol=atol, rtol=rtol)
                new = compute_and_store(
                    make_object(case, atol, rtol), b, *case.bessel_phase_data()
                )
                analytic = old["metadata"]["analytic"]
                self.assertEqual(new.value.hex(), old["analytic_rad"].hex())
                self.assertEqual(new.abserr.hex(), analytic["abserr"].hex())
                self.assertIs(new.converged, analytic["converged"])
                self.assertEqual(new.eta_source_max, old["eta_source_max"])
                self.assertEqual(new.eta_response, old["eta_response"])
                self.assertEqual(new.label, "a label")
                identical += 1
        print(f"\n[T1] {identical} of {len(CASES)} cases are bit-identical at b={b:g}")


class TestAgainstDomenech(unittest.TestCase):
    """T3."""

    TOLERANCE = 1e-11

    def test_the_value_is_his_formula_in_radiation(self):
        self.check(B_RADIATION)

    def test_the_value_is_his_formula_at_another_w(self):
        self.check(B_OTHER)

    def check(self, b):
        worst = 0.0
        for shape, x_resp in CASES:
            with self.subTest(b=b, shape=shape.name, x_resp=x_resp):
                case = Case(b, shape, x_resp, exact=True)
                tau = case.model.functions.tau
                # phases at the accuracy main.py builds them to
                x_max = 1.1 * max(shape.k, shape.q, shape.r) * tau(case.z_resp)
                B05, B25 = (
                    bessel_phase(nu + b, x_max, phase_atol=1e-12, amplitude_rtol=1e-12)
                    for nu in (0.5, 2.5)
                )
                ours = compute_and_store(make_object(case, 1e-45, 1e-12), b, B05, B25)
                his = total_from_I_rev(
                    shape.k,
                    shape.q,
                    shape.r,
                    tau(case.z_resp),
                    tau(case.z_source_max),
                    b,
                )
                difference = abs(ours.value - his["total"])
                relative = difference / abs(his["total"])
                worst = max(worst, relative)
                self.assertLess(relative, self.TOLERANCE)
                self.assertLessEqual(difference, ours.abserr + his["total_error"])
        print(
            f"\n[T3] largest relative difference from Domenech: {worst:.2e} at b={b:g}"
        )


class TestCompute(unittest.TestCase):
    """compute() and the task refuse a b that is not the object's own."""

    def setUp(self):
        self.case = Case(0.2, SHAPES[0], 30, exact=True)

    def test_another_b_in_the_payload_raises(self):
        obj = make_object(self.case, 1e-25, 1e-8)
        with self.assertRaisesRegex(RuntimeError, "keyed on b=0.2"):
            compute_and_store(obj, 0.0, *self.case.bessel_phase_data())

    def test_bessel_phases_built_at_another_b_raise(self):
        obj = make_object(self.case, 1e-25, 1e-8)
        other = Case(0.0, SHAPES[0], 30, exact=True)
        with self.assertRaisesRegex(RuntimeError, "Bessel_0pt5"):
            compute_and_store(obj, 0.2, *other.bessel_phase_data())

    def test_a_missing_bessel_phase_is_named(self):
        obj = make_object(self.case, 1e-25, 1e-8)
        with self.assertRaisesRegex(RuntimeError, "Bessel_2pt5"):
            obj.compute({"b": 0.2, "Bessel_0pt5": None})

    def test_no_value_before_it_is_computed(self):
        obj = make_object(self.case, 1e-25, 1e-8)
        self.assertFalse(obj.available)
        with self.assertRaises(RuntimeError):
            obj.value


if __name__ == "__main__":
    unittest.main()
