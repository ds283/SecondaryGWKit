"""
``main.py``'s ConstantWSourceIntegral stage: prompts/constant-w-integral prompt 01, T5 and T6, and
prompt 02, R4.

``main.py`` cannot be imported. Its two stages are read from its source with ``ast`` and run with
stand-ins for the pool and the work pool, so what is compared is the work each would do.

  * ``TestTheWorkItems`` (T5) -- the stage has the source-integral stage's work items, and they are
    the triples that close a triangle, at every response redshift.
  * ``TestTheFlag`` (T6) -- without the flag nothing of the class is looked up.
  * ``TestTheBatch`` -- what is stored is not computed again, and both lookups name one key.
  * ``TestTheBesselPhases`` (R4) -- the stage builds the Bessel phases, at its own b, and nothing else
    in ``main.py`` does.

No Ray, no store.
"""

import argparse
import ast
import io
import itertools
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from types import SimpleNamespace

from ComputeTargets.tests.test_main_plumbing import MAIN_PY, load_main_py_functions
from config.defaults import DEFAULT_CONSTANT_W_B, DEFAULT_FLOAT_PRECISION
from CosmologyConcepts import redshift, wavenumber
from Units import Mpc_units
from utilities import format_time, grouper

CLASS = "ConstantWSourceIntegral"
UNITS = Mpc_units()


def _exit_time(serial, k):
    return SimpleNamespace(
        store_id=100 + serial,
        k=wavenumber(store_id=serial, k_inv_Mpc=k, units=UNITS),
    )


class _ExitTimes(list):
    """wavenumber_exit_time_array: the exit times in ascending order, and the largest."""

    @property
    def max(self):
        return self[-1]


SOURCE_K = _ExitTimes(_exit_time(n, k) for n, k in ((1, 1.0), (2, 2.0), (3, 5.0)))
RESPONSE_K = [_exit_time(n, k) for n, k in ((4, 0.5), (5, 3.0), (6, 40.0))]
Z_RESPONSE = [redshift(store_id=n, z=z) for n, z in ((1, 10.0), (2, 100.0))]


def _run_pipeline():
    (node,) = [
        n
        for n in ast.parse(MAIN_PY.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "run_pipeline"
    ]
    return node


def _stage(flag):
    """The ``if args.<flag>:`` statement of run_pipeline."""
    (node,) = [
        n
        for n in _run_pipeline().body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Attribute)
        and n.test.attr == flag
    ]
    return node


def _pipeline_function(name):
    (node,) = [
        n
        for n in _run_pipeline().body
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    return node


def _default_args():
    """main.py's own argument parser, rebuilt from its add_argument calls, on an empty command line."""
    parser = argparse.ArgumentParser()
    wanted = ("--quad-source-integral-queue", "--constant-w-integral-queue")
    for node in ast.walk(ast.parse(MAIN_PY.read_text())):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args[0].value in wanted
        ):
            code = compile(ast.Expression(node), str(MAIN_PY), "eval")
            eval(code, {"parser": parser, "argparse": argparse})
    args = parser.parse_args([])
    args.job_name = "job"
    return args


class _WorkPool:
    """RayWorkPool: keeps what it was given, and run() calls the task builder on each item."""

    made = []

    def __init__(self, pool, items, task_builder, **kwargs):
        self.items, self.task_builder = list(items), task_builder
        self.title = kwargs.get("title")
        _WorkPool.made.append(self)

    def run(self):
        self.results = [self.task_builder(item) for item in self.items]


class _Pool:
    """ShardedPool: records each lookup. The keys in ``stored`` are found."""

    def __init__(self, stored=()):
        self.stored = set(stored)
        self.calls = []

    @staticmethod
    def key(payload):
        return tuple(payload[n].store_id for n in ("z_response", "k", "q", "r"))

    def object_get(self, cls_name, **payload):
        self.calls.append(("object_get", cls_name, payload))
        return SimpleNamespace(available=self.key(payload) in self.stored)

    def object_get_vectorized(self, cls_name, shard_key, payload_data):
        found = []
        for payload in payload_data:
            payload = {**payload, **shard_key}
            self.calls.append(("vectorized", cls_name, payload))
            found.append(SimpleNamespace(available=self.key(payload) in self.stored))
        return found


ZEND = 0.1


def _tau(z):
    return 1.0 / (1.0 + z)


def run_stage(flag, pool, args, b=DEFAULT_CONSTANT_W_B, built=None):
    """
    Execute the stage under ``if args.<flag>:`` and return the titled work pools it ran. ``b`` stands
    for config.defaults' DEFAULT_CONSTANT_W_B, and ``built`` collects the Bessel phases asked for.
    """
    _WorkPool.made = []
    built = [] if built is None else built

    def bessel_phase(nu, x_max, **accuracy):
        built.append((nu, x_max, accuracy))
        return f"phase {nu:g}"

    namespace = load_main_py_functions(
        ["closes_triangle", "source_integral_work_items"],
        {
            "itertools": itertools,
            "DEFAULT_FLOAT_PRECISION": DEFAULT_FLOAT_PRECISION,
            "args": args,
            "pool": pool,
            "RayWorkPool": _WorkPool,
            "grouper": grouper,
            "MIN_NOTIFY_INTERVAL": 1,
            CLASS: object,
            "z_source_integral_response_sample": Z_RESPONSE,
            "z_source_integral_max_z": redshift(store_id=9, z=1.0e6),
            "source_k_exit_times": SOURCE_K,
            "response_k_exit_times": RESPONSE_K,
            "model_proxy": "the model",
            "model_label": "the label of the model",
            "bg_model": SimpleNamespace(functions=SimpleNamespace(tau=_tau)),
            "zend": ZEND,
            "time": time,
            "format_time": format_time,
            "DEFAULT_CONSTANT_W_B": b,
            "bessel_phase": bessel_phase,
            "BesselPhaseProxy": lambda phase: ("proxy", phase),
            "quad_atol": "the atol",
            "quad_rtol": "the rtol",
            "RunLabelTag": "the run label",
            # the source integral's own stage is run for its work items alone
            "build_QuadSourceIntegral_batch": lambda batch: None,
            "build_QuadSourceIntegral_label": None,
        },
    )
    body = [
        _pipeline_function(f"build_{CLASS}_batch"),
        _pipeline_function(f"build_{CLASS}_label"),
        _stage(flag),
    ]
    code = compile(ast.Module(body=body, type_ignores=[]), str(MAIN_PY), "exec")
    with redirect_stdout(io.StringIO()):
        exec(code, namespace)
    return [queue for queue in _WorkPool.made if queue.title is not None]


def work_items(queues):
    (queue,) = queues
    return [item for batch in queue.items for item in batch if item is not None]


class TestTheWorkItems(unittest.TestCase):
    """T5."""

    def test_they_are_the_source_integral_stages(self):
        args = SimpleNamespace(
            quad_source_integral_queue=True,
            constant_w_integral_queue=True,
            job_name="job",
        )
        source = work_items(run_stage("quad_source_integral_queue", _Pool(), args))
        ours = work_items(run_stage("constant_w_integral_queue", _Pool(), args))
        self.assertEqual(ours, source)

        expected = {
            (z.store_id, k.store_id, q.store_id, r.store_id)
            for z in Z_RESPONSE
            for k in RESPONSE_K
            for i, q in enumerate(SOURCE_K)
            for r in SOURCE_K[i:]
            if abs(q.k.k - r.k.k) <= k.k.k <= q.k.k + r.k.k
        }
        found = [tuple(x.store_id for x in item) for item in ours]
        self.assertEqual(len(found), len(set(found)))
        self.assertEqual(set(found), expected)
        # the filter has something to remove on these wavenumbers, and something to keep
        self.assertGreater(len(expected), 0)
        self.assertLess(
            len(expected), len(Z_RESPONSE) * len(RESPONSE_K) * len(SOURCE_K) * 2
        )


class TestTheFlag(unittest.TestCase):
    """T6."""

    def test_nothing_is_looked_up_without_it(self):
        pool, built = _Pool(), []
        args = _default_args()
        self.assertEqual(
            run_stage("constant_w_integral_queue", pool, args, built=built), []
        )
        self.assertEqual(pool.calls, [])
        self.assertEqual(built, [])
        # main.py's other queues are on by default: the parser above reads real defaults
        self.assertIs(args.quad_source_integral_queue, True)

    def test_every_lookup_of_the_class_is_inside_the_stage(self):
        tree = ast.parse(MAIN_PY.read_text())
        batch = f"build_{CLASS}_batch"

        def lookups(scope):
            return sum(
                isinstance(n, ast.Constant) and n.value == CLASS
                for n in ast.walk(scope)
            )

        # the builder's two, and the stage's own label for its work list
        self.assertEqual(lookups(_pipeline_function(batch)), 2)
        self.assertEqual(lookups(_stage("constant_w_integral_queue")), 1)
        self.assertEqual(lookups(tree), 3)
        # and only the stage names the builder
        uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == batch]
        inside = [
            n
            for n in ast.walk(_stage("constant_w_integral_queue"))
            if isinstance(n, ast.Name) and n.id == batch
        ]
        self.assertEqual((len(uses), len(inside)), (1, 1))


class TestTheBatch(unittest.TestCase):
    ARGS = SimpleNamespace(constant_w_integral_queue=True, job_name="job")

    def test_what_is_stored_is_not_computed_again(self):
        # with nothing stored, every item is asked for and then computed
        pool = _Pool()
        (queue,) = run_stage("constant_w_integral_queue", pool, self.ARGS)
        items = work_items([queue])
        (refs,) = queue.results
        self.assertEqual(len(refs), len(items))
        asked = [p for how, _, p in pool.calls if how == "vectorized"]
        built = [p for how, _, p in pool.calls if how == "object_get"]
        self.assertEqual({name for _, name, _ in pool.calls}, {CLASS})
        # the object to be computed is the one whose absence was found: one key, item by item
        self.assertEqual(asked, built)
        for payload in built:
            self.assertEqual(payload["b"], 0.0)
            self.assertEqual(payload["tags"], ["the run label"])
            # wavenumbers, not exit times
            for name in ("k", "q", "r"):
                self.assertIsInstance(payload[name], wavenumber)

        stored = {_Pool.key(p) for p in built[:3]}
        pool = _Pool(stored)
        (queue,) = run_stage("constant_w_integral_queue", pool, self.ARGS)
        (refs,) = queue.results
        self.assertEqual(len(refs), len(items) - len(stored))
        self.assertEqual(
            refs[0]["compute_payload"],
            {
                "b": 0.0,
                "Bessel_0pt5": ("proxy", "phase 0.5"),
                "Bessel_2pt5": ("proxy", "phase 2.5"),
            },
        )

    def test_the_label_can_be_built(self):
        namespace = {"args": self.ARGS, CLASS: object, "datetime": datetime}
        node = _pipeline_function(f"build_{CLASS}_label")
        exec(
            compile(ast.Module(body=[node], type_ignores=[]), str(MAIN_PY), "exec"),
            namespace,
        )
        obj = SimpleNamespace(
            b=0.0,
            k=RESPONSE_K[0].k,
            q=SOURCE_K[0].k,
            r=SOURCE_K[1].k,
            z_response=Z_RESPONSE[0],
        )
        label = namespace[node.name](obj)
        self.assertTrue(label.startswith(f"job-{CLASS}-b0-k0.5-q1-r2-zresponse10-"))


class TestTheBesselPhases(unittest.TestCase):
    """R4."""

    def test_every_call_is_inside_the_stage(self):
        def calls(scope):
            return [
                n.lineno
                for n in ast.walk(scope)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "bessel_phase"
            ]

        inside = calls(_stage("constant_w_integral_queue"))
        self.assertEqual(len(inside), 2)
        self.assertEqual(sorted(calls(ast.parse(MAIN_PY.read_text()))), sorted(inside))

    def test_the_payload_has_the_phases_built_at_the_stages_b(self):
        args = SimpleNamespace(constant_w_integral_queue=True, job_name="job")
        pool, built = _Pool(), []
        (queue,) = run_stage(
            "constant_w_integral_queue", pool, args, b=0.25, built=built
        )
        (refs,) = queue.results
        self.assertGreater(len(refs), 0)
        for ref in refs:
            self.assertEqual(
                ref["compute_payload"],
                {
                    "b": 0.25,
                    "Bessel_0pt5": ("proxy", "phase 0.75"),
                    "Bessel_2pt5": ("proxy", "phase 2.75"),
                },
            )
        self.assertEqual({payload["b"] for _, _, payload in pool.calls}, {0.25})
        # up to the largest argument any source k reaches, with clearance, at 1e-12
        x_max = 1.075 * (SOURCE_K.max.k.k * _tau(ZEND))
        accuracy = {"phase_atol": 1e-12, "amplitude_rtol": 1e-12}
        self.assertEqual(built, [(0.75, x_max, accuracy), (2.75, x_max, accuracy)])


if __name__ == "__main__":
    unittest.main()
