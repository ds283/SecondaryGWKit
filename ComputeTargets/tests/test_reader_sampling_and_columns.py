"""
Three reader defects closed together on 2026-12-17 (prompts/handover, follow-up commits after
prompt 24).

- ``[10-the-readers-draw-their-work-lists-unseeded]``: every reader drew its k and z subsamples
  with an unseeded ``random.sample``, so no two runs plotted the same sample. Each reader now takes
  ``--seed`` (``extract_common.add_seed_argument``) and draws every subsample from one generator,
  ``extract_common.seeded_sampler(args.seed)``, which prints the seed it used.
- ``[09-extract-gk-data-writes-redshift-objects-into-its-z-response-column]``:
  ``extract_Gk_data.py`` wrote ``value.z``, a ``redshift`` object, into its CSV column
  ``z_response``. It writes ``value.z.z``.
- ``[09-two-readers-plot-the-radiation-form-under-the-w-label]``: ``extract_GkSource_data.py`` and
  ``extract_QuadSourceIntegral_data.py`` drew the radiation form a second time under the label
  "Analytic $G_k$ [$w=w(z)$]". That curve is now drawn from the w(z) series.

The readers start Ray at module scope and cannot be imported, so they are read with ``ast``;
``extract_common`` imports ``ray`` without starting it. No Ray, no datastore.
"""

import ast
import contextlib
import io
import re
import unittest
from pathlib import Path

import ray

from extract_common import seeded_sampler

REPO_ROOT = Path(__file__).resolve().parents[2]

READERS = (
    "extract_Gk_data.py",
    "extract_GkWKB_data.py",
    "extract_GkSource_data.py",
    "extract_QuadSourceIntegral_data.py",
    "extract_tensor_source_data.py",
    "extract_TkWKB_data.py",
)

W_LABEL = "Analytic $G_k$ [$w=w(z)$]"


def tearDownModule():
    if ray.is_initialized():
        raise AssertionError("Ray was initialised by test_reader_sampling_and_columns")


def _tree(name):
    return ast.parse((REPO_ROOT / name).read_text(), filename=name)


def _quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = fn(*args)
    return result, out.getvalue()


class TestSeededSampler(unittest.TestCase):
    def test_one_seed_draws_one_sample(self):
        population = list(range(1000))
        a, _ = _quiet(seeded_sampler, 1234)
        b, _ = _quiet(seeded_sampler, 1234)
        self.assertEqual(
            [a.sample(population, 30), a.sample(population, 7)],
            [b.sample(population, 30), b.sample(population, 7)],
        )

    def test_two_seeds_draw_two_samples(self):
        population = list(range(1000))
        a, _ = _quiet(seeded_sampler, 1)
        b, _ = _quiet(seeded_sampler, 2)
        self.assertNotEqual(a.sample(population, 30), b.sample(population, 30))

    def test_a_drawn_seed_is_printed_and_reproduces_the_sample(self):
        population = list(range(1000))
        drawn, printed = _quiet(seeded_sampler, None)
        seed = int(re.search(r"--seed (\d+)", printed).group(1))
        again, _ = _quiet(seeded_sampler, seed)
        self.assertEqual(drawn.sample(population, 30), again.sample(population, 30))

    def test_a_given_seed_is_printed(self):
        _, printed = _quiet(seeded_sampler, 99)
        self.assertIn("99", printed)


class TestEveryReaderDrawsFromTheSeededGenerator(unittest.TestCase):
    def test_no_reader_imports_random(self):
        for name in READERS:
            with self.subTest(reader=name):
                for node in ast.walk(_tree(name)):
                    if isinstance(node, ast.ImportFrom):
                        self.assertNotEqual(node.module, "random")
                    if isinstance(node, ast.Import):
                        self.assertNotIn("random", [a.name for a in node.names])

    def test_each_reader_adds_seed_and_binds_sample_to_the_seeded_generator(self):
        for name in READERS:
            with self.subTest(reader=name):
                tree = _tree(name)
                calls = {
                    node.func.id
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                }
                self.assertIn("add_seed_argument", calls)
                bindings = [
                    ast.unparse(node.value)
                    for node in tree.body
                    if isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "sample"
                ]
                self.assertEqual(bindings, ["seeded_sampler(args.seed).sample"])

    def test_each_reader_draws_at_least_once(self):
        # a reader that drew nothing would pass the two tests above vacuously
        for name in READERS:
            with self.subTest(reader=name):
                draws = [
                    node
                    for node in ast.walk(_tree(name))
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "sample"
                ]
                self.assertGreater(len(draws), 0)


class TestTheGkReaderWritesFloatRedshifts(unittest.TestCase):
    def test_z_response_column_reads_the_float(self):
        tree = _tree("extract_Gk_data.py")
        values = [
            ast.unparse(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "z_response_column"
        ]
        self.assertEqual(values, ["[value.z.z for value in values]"])


class TestTheWLabelDrawsTheWSeries(unittest.TestCase):
    def test_the_w_label_is_on_the_w_series_and_nowhere_else(self):
        for name in ("extract_GkSource_data.py", "extract_QuadSourceIntegral_data.py"):
            with self.subTest(reader=name):
                plots = [
                    node
                    for node in ast.walk(_tree(name))
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "plot"
                    and any(
                        kw.arg == "label"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value == W_LABEL
                        for kw in node.keywords
                    )
                ]
                self.assertEqual(len(plots), 1)
                self.assertEqual(
                    [ast.unparse(a) for a in plots[0].args[:2]],
                    ["abs_analytic_G_w_x", "abs_analytic_G_w_y"],
                )


if __name__ == "__main__":
    unittest.main()
