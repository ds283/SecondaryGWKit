"""
The import boundary (`handover` prompt 20 §2.5): every module of ``Collocation/``, its tests
excluded, imports only the standard library, numpy, scipy and ``Collocation`` itself, and not
``AdaptiveLevin``. That is what lets the package be lifted out of this repository as it stands.

Each module's source is read with ``ast`` and every ``Import`` and ``ImportFrom`` is walked,
including those inside functions; a name's top-level package is classified by
``sys.stdlib_module_names``. The module is never imported, so a lazy import inside a function is
seen as surely as one at module scope.
"""

import ast
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
SELF = PACKAGE.name
THIRD_PARTY_ALLOWED = frozenset({"numpy", "scipy"})


def imports_of(source: str, filename: str = "<source>"):
    """
    Every import in ``source``: (top-level package, the qualified name of the function or class
    it sits in, or None at module scope, line). A relative import (level >= 1) is the package's
    own, and is reported as SELF.
    """
    found = []

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, child.name if scope is None else f"{scope}.{child.name}")
                continue
            if isinstance(child, ast.Import):
                for alias in child.names:
                    found.append((alias.name.split(".")[0], scope, child.lineno))
            elif isinstance(child, ast.ImportFrom):
                if child.level:
                    found.append((SELF, scope, child.lineno))
                else:
                    found.append((child.module.split(".")[0], scope, child.lineno))
            visit(child, scope)

    visit(ast.parse(source, filename=filename), None)
    return found


def package_modules():
    return sorted(
        p for p in PACKAGE.rglob("*.py") if "tests" not in p.relative_to(PACKAGE).parts
    )


def allowed(top: str) -> bool:
    return top in sys.stdlib_module_names or top in THIRD_PARTY_ALLOWED or top == SELF


class TestCollocationImportBoundary(unittest.TestCase):
    def test_every_module_imports_only_stdlib_numpy_scipy_and_itself(self):
        modules = package_modules()
        self.assertGreaterEqual(len(modules), 5)
        for path in modules:
            for top, scope, line in imports_of(path.read_text(), str(path)):
                with self.subTest(module=path.name, line=line, name=top):
                    self.assertTrue(
                        allowed(top),
                        f"{path.relative_to(PACKAGE.parent)}:{line} imports {top!r} "
                        f"(in {scope or 'module scope'}); Collocation may import only the "
                        "standard library, numpy and scipy",
                    )
                    self.assertNotEqual(top, "AdaptiveLevin")

    def test_what_each_module_imports(self):
        """The record of what each module imports, as the record's §1 (Q2) quotes it."""
        third = {}
        for path in package_modules():
            third[path.name] = sorted(
                {
                    top
                    for top, _, _ in imports_of(path.read_text())
                    if top not in sys.stdlib_module_names
                }
            )
        self.assertEqual(
            third,
            {
                "__init__.py": [],
                "chebyshev.py": ["numpy", "scipy"],
                "kummer_collocation.py": [SELF, "numpy"],
                "kummer_ivp.py": [SELF, "numpy", "scipy"],
                "problem.py": [],
            },
        )

    def test_the_walk_sees_nested_imports_and_refuses_a_forbidden_one(self):
        """The test's own check: an import inside a function is found and classified."""
        src = (
            "import numpy as np\n"
            "def f():\n"
            "    from AdaptiveLevin import levin_quadrature\n"
            "class C:\n"
            "    def m(self):\n"
            "        import utilities\n"
        )
        found = imports_of(src)
        self.assertEqual(
            found,
            [("numpy", None, 1), ("AdaptiveLevin", "f", 3), ("utilities", "C.m", 6)],
        )
        self.assertEqual([allowed(t) for t, _, _ in found], [True, False, False])


if __name__ == "__main__":
    unittest.main()
