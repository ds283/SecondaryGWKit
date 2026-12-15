"""
`handover` prompt 20 §2.5: AdaptiveLevin's import boundary. Every module of ``AdaptiveLevin/``, its
tests excluded, imports only the standard library, numpy, scipy and ``Collocation`` (where its
Chebyshev primitives now live), and three optional third-party modules lazily, each at its one
site: ``mpmath`` in ``_chebyshev_base_corrections`` (the 160-bit node corrections of the
double-double fallback), and ``seaborn`` and ``matplotlib`` in ``_write_progress_data`` (the
diagnostics writer). It imports no other module of this repository; until prompt 20 it imported
``utilities.format_time``.

The user decided on 2026-12-15 that the three lazy imports stay (``PHASE-REPAIR-DESIGN.md`` §2,
P1); this test names them so that any other import, or any of them elsewhere, fails.

The tests may import more (``mpmath`` at module scope, say), but no module of this repository
but AdaptiveLevin and ``Collocation`` (``[20-adaptivelevins-tests-still-import-utilities]``,
closed). Five of them also execute an earlier ``levin_quadrature.py`` read with ``git show``, which
this check cannot see: ``[20-adaptivelevins-parent-comparison-tests-need-this-repositorys-history]``.

Each module's source is read with ``ast`` and every ``Import`` and ``ImportFrom`` walked, those
inside functions included; a name's top-level package is classified by
``sys.stdlib_module_names``.
"""

import ast
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent
SELF = PACKAGE.name
ALLOWED = frozenset({"numpy", "scipy", "Collocation"})
#: (module, the function it is imported in): the only places these three may appear
LAZY_SITES = frozenset(
    {
        ("mpmath", "_chebyshev_base_corrections"),
        ("seaborn", "_write_progress_data"),
        ("matplotlib", "_write_progress_data"),
    }
)


def imports_of(source: str, filename: str = "<source>"):
    """
    Every import in ``source``: (top-level package, the qualified name of the function or class
    it sits in, or None at module scope, line). A relative import is the package's own (SELF).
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


def repository_modules():
    """The top-level names this repository's own packages and modules import as."""
    names = {p.stem for p in REPO.glob("*.py")}
    names |= {p.parent.name for p in REPO.glob("*/__init__.py")}
    names |= {
        p.name
        for p in REPO.iterdir()
        if p.is_dir() and any(p.glob("*.py")) and not p.name.startswith(".")
    }
    return names - {"venv"}


def verdict(top: str, scope):
    """None if allowed, else the reason."""
    if top == SELF or top in sys.stdlib_module_names or top in ALLOWED:
        return None
    if scope is not None and (top, scope.split(".")[-1]) in LAZY_SITES:
        return None
    if top in {m for m, _ in LAZY_SITES}:
        return f"{top!r} may be imported only lazily, at its one site"
    if top in repository_modules():
        return f"{top!r} is a module of this repository"
    return f"{top!r} is not the standard library, numpy, scipy or Collocation"


class TestAdaptiveLevinImportBoundary(unittest.TestCase):
    def test_every_module_imports_only_what_it_may(self):
        modules = package_modules()
        self.assertEqual(
            [p.name for p in modules], ["__init__.py", "levin_quadrature.py"]
        )
        for path in modules:
            for top, scope, line in imports_of(path.read_text(), str(path)):
                with self.subTest(module=path.name, line=line, name=top):
                    reason = verdict(top, scope)
                    self.assertIsNone(
                        reason,
                        f"{path.relative_to(REPO)}:{line} imports {top!r} in "
                        f"{scope or 'module scope'}: {reason}",
                    )

    def test_the_lazy_imports_are_where_they_are_named(self):
        """Each of the three is present at its site, inside the function (never at module scope)."""
        found = imports_of((PACKAGE / "levin_quadrature.py").read_text())
        lazy = {
            (top, scope)
            for top, scope, _ in found
            if top in {"mpmath", "seaborn", "matplotlib"}
        }
        self.assertEqual(lazy, set(LAZY_SITES))

    def test_no_module_of_this_repository_but_collocation(self):
        names = repository_modules()
        self.assertIn("utilities", names)
        self.assertIn("Collocation", names)
        for path in package_modules():
            tops = {top for top, _, _ in imports_of(path.read_text())}
            with self.subTest(module=path.name):
                self.assertEqual(tops & names, {"Collocation", SELF} & tops)

    def test_no_test_imports_a_module_of_this_repository_but_these_two(self):
        names = repository_modules()
        tests = sorted((PACKAGE / "tests").rglob("*.py"))
        self.assertIn(Path(__file__).resolve(), tests)
        for path in tests:
            tops = {top for top, _, _ in imports_of(path.read_text(), str(path))}
            with self.subTest(module=path.name):
                self.assertEqual(tops & names, {"Collocation", SELF} & tops)

    def test_the_walk_refuses_a_forbidden_import(self):
        """The test's own check, on a synthetic source: each kind of forbidden import is caught."""
        src = (
            "import numpy\n"
            "from utilities import format_time\n"
            "import mpmath\n"
            "def _write_progress_data():\n"
            "    import seaborn\n"
            "def other():\n"
            "    import matplotlib\n"
        )
        verdicts = [verdict(t, s) is None for t, s, _ in imports_of(src)]
        self.assertEqual(verdicts, [True, False, False, True, False])


if __name__ == "__main__":
    unittest.main()
