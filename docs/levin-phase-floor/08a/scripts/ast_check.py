"""
levin-phase-floor 08a, section 3: certify that only comments and docstrings changed.

For each tracked .py file modified between the dispatch SHA and the working tree, parse the
dispatch blob (git show <SHA>:<path>) and the working-tree file with ast, remove every docstring
(the first statement of a module, class or function body when it is a string constant), and
compare ast.dump(..., include_attributes=False). A comment is not in the AST, so equal dumps
certify that nothing changed but comments and docstrings.

Writes, to --out: this script's SHA-256, the dispatch SHA and the HEAD it ran at, each file's two
git blob ids, the verdict per file, and the docstrings that changed, by qualified name. Exits 0 iff
every file is equal.

Run from the repository root:

    ./venv/bin/python docs/levin-phase-floor/08a/scripts/ast_check.py --base <SHA> --out <path>
"""

import argparse
import ast
import hashlib
import subprocess
import sys
from pathlib import Path


def _git(*args: str, stdin: bytes = None) -> bytes:
    return subprocess.run(
        ["git", *args], input=stdin, capture_output=True, check=True
    ).stdout


def _is_docstring(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


_SCOPES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _docstrings(tree: ast.Module) -> dict:
    """Every docstring in the tree, by qualified name ("<module>" for the module's own)."""
    found = {}

    def visit(node, prefix):
        if isinstance(node, _SCOPES):
            name = "<module>" if isinstance(node, ast.Module) else node.name
            qualname = name if not prefix else f"{prefix}.{name}"
            if node.body and _is_docstring(node.body[0]):
                found[qualname] = node.body[0].value.value
            for child in ast.iter_child_nodes(node):
                visit(child, "" if isinstance(node, ast.Module) else qualname)
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, prefix)

    visit(tree, "")
    return found


def _strip_docstrings(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        if isinstance(node, _SCOPES) and node.body and _is_docstring(node.body[0]):
            node.body = node.body[1:]
    return tree


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="the dispatch SHA")
    parser.add_argument("--out", required=True, help="where to write the report")
    args = parser.parse_args()

    base = _git("rev-parse", args.base).decode().strip()
    head = _git("rev-parse", "HEAD").decode().strip()
    own_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    modified = [
        line
        for line in _git("diff", "--name-only", "--diff-filter=M", base, "--", "*.py")
        .decode()
        .splitlines()
        if line
    ]
    other = [
        line
        for line in _git(
            "diff", "--name-status", "--diff-filter=ADRCTU", base, "--", "*.py"
        )
        .decode()
        .splitlines()
        if line
    ]
    untracked = [
        line
        for line in _git("ls-files", "--others", "--exclude-standard", "--", "*.py")
        .decode()
        .splitlines()
        if line
    ]

    lines = [
        "# levin-phase-floor 08a section 3: AST comparison with docstrings removed",
        "",
        f"script: {Path(__file__).resolve().relative_to(Path.cwd().resolve()).as_posix()}",
        f"script sha256: {own_sha256}",
        f"dispatch SHA (base): {base}",
        f"HEAD at run: {head}",
        f"python: {sys.version.split()[0]}",
        "",
        f"modified tracked .py files: {len(modified)}",
    ]

    all_equal = True
    for path in modified:
        old_src = _git("show", f"{base}:{path}")
        new_src = Path(path).read_bytes()
        old_blob = _git("rev-parse", f"{base}:{path}").decode().strip()
        new_blob = _git("hash-object", path).decode().strip()

        old_tree = ast.parse(old_src, filename=f"{base}:{path}")
        new_tree = ast.parse(new_src, filename=path)
        old_docs = _docstrings(old_tree)
        new_docs = _docstrings(new_tree)

        old_dump = ast.dump(_strip_docstrings(old_tree), include_attributes=False)
        new_dump = ast.dump(_strip_docstrings(new_tree), include_attributes=False)
        equal = old_dump == new_dump
        all_equal = all_equal and equal

        changed = sorted(
            name
            for name in set(old_docs) | set(new_docs)
            if old_docs.get(name) != new_docs.get(name)
        )

        lines += [
            "",
            f"## {path}",
            f"  blob at base:         {old_blob}",
            f"  blob in working tree: {new_blob}",
            f"  verdict: {'EQUAL' if equal else 'UNEQUAL'} (AST with docstrings removed)",
            f"  docstrings changed: {len(changed)}",
        ]
        for name in changed:
            kind = (
                "added"
                if name not in old_docs
                else "removed" if name not in new_docs else "changed"
            )
            lines.append(f"    - {name} ({kind})")

    lines += [
        "",
        f"other .py changes against base (added, deleted, renamed, ...): {len(other)}",
    ]
    lines += [f"  {entry}" for entry in other]
    lines.append(f"untracked .py files: {len(untracked)}")
    lines += [f"  {entry}" for entry in untracked]
    lines += [
        "",
        f"OVERALL: {'ALL EQUAL' if all_equal else 'SOME FILE UNEQUAL'}",
        "",
    ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    return 0 if all_equal else 1


if __name__ == "__main__":
    sys.exit(main())
