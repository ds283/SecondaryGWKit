"""
levin-phase-floor 08b, section 3: certify that nothing changed but text.

Begun as a copy of docs/levin-phase-floor/08a/scripts/ast_check.py (08a's copy is a record and is
not edited). For each tracked .py file modified between the dispatch SHA and the working tree,
parse the dispatch blob (git show <SHA>:<path>) and the working-tree file with ast, and in both:

  * remove every docstring (the first statement of a module, class or function body when it is a
    string constant), as 08a's script does;
  * replace with a fixed placeholder every string constant that is an argument, or part of an
    argument (positional or keyword), of a call to _logger.warning. An implicit concatenation of
    literals is one ast.Constant, so it is one constant here too.

Then compare ast.dump(..., include_attributes=False). A comment is not in the AST, so equal dumps
certify that nothing changed but comments, docstrings and the string constants of _logger.warning
calls.

It also lists every string constant that differs between the two trees (docstrings removed, no
placeholder), with its enclosing function and its line in each tree, and checks that each lies
inside a _logger.warning call whose innermost enclosing function is the module-level
_adaptive_levin. A file is EQUAL iff its placeholder dumps are equal and every differing string
constant lies inside such a call; any other difference is UNEQUAL.

Writes, to --out: this script's SHA-256, the dispatch SHA and the HEAD it ran at, each file's two
git blob ids, the verdict per file, the docstrings that changed (by qualified name) and the log
strings that changed (before and after). Exits 0 iff every file is EQUAL.

Run from the repository root:

    ./venv/bin/python docs/levin-phase-floor/08b/scripts/ast_check.py --base <SHA> --out <path>
"""

import argparse
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

PLACEHOLDER = "<<08b: _logger.warning string constant>>"
ALLOWED_FUNCTION = "_adaptive_levin"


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
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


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


def _is_logger_warning(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "warning"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_logger"
    )


def _log_string_ids(tree: ast.Module) -> set:
    """id() of every str constant inside an argument (positional or keyword) of a _logger.warning
    call."""
    ids = set()
    for node in ast.walk(tree):
        if _is_logger_warning(node):
            arguments = list(node.args) + [keyword.value for keyword in node.keywords]
            for argument in arguments:
                for sub in ast.walk(argument):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        ids.add(id(sub))
    return ids


def _count_logger_warnings(tree: ast.Module) -> int:
    return sum(1 for node in ast.walk(tree) if _is_logger_warning(node))


def _context(tree: ast.Module) -> dict:
    """For every node, by id(): (qualified name of its innermost enclosing function or "<module>",
    whether that function is module-level, whether the node lies inside a _logger.warning call).
    """
    context = {}

    def visit(node, qualname, top_level, in_warning, prefix):
        context[id(node)] = (qualname, top_level, in_warning)
        if isinstance(node, _SCOPES) and not isinstance(node, ast.Module):
            child_qualname = f"{prefix}.{node.name}" if prefix else node.name
            child_prefix = child_qualname
            if isinstance(node, _FUNCTIONS):
                child_function = child_qualname
                child_top_level = prefix == ""
            else:
                child_function = qualname
                child_top_level = top_level
        else:
            child_prefix = prefix
            child_function = qualname
            child_top_level = top_level
        child_in_warning = in_warning or _is_logger_warning(node)
        for child in ast.iter_child_nodes(node):
            visit(
                child, child_function, child_top_level, child_in_warning, child_prefix
            )

    visit(tree, "<module>", True, False, "")
    return context


def _placeholder_dump(tree: ast.Module) -> str:
    ids = _log_string_ids(tree)
    saved = []
    for node in ast.walk(tree):
        if id(node) in ids:
            saved.append((node, node.value))
            node.value = PLACEHOLDER
    dump = ast.dump(tree, include_attributes=False)
    for node, value in saved:
        node.value = value
    return dump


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
        "# levin-phase-floor 08b section 3: AST comparison with docstrings removed and the string",
        "# constants of _logger.warning calls replaced by a placeholder",
        "",
        f"script: {Path(__file__).resolve().relative_to(Path.cwd().resolve()).as_posix()}",
        f"script sha256: {own_sha256}",
        f"dispatch SHA (base): {base}",
        f"HEAD at run: {head}",
        f"python: {sys.version.split()[0]}",
        f"placeholder: {PLACEHOLDER!r}",
        f"changed log strings allowed only in: _logger.warning calls in the module-level "
        f"{ALLOWED_FUNCTION}",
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
        _strip_docstrings(old_tree)
        _strip_docstrings(new_tree)

        placeholder_equal = _placeholder_dump(old_tree) == _placeholder_dump(new_tree)
        old_warnings = _count_logger_warnings(old_tree)
        new_warnings = _count_logger_warnings(new_tree)

        # Every string constant that differs, matched node for node. The walk orders align only
        # when the two trees have the same shape, which the masked comparison establishes;
        # without it the differences cannot be matched, and the file is UNEQUAL anyway.
        changed_strings = []
        disallowed = []
        if placeholder_equal:
            old_context = _context(old_tree)
            new_context = _context(new_tree)
            for old_node, new_node in zip(ast.walk(old_tree), ast.walk(new_tree)):
                if (
                    isinstance(old_node, ast.Constant)
                    and isinstance(old_node.value, str)
                    and isinstance(new_node, ast.Constant)
                    and isinstance(new_node.value, str)
                    and old_node.value != new_node.value
                ):
                    qualname, top_level, in_warning = new_context[id(new_node)]
                    old_qualname, _, old_in_warning = old_context[id(old_node)]
                    allowed = (
                        in_warning
                        and old_in_warning
                        and top_level
                        and qualname == ALLOWED_FUNCTION
                        and old_qualname == ALLOWED_FUNCTION
                    )
                    entry = {
                        "function": qualname,
                        "old_line": old_node.lineno,
                        "new_line": new_node.lineno,
                        "in_warning": in_warning,
                        "allowed": allowed,
                        "old": old_node.value,
                        "new": new_node.value,
                    }
                    changed_strings.append(entry)
                    if not allowed:
                        disallowed.append(entry)

        changed_strings.sort(key=lambda entry: entry["new_line"])
        equal = placeholder_equal and not disallowed
        all_equal = all_equal and equal

        changed_docs = sorted(
            name
            for name in set(old_docs) | set(new_docs)
            if old_docs.get(name) != new_docs.get(name)
        )

        lines += [
            "",
            f"## {path}",
            f"  blob at base:         {old_blob}",
            f"  blob in working tree: {new_blob}",
            f"  _logger.warning calls: {old_warnings} at base, {new_warnings} in working tree",
            f"  AST (docstrings removed, log strings replaced) equal: {placeholder_equal}",
            f"  changed string constants: {len(changed_strings)}"
            + ("" if placeholder_equal else " (not matched: the masked ASTs differ)"),
            f"  changed string constants outside the allowed calls: {len(disallowed)}",
            f"  verdict: {'EQUAL' if equal else 'UNEQUAL'}",
            f"  docstrings changed: {len(changed_docs)}",
        ]
        for name in changed_docs:
            kind = (
                "added"
                if name not in old_docs
                else "removed" if name not in new_docs else "changed"
            )
            lines.append(f"    - {name} ({kind})")
        for number, entry in enumerate(changed_strings, start=1):
            lines += [
                f"  log string {number}: in {entry['function']}, line {entry['old_line']} at "
                f"base, line {entry['new_line']} in working tree; inside _logger.warning: "
                f"{entry['in_warning']}; allowed: {entry['allowed']}",
                f"    before: {entry['old']!r}",
                f"    after:  {entry['new']!r}",
            ]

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
