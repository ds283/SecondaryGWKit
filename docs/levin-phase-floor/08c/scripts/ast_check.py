"""
levin-phase-floor 08c, section 3: certify that nothing changed but text.

Begun as a copy of docs/levin-phase-floor/08b/scripts/ast_check.py (08b's copy is a record and is
not edited). For each tracked .py file modified between the dispatch SHA and the working tree,
parse the dispatch blob (git show <SHA>:<path>) and the working-tree file with ast, and in both:

  * remove every docstring (the first statement of a module, class or function body when it is a
    string constant), as 08b's script does;
  * replace with a fixed placeholder every string constant that is an argument, or part of an
    argument (positional or keyword), of a call to _logger.warning, or of a call to ValueError
    that is the exception of a raise statement (raise ValueError(...)). An implicit concatenation
    of literals is one ast.Constant, so it is one constant here too.

Then compare ast.dump(..., include_attributes=False). A comment is not in the AST, so equal dumps
certify that nothing changed but comments, docstrings and the string constants of those calls.

It also lists every string constant that differs between the two trees (docstrings removed, no
placeholder), with its enclosing function and its line in each tree, and allows only:

  * rule "depth-cap second line": a changed constant inside the depth-cap warning's second
    _logger.warning in the module-level _adaptive_levin -- the second _logger.warning statement in
    the body of its `if max_depth >= depth_max:`;
  * rule "np.-inf typo": a changed masked constant whose only change is "np.-inf" -> "-np.inf",
    checked by substitution (old.replace("np.-inf", "-np.inf") == new).

A file is EQUAL iff its placeholder dumps are equal and every differing string constant is allowed
by one of the two rules; any other difference is UNEQUAL.

Writes, to --out: this script's SHA-256, the dispatch SHA and the HEAD it ran at, each file's two
git blob ids, the verdict per file, the docstrings that changed (by qualified name), the strings
that changed (before and after, each with the rule that allows it) and the count of "np.-inf"
fixes. Exits 0 iff every file is EQUAL.

Run from the repository root:

    ./venv/bin/python docs/levin-phase-floor/08c/scripts/ast_check.py --base <SHA> --out <path>
"""

import argparse
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

PLACEHOLDER = "<<08c: masked string constant>>"
ALLOWED_FUNCTION = "_adaptive_levin"
TYPO_OLD = "np.-inf"
TYPO_NEW = "-np.inf"
RULE_DEPTH_CAP = "depth-cap second line"
RULE_TYPO = "np.-inf typo"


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


def _raised_value_errors(tree: ast.Module) -> set:
    """id() of every ValueError(...) call that is the exception of a raise statement."""
    ids = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Raise)
            and isinstance(node.exc, ast.Call)
            and isinstance(node.exc.func, ast.Name)
            and node.exc.func.id == "ValueError"
        ):
            ids.add(id(node.exc))
    return ids


def _masked_calls(tree: ast.Module) -> list:
    raised = _raised_value_errors(tree)
    return [
        node
        for node in ast.walk(tree)
        if _is_logger_warning(node) or id(node) in raised
    ]


def _masked_string_ids(tree: ast.Module) -> set:
    """id() of every str constant inside an argument (positional or keyword) of a masked call."""
    ids = set()
    for call in _masked_calls(tree):
        arguments = list(call.args) + [keyword.value for keyword in call.keywords]
        for argument in arguments:
            for sub in ast.walk(argument):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    ids.add(id(sub))
    return ids


def _depth_cap_second_line_ids(tree: ast.Module) -> set:
    """id() of every str constant inside the second _logger.warning statement of the body of
    `if max_depth >= depth_max:` in the module-level _adaptive_levin."""
    ids = set()
    for top in tree.body:
        if not (isinstance(top, _FUNCTIONS) and top.name == ALLOWED_FUNCTION):
            continue
        for node in ast.walk(top):
            if not (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "max_depth"
                and len(node.test.ops) == 1
                and isinstance(node.test.ops[0], ast.GtE)
                and isinstance(node.test.comparators[0], ast.Name)
                and node.test.comparators[0].id == "depth_max"
            ):
                continue
            warnings = [
                statement.value
                for statement in node.body
                if isinstance(statement, ast.Expr)
                and _is_logger_warning(statement.value)
            ]
            if len(warnings) >= 2:
                for sub in ast.walk(warnings[1]):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        ids.add(id(sub))
    return ids


def _count_masked_calls(tree: ast.Module) -> tuple:
    warnings = sum(1 for node in ast.walk(tree) if _is_logger_warning(node))
    return warnings, len(_raised_value_errors(tree))


def _context(tree: ast.Module) -> dict:
    """For every node, by id(): the qualified name of its innermost enclosing function, or
    "<module>"."""
    context = {}

    def visit(node, qualname, prefix):
        context[id(node)] = qualname
        if isinstance(node, _SCOPES) and not isinstance(node, ast.Module):
            child_qualname = f"{prefix}.{node.name}" if prefix else node.name
            child_prefix = child_qualname
            child_function = (
                child_qualname if isinstance(node, _FUNCTIONS) else qualname
            )
        else:
            child_prefix = prefix
            child_function = qualname
        for child in ast.iter_child_nodes(node):
            visit(child, child_function, child_prefix)

    visit(tree, "<module>", "")
    return context


def _placeholder_dump(tree: ast.Module) -> str:
    ids = _masked_string_ids(tree)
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
        "# levin-phase-floor 08c section 3: AST comparison with docstrings removed and the string",
        "# constants of _logger.warning calls and raised ValueError calls replaced by a placeholder",
        "",
        f"script: {Path(__file__).resolve().relative_to(Path.cwd().resolve()).as_posix()}",
        f"script sha256: {own_sha256}",
        f"dispatch SHA (base): {base}",
        f"HEAD at run: {head}",
        f"python: {sys.version.split()[0]}",
        f"placeholder: {PLACEHOLDER!r}",
        "changed strings allowed only by:",
        f"  {RULE_DEPTH_CAP!r}: inside the second _logger.warning of `if max_depth >= "
        f"depth_max:` in the module-level {ALLOWED_FUNCTION}",
        f"  {RULE_TYPO!r}: a masked constant whose only change is {TYPO_OLD!r} -> {TYPO_NEW!r}",
        "",
        f"modified tracked .py files: {len(modified)}",
    ]

    all_equal = True
    total_typo_fixes = 0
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
        old_warnings, old_raises = _count_masked_calls(old_tree)
        new_warnings, new_raises = _count_masked_calls(new_tree)

        # Every string constant that differs, matched node for node. The walk orders align only
        # when the two trees have the same shape, which the masked comparison establishes;
        # without it the differences cannot be matched, and the file is UNEQUAL anyway.
        changed_strings = []
        disallowed = []
        file_typo_fixes = 0
        if placeholder_equal:
            old_context = _context(old_tree)
            new_context = _context(new_tree)
            old_masked = _masked_string_ids(old_tree)
            new_masked = _masked_string_ids(new_tree)
            old_depth_cap = _depth_cap_second_line_ids(old_tree)
            new_depth_cap = _depth_cap_second_line_ids(new_tree)
            for old_node, new_node in zip(ast.walk(old_tree), ast.walk(new_tree)):
                if (
                    isinstance(old_node, ast.Constant)
                    and isinstance(old_node.value, str)
                    and isinstance(new_node, ast.Constant)
                    and isinstance(new_node.value, str)
                    and old_node.value != new_node.value
                ):
                    masked = id(old_node) in old_masked and id(new_node) in new_masked
                    rule = None
                    if id(old_node) in old_depth_cap and id(new_node) in new_depth_cap:
                        rule = RULE_DEPTH_CAP
                    elif (
                        masked
                        and TYPO_OLD in old_node.value
                        and old_node.value.replace(TYPO_OLD, TYPO_NEW) == new_node.value
                    ):
                        rule = RULE_TYPO
                        file_typo_fixes += old_node.value.count(TYPO_OLD)
                    entry = {
                        "function": new_context[id(new_node)],
                        "old_line": old_node.lineno,
                        "new_line": new_node.lineno,
                        "masked": masked,
                        "rule": rule,
                        "old": old_node.value,
                        "new": new_node.value,
                    }
                    changed_strings.append(entry)
                    if rule is None:
                        disallowed.append(entry)

        changed_strings.sort(key=lambda entry: entry["new_line"])
        equal = placeholder_equal and not disallowed
        all_equal = all_equal and equal
        total_typo_fixes += file_typo_fixes

        changed_docs = sorted(
            name
            for name in set(old_docs) | set(new_docs)
            if old_docs.get(name) != new_docs.get(name)
        )
        typo_left = new_src.decode().count(TYPO_OLD)

        lines += [
            "",
            f"## {path}",
            f"  blob at base:         {old_blob}",
            f"  blob in working tree: {new_blob}",
            f"  _logger.warning calls: {old_warnings} at base, {new_warnings} in working tree",
            f"  raised ValueError calls: {old_raises} at base, {new_raises} in working tree",
            f"  AST (docstrings removed, masked strings replaced) equal: {placeholder_equal}",
            f"  changed string constants: {len(changed_strings)}"
            + ("" if placeholder_equal else " (not matched: the masked ASTs differ)"),
            f"  changed string constants not allowed: {len(disallowed)}",
            f"  {TYPO_OLD!r} fixes: {file_typo_fixes}",
            f"  {TYPO_OLD!r} left in working-tree source: {typo_left}",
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
                f"  string {number}: in {entry['function']}, line {entry['old_line']} at base, "
                f"line {entry['new_line']} in working tree; masked: {entry['masked']}; "
                f"allowed by: {entry['rule'] if entry['rule'] else 'NOTHING (not allowed)'}",
                f"    before: {entry['old']!r}",
                f"    after:  {entry['new']!r}",
            ]

    lines += [
        "",
        f"{TYPO_OLD!r} fixes in all files: {total_typo_fixes}",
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
