"""
levin-phase-floor 09 Part B, prompt section 8.2 item 5: an AST comparison of
ComputeTargets/QuadSourceIntegral.py and Quadrature/simple_quadrature.py at the dispatch SHA and in
the working tree, with docstrings removed, listing every node that differs.

Each file is parsed with ast at both versions, and every docstring (the first statement of a
module, class or function body when it is a string constant) is removed. A comment is not in the
AST. The two trees are then compared scope by scope -- the module, and each class and function by
qualified name -- statement by statement, aligned with difflib on ast.dump(...,
include_attributes=False):
  * statements equal in both are not listed;
  * a compound statement (for, while, if, with, try) whose header is equal and whose body differs is
    descended into, and only the statements that differ inside it are listed;
  * a dict display (as a return value, an assignment's value, or an argument of a call that is
    appended) that differs is compared entry by entry, nested dicts likewise, and only the entries
    that differ are listed;
  * everything else that differs is listed whole, as ast.unparse gives it, "-" at the base and "+"
    in the working tree.
A nested function or class is its own scope; its definition's place in the enclosing body is
compared as "def <name>" alone.

Writes, to --out: this script's SHA-256, the base SHA and the HEAD it ran at, each file's two git
blob ids, the docstrings that changed by qualified name, and every differing node.

Run from the repository root:

    ./venv/bin/python docs/levin-phase-floor/09/code/scripts/ast_diff.py --base <SHA> --out <path>
"""

import argparse
import ast
import difflib
import hashlib
import subprocess
import sys
from pathlib import Path

FILES = (
    "ComputeTargets/QuadSourceIntegral.py",
    "Quadrature/simple_quadrature.py",
)

_SCOPES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_DEFS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def _is_docstring(node) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _docstrings(tree) -> dict:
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


def _strip(tree):
    for node in ast.walk(tree):
        if isinstance(node, _SCOPES) and node.body and _is_docstring(node.body[0]):
            node.body = node.body[1:]
    return tree


def _scopes(tree) -> dict:
    """Every scope by qualified name: its statements, with nested definitions as markers."""
    found = {}

    def statements(stmts):
        """The statements of a body, and of every compound statement inside it."""
        for stmt in stmts:
            yield stmt
            if not isinstance(stmt, _DEFS):
                for field in ("body", "orelse", "finalbody"):
                    yield from statements(getattr(stmt, field, []))
                for handler in getattr(stmt, "handlers", []):
                    yield from statements(handler.body)

    def visit(node, qualname):
        if qualname in found:
            raise RuntimeError(f"two scopes named {qualname}")
        found[qualname] = node
        for stmt in statements(node.body):
            if isinstance(stmt, _DEFS):
                child = (
                    stmt.name if qualname == "<module>" else f"{qualname}.{stmt.name}"
                )
                visit(stmt, child)

    visit(tree, "<module>")
    return found


def _key(stmt) -> str:
    if isinstance(stmt, _DEFS):
        return f"def {stmt.name}"
    return ast.dump(stmt, include_attributes=False)


def _header(node) -> str:
    """A scope's or compound statement's own fields, without its bodies."""
    fields = []
    for name, value in ast.iter_fields(node):
        if name in ("body", "orelse", "finalbody", "handlers", "cases"):
            continue
        if isinstance(value, list):
            fields.append(
                (
                    name,
                    [
                        (
                            ast.dump(v, include_attributes=False)
                            if isinstance(v, ast.AST)
                            else repr(v)
                        )
                        for v in value
                    ],
                )
            )
        elif isinstance(value, ast.AST):
            fields.append((name, ast.dump(value, include_attributes=False)))
        else:
            fields.append((name, repr(value)))
    return repr((type(node).__name__, fields))


def _unparse(node) -> str:
    if isinstance(node, _DEFS):
        return f"def {node.name} (a definition; compared as its own scope)"
    return ast.unparse(node)


def _show(sign, node, indent):
    return [f"{indent}{sign} {line}" for line in _unparse(node).splitlines()]


def _dict_of(stmt):
    """The dict display a statement carries, if any, with a label."""
    if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Dict):
        return stmt.value, "return {...}"
    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict):
        return stmt.value, f"{ast.unparse(stmt.targets[0])} = {{...}}"
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and len(stmt.value.args) == 1
        and isinstance(stmt.value.args[0], ast.Dict)
        and not stmt.value.keywords
    ):
        return stmt.value.args[0], f"{ast.unparse(stmt.value.func)}({{...}})"
    return None, None


def _diff_dict(old, new, path, indent, out):
    def entries(d):
        result = []
        for k, v in zip(d.keys, d.values):
            label = "**" if k is None else ast.unparse(k)
            result.append((label, v))
        return result

    old_e, new_e = entries(old), entries(new)
    old_keys = [k for k, _ in old_e]
    new_keys = [k for k, _ in new_e]
    matcher = difflib.SequenceMatcher(a=old_keys, b=new_keys, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for (k, ov), (_, nv) in zip(old_e[i1:i2], new_e[j1:j2]):
                if ast.dump(ov) == ast.dump(nv):
                    continue
                if isinstance(ov, ast.Dict) and isinstance(nv, ast.Dict):
                    _diff_dict(ov, nv, f"{path}[{k}]", indent, out)
                else:
                    out.append(f"{indent}{path}[{k}]: value differs")
                    out.append(f"{indent}  - {ast.unparse(ov)}")
                    out.append(f"{indent}  + {ast.unparse(nv)}")
        else:
            for k, v in old_e[i1:i2]:
                out.append(f"{indent}{path}: entry removed  - {k}: {ast.unparse(v)}")
            for k, v in new_e[j1:j2]:
                out.append(f"{indent}{path}: entry added    + {k}: {ast.unparse(v)}")


def _diff_block(old_stmts, new_stmts, where, indent, out):
    matcher = difflib.SequenceMatcher(
        a=[_key(s) for s in old_stmts], b=[_key(s) for s in new_stmts], autojunk=False
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        olds, news = old_stmts[i1:i2], new_stmts[j1:j2]
        # a second alignment, on each statement's shape: a compound statement by its header, a
        # statement carrying a dict display by everything but the dict, anything else whole.
        # Statements of equal shape are compared by _diff_stmt; the rest are listed whole
        coarse = difflib.SequenceMatcher(
            a=[_shape(s) for s in olds], b=[_shape(s) for s in news], autojunk=False
        )
        for ctag, k1, k2, l1, l2 in coarse.get_opcodes():
            if ctag == "equal" or (ctag == "replace" and k2 - k1 == l2 - l1):
                for o, n in zip(olds[k1:k2], news[l1:l2]):
                    _diff_stmt(o, n, where, indent, out)
                continue
            out.append(f"{indent}in {where}:")
            for o in olds[k1:k2]:
                out += _show("-", o, indent + "  ")
            for n in news[l1:l2]:
                out += _show("+", n, indent + "  ")


def _shape(stmt) -> str:
    if isinstance(stmt, _DEFS):
        return f"def {stmt.name}"
    compound = (
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.If,
        ast.With,
        ast.AsyncWith,
        ast.Try,
    )
    if isinstance(stmt, compound):
        return _header(stmt)
    d, label = _dict_of(stmt)
    if d is not None:
        dump = ast.dump(stmt, include_attributes=False)
        return f"{label}: " + dump.replace(
            ast.dump(d, include_attributes=False), "<dict>"
        )
    return ast.dump(stmt, include_attributes=False)


def _diff_stmt(o, n, where, indent, out):
    compound = (
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.If,
        ast.With,
        ast.AsyncWith,
        ast.Try,
    )
    if type(o) is type(n) and isinstance(o, compound) and _header(o) == _header(n):
        head = ast.unparse(o).splitlines()[0]
        for field in ("body", "orelse", "finalbody"):
            if hasattr(o, field):
                _diff_block(
                    getattr(o, field),
                    getattr(n, field),
                    f"{where} > {head} [{field}]",
                    indent,
                    out,
                )
        if hasattr(o, "handlers"):
            for ho, hn in zip(o.handlers, n.handlers):
                _diff_block(
                    ho.body, hn.body, f"{where} > {head} [handler]", indent, out
                )
        return
    od, olabel = _dict_of(o)
    nd, nlabel = _dict_of(n)
    if od is not None and nd is not None and olabel == nlabel:
        rest_o = ast.dump(o, include_attributes=False).replace(
            ast.dump(od, include_attributes=False), "<dict>"
        )
        rest_n = ast.dump(n, include_attributes=False).replace(
            ast.dump(nd, include_attributes=False), "<dict>"
        )
        if rest_o == rest_n:
            out.append(f"{indent}in {where}: {olabel}")
            _diff_dict(od, nd, "", indent + "  ", out)
            return
    out.append(f"{indent}in {where}:")
    out += _show("-", o, indent + "  ")
    out += _show("+", n, indent + "  ")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="the dispatch SHA")
    parser.add_argument("--out", required=True, help="where to write the report")
    args = parser.parse_args()

    base = _git("rev-parse", args.base).decode().strip()
    head = _git("rev-parse", "HEAD").decode().strip()
    own_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    lines = [
        "# levin-phase-floor 09 Part B section 8.2 item 5: AST comparison with docstrings removed",
        "",
        f"script: docs/levin-phase-floor/09/code/scripts/ast_diff.py",
        f"script sha256: {own_sha256}",
        f"base (dispatch SHA): {base}",
        f"HEAD at run: {head}",
        f"python: {sys.version.split()[0]}",
    ]
    for path in FILES:
        old_src = _git("show", f"{base}:{path}")
        new_src = Path(path).read_bytes()
        old_blob = _git("rev-parse", f"{base}:{path}").decode().strip()
        new_blob = _git("hash-object", path).decode().strip()
        old_tree = ast.parse(old_src, filename=f"{base}:{path}")
        new_tree = ast.parse(new_src, filename=path)
        old_docs, new_docs = _docstrings(old_tree), _docstrings(new_tree)
        changed_docs = sorted(
            name
            for name in set(old_docs) | set(new_docs)
            if old_docs.get(name) != new_docs.get(name)
        )
        _strip(old_tree)
        _strip(new_tree)
        equal = ast.dump(old_tree) == ast.dump(new_tree)
        old_scopes, new_scopes = _scopes(old_tree), _scopes(new_tree)

        lines += [
            "",
            f"## {path}",
            f"  blob at base:         {old_blob}",
            f"  blob in working tree: {new_blob}",
            f"  verdict: {'EQUAL' if equal else 'UNEQUAL'} (AST with docstrings removed)",
            f"  docstrings changed: {len(changed_docs)}",
        ]
        for name in changed_docs:
            kind = (
                "added"
                if name not in old_docs
                else "removed" if name not in new_docs else "changed"
            )
            lines.append(f"    - {name} ({kind})")

        differing = []
        for name in [n for n in old_scopes if n not in new_scopes]:
            differing.append(f"  scope removed: {name}")
        for name in [n for n in new_scopes if n not in old_scopes]:
            differing.append(f"  scope added: {name}")
        for name in [n for n in old_scopes if n in new_scopes]:
            o, n = old_scopes[name], new_scopes[name]
            out = []
            if not isinstance(o, ast.Module) and _header(o) != _header(n):
                out.append(
                    f"    the definition's own fields differ (signature, decorators, bases)"
                )
            _diff_block(o.body, n.body, name, "    ", out)
            if out:
                differing.append(f"  scope {name}:")
                differing += out
        lines.append(
            f"  differing nodes, by scope:" if differing else "  differing nodes: none"
        )
        lines += differing

    lines.append("")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
