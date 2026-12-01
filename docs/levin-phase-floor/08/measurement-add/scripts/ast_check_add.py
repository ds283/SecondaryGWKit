"""levin-phase-floor prompt 08, Part A'' (section 9.2.4 item 2): each hybrid checked against VKDV by its AST. New in the
addendum.

For each hybrid of state/variants_add.json: (1) every line of its textual diff against VKDV that is added or removed
carries "prompt 08 addendum" (an added line) or is the line it replaces (a removed line; one per added line except the
constant added); (2) by AST: the hybrid's tree, with its three changes undone (the value condition's last operand
``len(ks_08) >= _V08_VALUE_MIN_KNOTS`` removed; ``_VARIANT_08`` set back to 'VKDV'; the assignment to
``_V08_VALUE_MIN_KNOTS`` removed), dumps equal to VKDV's; and the hybrid differs from VKDV in exactly those three
places (counted). Also VKD against VKDV: their ASTs differ only in the constants ``_VARIANT_08`` and ``_V08_ACTION``.
Writes out/variants/ast_check_add.txt; refuses to overwrite; exits 1 on any failure.
Usage: python -B ast_check_add.py
"""

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_add import ROOT, header_dict  # noqa: E402


def undo(tree):
    changes = 0

    class T(ast.NodeTransformer):
        def visit_BoolOp(self, node):
            nonlocal changes
            self.generic_visit(node)
            last = node.values[-1]
            if (isinstance(node.op, ast.And) and isinstance(last, ast.Compare) and len(last.comparators) == 1
                    and isinstance(last.comparators[0], ast.Name) and last.comparators[0].id == "_V08_VALUE_MIN_KNOTS"
                    and isinstance(last.left, ast.Call) and getattr(last.left.func, "id", None) == "len"
                    and getattr(last.left.args[0], "id", None) == "ks_08" and isinstance(last.ops[0], ast.GtE)):
                changes += 1
                node.values = node.values[:-1]
                if len(node.values) == 1:
                    return node.values[0]
            return node

    tree = T().visit(tree)
    body = []
    for st in tree.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and getattr(st.targets[0], "id", None) == "_V08_VALUE_MIN_KNOTS":
            changes += 1
            continue
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and getattr(st.targets[0], "id", None) == "_VARIANT_08":
            if st.value.value != "VKDV":
                changes += 1
                st.value = ast.Constant("VKDV")
        body.append(st)
    tree.body = body
    return tree, changes


def main():
    out = ROOT / "out" / "variants" / "ast_check_add.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    reg = json.loads((ROOT / "state" / "variants_add.json").read_text())
    vkdv = ast.dump(ast.parse(Path(reg["variants"]["VKDV"]["path"]).read_text()))
    L = [f"# {json.dumps(header_dict(__file__, inputs=[Path(v['path']) for v in reg['variants'].values()]))}"]
    ok = True
    for name, v in reg["variants"].items():
        if v["from"] != "addendum":
            continue
        src = Path(v["path"]).read_text()
        diff = (ROOT / "out" / "variants" / f"{name}.diff").read_text().splitlines()
        plus = [l for l in diff if l.startswith("+") and not l.startswith("+++")]
        minus = [l for l in diff if l.startswith("-") and not l.startswith("---")]
        text_ok = all("prompt 08 addendum" in l for l in plus) and len(plus) == 3 and len(minus) == 2
        tree, n = undo(ast.parse(src))
        ast_ok = ast.dump(tree) == vkdv and n == 3
        ok &= text_ok and ast_ok
        L.append(f"{name}: diff +{len(plus)} -{len(minus)}, every added line marked: {text_ok}; AST with its {n} changes "
                 f"undone equals VKDV's: {ast.dump(tree) == vkdv}; {'PASS' if text_ok and ast_ok else 'FAIL'}")
    t_vkd = ast.parse(Path(reg["variants"]["VKD"]["path"]).read_text())
    for st in t_vkd.body:
        if isinstance(st, ast.Assign) and getattr(st.targets[0], "id", None) == "_VARIANT_08":
            st.value = ast.Constant("VKDV")
        if isinstance(st, ast.Assign) and getattr(st.targets[0], "id", None) == "_V08_ACTION":
            st.value = ast.Constant("DV")
    vkd_ok = ast.dump(t_vkd) == vkdv
    ok &= vkd_ok
    L.append(f"VKD: with _VARIANT_08 and _V08_ACTION set to VKDV's, its AST equals VKDV's: {vkd_ok}")
    L.append("ALL PASS" if ok else "FAILED")
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L[1:]))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
