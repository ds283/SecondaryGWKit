"""08 Part B review: which top-level functions and assignments of levin_quadrature.py changed (AST, docstrings removed)."""
import ast, sys
def strip(node):
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return node
def defs(path):
    t = strip(ast.parse(open(path).read()))
    out = {}
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = ast.dump(n)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            tg = n.targets if isinstance(n, ast.Assign) else [n.target]
            for x in tg:
                if isinstance(x, ast.Name):
                    out[x.id] = ast.dump(n.value) if n.value else ""
    return out
p, c = defs(sys.argv[1]), defs(sys.argv[2])
print("removed:", sorted(set(p) - set(c)))
print("added:", sorted(set(c) - set(p)))
print("changed:", sorted(k for k in set(p) & set(c) if p[k] != c[k]))
