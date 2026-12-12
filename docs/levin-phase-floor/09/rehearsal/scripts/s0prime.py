"""levin-phase-floor 09 Part C, prompt sections 4, 8.3 (P1) and 8.5 (S0'), and the tree's code clauses. Prompt 09:
after 08's rehearsal's s0prime.py (2481fdbb), with 09's commits, and with S0' in section 8.5's AST form, changed where
marked "prompt 09".

prompt 09: S0' as section 8.5 writes it. R34 was built at 2fe8c438, whose code is 51ed6f69's. Part B's parent is
0f4f04df. ``git diff --stat 2fe8c438 0f4f04df -- . ':!docs' ':!prompts'`` lists AdaptiveLevin/levin_quadrature.py,
ComputeTargets/QuadSourceIntegral.py, ComputeTargets/phase_groups.py, ComputeTargets/tests/test_phase_groups.py and
CLAUDE.md (08a-08c's text changes). S0' is the AST form of that diff. With docstrings removed (the first statement of a
module, class or function body when it is a string constant):
  - three of the four Python files are equal (ast.dump, no attributes);
  - levin_quadrature.py is equal once every string constant is masked, and every string that differs is inside an
    argument of a ``ValueError(...)`` or a ``_logger.warning(...)`` call, and nowhere else;
  - nothing else is listed but CLAUDE.md, which the build does not import.

Also recorded (the tree's clauses, prompt 09): the tree's HEAD is the dispatch 9ac989ae; the code commit 5573c5e8's parent
is 0f4f04df; the code commit's files outside docs and prompts are section 8.2's (Quadrature/simple_quadrature.py,
ComputeTargets/QuadSourceIntegral.py, ObjectFactories/QuadSourceIntegral.py, config/defaults.py) and tests; the dispatch's
diff from the code commit outside docs and prompts is empty; R34's tree 2fe8c438 to the dispatch under the build's paths
lists only S0''s files and the code commit's; the tree is clean; and the SHA-256 of the four code files of 8.2 at the tree.

Git is read with --no-optional-locks only. Writes OUT (argv[1]) as JSON with this script's SHA-256 and the tree's HEAD.
Exit 0 iff S0' holds and the tree clauses hold.
Usage: python -B s0prime.py OUT
"""

import ast
import datetime
import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

W = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf09-9ac989a")  # prompt 09
DISPATCH = "9ac989aed"  # prompt 09
R34_TREE = "2fe8c438"  # prompt 09: R34's build tree (code 51ed6f69)
CODE09 = "5573c5e8"  # prompt 09: Part B
PARENT_EXPECTED = "0f4f04df"  # prompt 09
PATHSPEC = ["--", ".", ":!docs", ":!prompts"]
# prompt 09: section 8.5's list, and its split
S0_FILES = sorted([
    "AdaptiveLevin/levin_quadrature.py",
    "CLAUDE.md",
    "ComputeTargets/QuadSourceIntegral.py",
    "ComputeTargets/phase_groups.py",
    "ComputeTargets/tests/test_phase_groups.py",
])
S0_EQUAL = ["ComputeTargets/QuadSourceIntegral.py", "ComputeTargets/phase_groups.py",
            "ComputeTargets/tests/test_phase_groups.py"]
S0_MASKED = "AdaptiveLevin/levin_quadrature.py"
# prompt 09: section 8.2's code files; the tests are under ComputeTargets/tests and ObjectFactories/tests
CODE_FILES_09 = ["Quadrature/simple_quadrature.py", "ComputeTargets/QuadSourceIntegral.py",
                 "ObjectFactories/QuadSourceIntegral.py", "config/defaults.py"]
CODE_TEST_DIRS_09 = ["ComputeTargets/tests/", "ObjectFactories/tests/"]
BUILD_PATHS = ["AdaptiveLevin", "ComputeTargets", "ObjectFactories", "LiouvilleGreen", "Quadrature", "RunDrivers",
               "main.py", "tools", "config", "CosmologyModels", "Datastore", "MetadataConcepts", "Units",
               "requirements.txt", "runregistrykit.toml"]  # prompt 09


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(
        ["git", "--no-optional-locks", *a], cwd=W, capture_output=True, text=True, check=True
    ).stdout


def imported_by_build(path):
    return path.endswith(".py") or path.endswith(".toml") or path == "requirements.txt" or path.startswith("config/")


# ---- prompt 09: the AST form of S0' ----
def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
    return tree


def parse_at(rev, path):
    return strip_docstrings(ast.parse(git("show", f"{rev}:{path}")))


def mask_strings(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = "<str>"
    return tree


def call_name(node):
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        return f"{f.value.id}.{f.attr}"
    return None


def differing_strings(ta, tb):
    """Walk two trees of equal masked shape in step; return every pair of string constants that differ, each with the
    names of the calls it sits inside (innermost first) and whether it is in their arguments."""
    out = []

    def walk(a, b, calls):
        assert type(a) is type(b), (type(a), type(b))
        if isinstance(a, ast.Constant) and isinstance(a.value, str):
            if a.value != b.value:
                out.append({"line_a": a.lineno, "line_b": b.lineno, "a": a.value, "b": b.value, "calls": list(calls)})
            return
        here = calls
        if isinstance(a, ast.Call):
            here = [call_name(a)] + calls
        for (fa, va), (fb, vb) in zip(ast.iter_fields(a), ast.iter_fields(b)):
            assert fa == fb
            if isinstance(a, ast.Call) and fa == "func":
                walk_any(va, vb, calls)  # the callee itself is not "inside" the call's arguments
            else:
                walk_any(va, vb, here)

    def walk_any(va, vb, calls):
        if isinstance(va, ast.AST):
            walk(va, vb, calls)
        elif isinstance(va, list):
            assert len(va) == len(vb)
            for x, y in zip(va, vb):
                walk_any(x, y, calls)

    walk(ta, tb, [])
    return out


def s0_ast(parent):
    res = {}
    for p in S0_EQUAL:
        da = ast.dump(parse_at(R34_TREE, p), include_attributes=False)
        db = ast.dump(parse_at(parent, p), include_attributes=False)
        res[p] = {"equal_without_docstrings": da == db}
    ta, tb = parse_at(R34_TREE, S0_MASKED), parse_at(parent, S0_MASKED)
    equal_unmasked = ast.dump(ta, include_attributes=False) == ast.dump(tb, include_attributes=False)
    diffs = differing_strings(ta, tb)
    ma = ast.dump(mask_strings(parse_at(R34_TREE, S0_MASKED)), include_attributes=False)
    mb = ast.dump(mask_strings(parse_at(parent, S0_MASKED)), include_attributes=False)
    allowed = {"ValueError", "_logger.warning"}
    for d in diffs:
        d["innermost_call"] = d["calls"][0] if d["calls"] else None
        d["in_allowed_call"] = bool(d["calls"]) and d["calls"][0] in allowed
    res[S0_MASKED] = {
        "equal_without_docstrings": equal_unmasked,
        "equal_with_strings_masked": ma == mb,
        "differing_strings": len(diffs),
        "differing_strings_by_innermost_call": {
            k: sum(1 for d in diffs if d["innermost_call"] == k) for k in sorted({str(d["innermost_call"]) for d in diffs})
        },
        "every_differing_string_in_ValueError_or__logger_warning": all(d["in_allowed_call"] for d in diffs),
        "strings": diffs,
    }
    res["holds"] = (all(res[p]["equal_without_docstrings"] for p in S0_EQUAL)
                    and res[S0_MASKED]["equal_with_strings_masked"]
                    and res[S0_MASKED]["every_differing_string_in_ValueError_or__logger_warning"])
    return res
# ---- end prompt 09 ----


def main():
    out = Path(sys.argv[1])
    head = git("rev-parse", "HEAD").strip()
    res = {
        "header": {
            "script": __file__,
            "script_sha256": sha(__file__),
            "host": socket.gethostname(),
            "tree": str(W),
            "tree_head": head,
            "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    }
    parent = git("rev-parse", f"{CODE09}^").strip()
    res["code_commit"] = git("rev-parse", CODE09).strip()
    res["code_commit_parent"] = parent
    res["parent_is_expected"] = parent.startswith(PARENT_EXPECTED)
    # prompt 09: S0' as section 8.5 writes it.
    res["s0prime_command"] = f"git diff --stat {R34_TREE} {parent[:8]} -- . ':!docs' ':!prompts'"
    res["s0prime_stat"] = git("diff", "--stat", R34_TREE, parent, *PATHSPEC)
    names = sorted(l for l in git("diff", "--name-only", R34_TREE, parent, *PATHSPEC).splitlines() if l)
    imported = [n for n in names if imported_by_build(n)]
    ast_res = s0_ast(parent)
    res["s0prime"] = {
        "files": names,
        "files_as_section_8_5_lists": names == S0_FILES,
        "files_the_build_imports": imported,
        "ast": ast_res,
        "holds": names == S0_FILES and ast_res["holds"],
    }
    # The tree's clauses (recorded beside S0'), prompt 09.
    res["code_commit_stat"] = git("diff", "--stat", parent, CODE09, *PATHSPEC)
    cfiles = [l for l in git("diff", "--name-only", parent, CODE09, *PATHSPEC).splitlines() if l]
    res["code_commit_files"] = cfiles
    afiles = [l for l in git("diff", "--name-only", CODE09, DISPATCH, *PATHSPEC).splitlines() if l]
    res["after_code_commit_files"] = afiles
    bfiles = [l for l in git("diff", "--name-only", R34_TREE, DISPATCH, "--", *BUILD_PATHS).splitlines() if l]
    res["r34_tree_to_dispatch_build_paths_files"] = bfiles
    status = git("status", "--short", "--ignored")
    res["tree"] = {
        "head_is_dispatch": head.startswith(DISPATCH),
        "clean_with_ignored": status == "",
        "code_commit_touches_only_section_8_2_files_and_tests": all(
            f in CODE_FILES_09 or any(f.startswith(d) for d in CODE_TEST_DIRS_09) for f in cfiles
        ),
        "after_code_commit_empty": afiles == [],
        "r34_tree_to_dispatch_build_paths_only_s0_and_code_commit_files": set(bfiles) <= set(S0_FILES) | set(cfiles),
    }
    res["tree"]["holds"] = all(res["tree"].values())
    res["tree"]["code_file_sha256"] = {f: sha(W / f) for f in CODE_FILES_09 + [S0_MASKED]}
    res["holds"] = res["parent_is_expected"] and res["s0prime"]["holds"] and res["tree"]["holds"]
    out.write_text(json.dumps(res, indent=1))
    short = json.loads(json.dumps(res))
    for d in short["s0prime"]["ast"][S0_MASKED]["strings"]:
        d["a"], d["b"] = d["a"][:60], d["b"][:60]
    print(json.dumps(short, indent=1))
    print("wrote", out, sha(out))
    return 0 if res["holds"] else 1


if __name__ == "__main__":
    sys.exit(main())
