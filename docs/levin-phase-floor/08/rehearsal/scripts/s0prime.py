"""levin-phase-floor 08 Part C, prompt section 5 (07d section 5 item 1 with R33 for R32: S0'), and the tree's code
clauses. Prompt 08: after 07d's rehearsal's s0prime.py (06e90fbf), with 08's commits. S0' is unchanged. The tree's
clauses are changed where marked "prompt 08", because 08's code commit 51ed6f69 touches ComputeTargets/
QuadSourceIntegral.py and its tests as well as AdaptiveLevin, and the dispatch 2fe8c438 changes CLAUDE.md after it.

S0' as written: ``git diff --stat 67b5af74 <code commit's parent> -- . ':!docs' ':!prompts'`` lists nothing the build
imports. The code commit is 2e6fee05; its parent is read from git (expected ca1d8cfa). "Nothing the build imports" is
scored as: no listed path is a Python source (``*.py``), ``requirements.txt``, a ``*.toml``, or under ``config/``; the
files listed are recorded, and the dispatch's expectation (``CLAUDE.md`` alone) is recorded beside the verdict.

Also recorded, not part of S0': the code commit's diff outside docs and prompts (expected: only
AdaptiveLevin/levin_quadrature.py and AdaptiveLevin/tests/); the dispatch SHA's diff from the code commit outside docs
and prompts (expected empty); R32's tree cc3368ce to the dispatch under ComputeTargets, ObjectFactories,
LiouvilleGreen, RunDrivers, main.py, tools, config, CosmologyModels, requirements.txt (expected empty); the SHA-256 of
the tree's levin_quadrature.py (expected 90e2cd3a...).

Git is read with --no-optional-locks only. Writes OUT (argv[1]) as JSON with this script's SHA-256 and the tree's
HEAD. Exit 0 iff S0' holds and the tree clauses hold.
Usage: python -B s0prime.py OUT
"""

import datetime
import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

W = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43")  # prompt 08
DISPATCH = "2fe8c438e754b73642c482762c6b0c369f0c2a59"  # prompt 08
# prompt 08: the parent rehearsal's code (R33, 2e6fee05) and 08's code commit (51ed6f69); the names are kept.
CODE07B = "2e6fee05"
CODE07C = "51ed6f69"
PARENT_EXPECTED = "d4056584"
R31_TREE = "80804e75"  # prompt 08: R33's tree
LQ_SHA = "b472367dfadb6e03f792fa8a5527ee8f67fcac3a007d49bee023592609b9e194"  # prompt 08
QSI_SHA = "9bf305e2a2cc18b20649a867cf7fe83171610fefb1d35c6b4f884d42adb31923"  # prompt 08
# prompt 08: the code commit's files outside docs and prompts, as the dispatch states them.
CODE_FILES_08 = ["AdaptiveLevin/levin_quadrature.py", "ComputeTargets/QuadSourceIntegral.py"]
CODE_TEST_DIRS_08 = ["AdaptiveLevin/tests/", "ComputeTargets/tests/"]
PATHSPEC = ["--", ".", ":!docs", ":!prompts"]
# prompt 08: ComputeTargets is taken out (QuadSourceIntegral.py moves at the code commit) and checked apart, outside
# its tests; runregistrykit.toml is added.
BUILD_PATHS = ["ObjectFactories", "LiouvilleGreen", "RunDrivers", "main.py", "tools", "config",
               "CosmologyModels", "requirements.txt", "runregistrykit.toml"]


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
    parent = git("rev-parse", f"{CODE07C}^").strip()
    full07b = git("rev-parse", CODE07B).strip()
    res["code_commit"] = git("rev-parse", CODE07C).strip()
    res["code_commit_parent"] = parent
    res["parent_is_expected"] = parent.startswith(PARENT_EXPECTED)
    # S0' exactly as section 5 item 1 writes it.
    res["s0prime_command"] = f"git diff --stat {CODE07B} {parent[:8]} -- . ':!docs' ':!prompts'"
    res["s0prime_stat"] = git("diff", "--stat", full07b, parent, *PATHSPEC)
    names = [l for l in git("diff", "--name-only", full07b, parent, *PATHSPEC).splitlines() if l]
    imported = [n for n in names if imported_by_build(n)]
    res["s0prime"] = {
        "files": names,
        "files_the_build_imports": imported,
        "only_CLAUDE_md_as_the_dispatch_expects": names == ["CLAUDE.md"],
        "holds": imported == [],
    }
    # The tree's clauses (recorded beside S0').
    res["code_commit_stat"] = git("diff", "--stat", parent, CODE07C, *PATHSPEC)
    cfiles = [l for l in git("diff", "--name-only", parent, CODE07C, *PATHSPEC).splitlines() if l]
    res["code_commit_files"] = cfiles
    res["after_code_commit_stat"] = git("diff", "--stat", CODE07C, DISPATCH, *PATHSPEC)
    res["r31_tree_to_dispatch_build_paths_stat"] = git("diff", "--stat", R31_TREE, DISPATCH, "--", *BUILD_PATHS)
    # prompt 08: the dispatch's diff from the code commit (expected: CLAUDE.md only), and R33's tree to the dispatch
    # under ComputeTargets outside its tests (expected: QuadSourceIntegral.py only).
    afiles = [l for l in git("diff", "--name-only", CODE07C, DISPATCH, *PATHSPEC).splitlines() if l]
    res["after_code_commit_files"] = afiles
    ctfiles = [l for l in git("diff", "--name-only", R31_TREE, DISPATCH, "--", "ComputeTargets",
                              ":!ComputeTargets/tests").splitlines() if l]
    res["r31_tree_to_dispatch_computetargets_nontest_files"] = ctfiles
    qsi = sha(W / "ComputeTargets/QuadSourceIntegral.py")
    lq = sha(W / "AdaptiveLevin/levin_quadrature.py")
    res["tree"] = {
        "head_is_dispatch": head == DISPATCH,
        # prompt 08: the code commit touches levin_quadrature.py, QuadSourceIntegral.py and tests only.
        "code_commit_touches_only_levin_quadrature_quadsourceintegral_and_tests": all(
            f in CODE_FILES_08 or any(f.startswith(d) for d in CODE_TEST_DIRS_08) for f in cfiles
        ),
        "after_code_commit_only_CLAUDE_md": afiles in ([], ["CLAUDE.md"]),  # prompt 08
        "r31_tree_to_dispatch_build_paths_empty": res["r31_tree_to_dispatch_build_paths_stat"] == "",
        "r31_tree_to_dispatch_computetargets_only_quadsourceintegral": ctfiles == ["ComputeTargets/QuadSourceIntegral.py"],  # prompt 08
        "levin_quadrature_sha256": lq,
        "levin_quadrature_expected": lq == LQ_SHA,
        "quadsourceintegral_sha256": qsi,  # prompt 08
        "quadsourceintegral_expected": qsi == QSI_SHA,  # prompt 08
    }
    res["tree"]["holds"] = all(
        v for k, v in res["tree"].items() if k not in ("levin_quadrature_sha256", "quadsourceintegral_sha256")
    )
    res["holds"] = res["parent_is_expected"] and res["s0prime"]["holds"] and res["tree"]["holds"]
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("wrote", out, sha(out))
    return 0 if res["holds"] else 1


if __name__ == "__main__":
    sys.exit(main())
