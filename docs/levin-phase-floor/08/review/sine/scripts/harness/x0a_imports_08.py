"""levin-phase-floor prompt 08 section 6, Gate X0's first clause, the files loaded: new in 08, after 07d's
z0a_imports_07d.py (a record, not edited), whose test it keeps; every difference is "prompt 08". The K0 run at the parent
(in h, 2fe8c438, with d4056584's two modules installed) executes 07d's code if: no file of h the K0 workers loaded
differs between the parent d4056584 and h (levin_quadrature.py and QuadSourceIntegral.py are replaced, and so are not
loaded from h); neither of h's own AdaptiveLevin/levin_quadrature.py and ComputeTargets/QuadSourceIntegral.py is among
the files loaded; the variants loaded are the parent's files (90e2cd3a..., 07d's census module, and 33cb161e...); and no
file the K0 workers loaded differs between 07d's census tree 80804e75 and h, but those two (replaced)
(out/x0/x0a_ast.txt: S0' lists CLAUDE.md alone). Read only.

Usage: python -B x0a_imports_08.py RUN_K0_DIR OUT_TXT
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import (H07D_SHA, H_SHA, H_TREE, LQ_SHA256_08PARENT, PARENT_QSI_VARIANT_08, PARENT_SHA_08,  # noqa: E402
                  PARENT_VARIANT_08, QSI_SHA256_08PARENT, header, sha256)

REPLACED = ("AdaptiveLevin/levin_quadrature.py", "ComputeTargets/QuadSourceIntegral.py")


def git_names(a, b):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(H_TREE), "diff", "--name-only", a, b, "--", ".",
                           ":!docs", ":!prompts"], capture_output=True, text=True, check=True).stdout.split()


def main():
    run_dir, out_p = Path(sys.argv[1]), Path(sys.argv[2])
    files = set()
    variants = set()
    qsi_variants = set()
    n_workers = 0
    for wdir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        for line in open(wdir / "emit.jsonl"):
            m = json.loads(line)
            if m["kind"] == "bye":
                n_workers += 1
                for _name, f in m["modules_own_tree"]:
                    files.add(str(Path(f).resolve().relative_to(H_TREE)))
            if m["kind"] == "hello":
                v = m["evidence"].get("variant_06k") or {}
                variants.add((v.get("path"), v.get("sha256_now")))
                q = m["evidence"].get("qsi_variant_08") or {}
                qsi_variants.add((q.get("path"), q.get("sha256_now"), q.get("module_file_is_variant"),
                                  q.get("package_class_from_variant")))
    diff_ph = git_names(PARENT_SHA_08, H_SHA)
    diff_b = git_names(H07D_SHA, H_SHA)
    loaded = files | {"main.py"}
    inter_ph = sorted(set(diff_ph) & loaded)
    inter_b = sorted(set(diff_b) & loaded)
    replaced_loaded = sorted(set(REPLACED) & files)
    variant_ok = variants == {(str(PARENT_VARIANT_08.resolve()), LQ_SHA256_08PARENT)}
    qsi_ok = qsi_variants == {(str(PARENT_QSI_VARIANT_08.resolve()), QSI_SHA256_08PARENT, True, True)}
    ok = not inter_ph and not inter_b and not replaced_loaded and variant_ok and qsi_ok and n_workers > 0
    lines = header(Path(__file__).resolve(), "levin-phase-floor 08: Gate X0 (1), the files of h the K0 workers loaded",
                   [PARENT_VARIANT_08, PARENT_QSI_VARIANT_08])
    lines.append(f"# workers with a bye: {n_workers}; distinct files of h loaded: {len(files)}")
    lines.append(f"# levin_quadrature variants installed (path, sha256 at hello): {sorted(variants)}; the parent's: {variant_ok}")
    lines.append(f"# QuadSourceIntegral variants installed (path, sha256 at hello, module is it, package class from it): "
                 f"{sorted(qsi_variants, key=str)}; the parent's: {qsi_ok}")
    lines.append(f"# h's own {REPLACED} among the files loaded: {replaced_loaded} (none expected)")
    lines.append(f"# git diff --name-only {PARENT_SHA_08[:8]} {H_SHA[:8]} -- . ':!docs' ':!prompts': {diff_ph}")
    lines.append(f"# files both changed (parent to h) and loaded: {inter_ph} (none expected: both modules are replaced)")
    lines.append(f"# git diff --name-only {H07D_SHA[:8]} {H_SHA[:8]} -- . ':!docs' ':!prompts' (07d's census tree to h): "
                 f"{diff_b}; loaded among them: {inter_b} (none expected)")
    lines.append(f"# verdict: {'HOLDS (the code the K0 workers executed is the parent code, and the parent is 07ds)' if ok else 'FAILS'}")
    lines += sorted(files)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines) + "\n")
    print("\n".join(l for l in lines if l.startswith("#")))
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
