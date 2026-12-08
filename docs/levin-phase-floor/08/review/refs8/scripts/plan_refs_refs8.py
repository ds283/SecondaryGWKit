"""levin-phase-floor prompt 08, refs8: 07d refs7's scripts/plan_refs_refs7.py (copied byte for byte into
scripts/from_07d_refs7/) copied, changed only where marked "refs8": TREE is this worktree (lpf08-2fe8c43 at 2fe8c438;
the tool is the same file, d37e633b..., checked by leafref_refs8.py and one_reading_07d.py); the captures are
out/capture_refs8.json (each checked against 08's census); the integrands are out/refs/inputs_r8.json's (54, one per
integrand, state/grouping_refs8.json); the projection out/refs/refs_projection_refs8.json; Route B's command is
leafref_refs8.py; the label is ``refs8``; the backstop is 14,400 s (the coordinator's word; the projection is 9,636 s,
refs7's 7,200 s would stop it); the QAWO readings the projection drops (refs7's 30-minute rule, unchanged) are recorded
in the plan under ``qawo_dropped``; the title names refs8. refs7's text follows.

levin-phase-floor prompt 07d, refs7: 07d Part A's scripts/plan_refs_07d.py (a record; copied unchanged into
scripts/from_07d_measurement/) copied, changed only where marked "refs7": TREE is this worktree (80804e75; Part A's
49ce9642 has been removed; the tool is the same file); the integrands are out/refs/inputs_r7.json's, the projection
out/refs/refs_projection_refs7.json; a fccsplit spec's capture is the call's entry in out/capture_refs7.json (Part A:
its replay manifest); Route B's command is leafref_refs7.py; the plan's label is ``refs7``; and the backstop is the
brief's 2 h limit, 7,200 s from the plan (Part A: its start + 34.5 h, less now). The readings and their arguments are
Part A's: split FCC at resolutions 1 and 2 in one command, QAWO at each resolution the projection keeps, two workers
each, three commands at a time, longest projected first. 07d Part A's text follows.

levin-phase-floor prompt 07d Part A, section 2.6: the readings plan for (Ra) and (Rt), fixed before any reading. New in
07d, after 07c Part A's plan_refs_07c.py.

Per integrand of out/refs/inputs_ra.json and inputs_rt.json, the readings out/refs/refs_projection_07d.json plans
(state/refs_rule_calls_07d.txt, fixed at 10:37:01Z):
- Route A: one_reading_07d.py (07c's one_reading.py, copied) FCC at resolutions 1 and 2, and QAWO at each resolution the
  projection keeps, each a command of its own, two workers, on the integrand's pickle (state/refs/inputs/<key>.pkl);
- Route B: leafref_07d.py (07c's leafref_07c.py, copied) on the call's whole span as one span (points: its two ends),
  ``--split-ratio 1.8``, resolutions 1 and 2 in one command, two workers, on the replay manifest's capture of the call
  (no rtol override: the integrand does not depend on it); and QAWO (one_reading_07d.py) where kept.
Readings run three at a time (six worker processes, nothing else running), longest projected first. The backstop is
Part A's start (state/started_utc.txt) + 36 h - 1.5 h, less now, with ``backstop_divisor`` 3 (run_07d.py), 07c's
plan_refs2's form. Writes state/refs/specs/<key>.json and state/plan_refs.json (refusing to overwrite).
Usage: PYTHONPATH=<tree>:<scripts> python -B plan_refs_07d.py
"""

import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prov import header, sha256  # noqa: E402

TREE = "/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43"  # refs8 (refs7: -lpf07d-80804e7)  # refs7 (Part A: -lpf07d-49ce964, removed)
PY = "/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python"


def main():
    plan_p = ROOT / "state" / "plan_refs.json"
    if plan_p.exists():
        raise SystemExit(f"{plan_p} exists")
    caps = json.loads((ROOT / "out" / "capture_refs8.json").read_text())  # refs8  # refs7: x1_capture_refs7.py's captures
    man = {f"d:{c['sid']}": dict(c, path=str(Path(c['dir']) / c['pickle'])) for c in caps if c['capture_matches_census']}  # refs7
    proj_p = ROOT / "out" / "refs" / "refs_projection_refs8.json"  # refs8  # refs7
    proj = json.loads(proj_p.read_text())["calls"]
    ins = {}
    for s in ("r8",):  # refs8  # refs7 (Part A: ("ra", "rt"))
        ins |= json.loads((ROOT / "out" / "refs" / f"inputs_{s}.json").read_text())["inputs"]
    import ray.cloudpickle as cp

    specd = ROOT / "state" / "refs" / "specs"
    specd.mkdir(parents=True, exist_ok=True)
    readd = ROOT / "out" / "refs" / "readings"
    readd.mkdir(parents=True, exist_ok=True)
    pp = f"{TREE}:{HERE}"
    jobs = []
    for key, e in sorted(ins.items()):
        pr = proj[key]
        pk = e["pickle"]
        rec = cp.loads(Path(pk).read_bytes())

        def one(impl, r):
            return {"name": f"{key}-{impl}-r{r}", "pythonpath": pp, "requires": pk,
                    "projected_s": pr["projection"][f"{impl}_r{r}"]["with_margin_s"],
                    "argv": [PY, "-B", str(HERE / "one_reading_07d.py"), pk, impl, str(r), str(readd / f"{key}-{impl}-r{r}.json"),
                             "--sid", key, "--unit", e["unit"], "--index", str(e["index"]), "--rtol", str(e["rtol"]),
                             "--workers", "2"]}

        if e["route"] == "A":
            jobs += [one("fcc", 1), one("fcc", 2)]
        else:
            c = man[f"d:{e['sid']}"]
            a, b = rec["x_span"]
            spec = {"sid": key, "capture": {"path": c["path"], "offset": c["offset"], "length": c["length"], "sha256": c["sha256"],
                                            "override": None},
                    "spans": [[float(a).hex(), float(b).hex()]], "points": [float(a).hex(), float(b).hex()]}
            sp = specd / f"{key}.json"
            if sp.exists():
                raise SystemExit(f"{sp} exists")
            sp.write_text(json.dumps(spec, indent=1))
            jobs.append({"name": f"{key}-fccsplit", "pythonpath": pp, "requires": str(sp),
                         "projected_s": pr["projection"]["fccsplit_r1"]["with_margin_s"] + pr["projection"]["fccsplit_r2"]["with_margin_s"],
                         "argv": [PY, "-B", str(HERE / "leafref_refs8.py"), str(sp), str(readd / f"{key}-fccsplit.json"),  # refs8: leafref_refs8.py  # refs7: leafref_refs7.py (Part A: leafref_07d.py)
                                  "--workers", "2", "--split-ratio", "1.8"]})
        for q in pr["readings"]:
            if q.startswith("qawo"):
                jobs.append(one("qawo", int(q[-1])))
    jobs.sort(key=lambda j: -j["projected_s"])
    backstop = 14400.0  # refs8: the coordinator's word (refs7: 7200.0)  # refs7: the brief's 2 h limit (Part A: its start + 34.5 h, less now)
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08 refs8: the readings plan", [proj_p])  # refs7: the title; refs8: the title
    plan = {"label": "refs8", "qawo_dropped": {k: {"dropped": v["dropped"], "dropped_s": v["dropped_s"]} for k, v in proj.items() if v["dropped"]},  # refs8
             "header": hdr, "backstop_s": backstop, "backstop_divisor": 3, "check_after_s": 1800.0,  # refs7: the label (Part A: refs)
            "stages": [{"name": "readings", "max_parallel": 3, "jobs": jobs}]}
    plan_p.write_text(json.dumps(plan, indent=1))
    tot = sum(j["projected_s"] for j in jobs)
    print(f"{len(jobs)} commands over {len(ins)} integrands; projected job wall {tot:.0f} s; three at a time x1.2: "
          f"{tot / 3 * 1.2 / 3600:.2f} h; backstop {backstop:.0f} s")
    print(f"wrote {plan_p} {sha256(plan_p)}")


if __name__ == "__main__":
    main()
