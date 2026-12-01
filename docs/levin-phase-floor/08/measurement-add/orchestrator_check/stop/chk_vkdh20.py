"""08 Part A'' stop, orchestrator check A''.3 item 4 (second half): R2-28 (a2_R_c-1e-7-0-13757-5) re-run under
VKDH20 with the agent's knots, compared by hex with the agent's record. Read-only, from stdin, cwd the worktree."""
import json
import sys
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08")
A, ADD = M / "measurement", M / "measurement-add"
sys.path.insert(0, str(A / "scripts"))
import variant_loader as VL  # noqa: E402

vj = json.loads((ADD / "state" / "variants_add.json").read_text())["variants"]["VKDH20"]
LQ = VL.install(Path(vj["path"]), vj["sha256"], "chk_VKDH20")
import a2_loader_08 as A2L  # noqa: E402

RP = A2L.load("replay_07d")
n = "a2_R_c-1e-7-0-13757-5.json"
rec_v = json.loads((ADD / "out" / "replays" / "VKDH20" / n).read_text())
rec = RP.load_capture(rec_v["capture"])
kw = dict(rec["kw"])
fx = lambda x: float.fromhex(x) if isinstance(x, str) else float(x)  # noqa: E731
kw["rtol"], kw["atol"] = fx(rec_v["rtol"]), fx(rec_v["atol"])
kn = json.loads((ADD / "state" / "knots" / n).read_text())["knots"]
kn = kn if isinstance(kn, list) else json.loads(kn.replace("'", '"'))
kw["knots"] = [float.fromhex(k) for k in kn]
r = LQ.adaptive_levin_sincos(rec["x_span"], rec["f"], rec["theta"], **kw)
got = {"value": float.hex(r["value"]), "abserr": float.hex(r["abserr"]), "converged": bool(r["converged"]),
       "num_regions": int(r["num_regions"]), "max_depth": int(max(x.depth for x in r["regions"]))}
want = {k: rec_v["replay"][k] for k in got}
print("VKDH20 module sha", vj["sha256"][:8], "| mine", got, "| equal", got == want,
      "| num_08", {k: r[k] for k in r if k.startswith("num_08")} == {k: int(fx(x)) for k, x in rec_v["extra_08"].items()})
