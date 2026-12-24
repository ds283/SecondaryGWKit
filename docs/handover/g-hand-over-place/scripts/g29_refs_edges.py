"""handover prompt 29, section 3.5's projection: the edges and the span of each of the 32 calls, built, not read. -> out/refs_edges.json"""
import json
import g29_refs_build as B

out = {}
for b, ng, s in B.POINTS:
    for g in B.LABELS:
        c = B.call(b, ng, s, 980.0, g)
        e, src = B.edges_of(c)
        out[f"b={b:g}|NG={ng:g}|{s}|{g}"] = dict(n_edges=len(e), span=[float(v) for v in c["x_span"]], source=src["source"])
        print(b, ng, s, g, len(e), out[f"b={b:g}|NG={ng:g}|{s}|{g}"]["span"], flush=True)
B.C.write_json(B.X.HERE.parent / "out/refs_edges.json", out)
