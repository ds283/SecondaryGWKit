import sqlite3, sys, json
from pathlib import Path
want = [(316227.7660168379, 1e5, 316227.7660168379, 1752542211.3413053), (1e6, 1e5, 1e6, 47846.42586643397)]
def read(primary):
    primary = Path(primary)
    con = sqlite3.connect(f"file:{primary}?immutable=1", uri=True)
    shards = [r[0] for r in con.execute("SELECT filename FROM shards ORDER BY serial")]
    con.close()
    out = {}
    for name in shards:
        con = sqlite3.connect(f"file:{primary.parent / Path(name).name}?immutable=1", uri=True)
        cols = [r[1] for r in con.execute("PRAGMA table_info(QuadSourceIntegral)")]
        tc = [c for c in cols if c.startswith("total")]
        kq = ("(SELECT w.k_inv_Mpc FROM wavenumber_exit_time e JOIN wavenumber w "
              "ON w.serial = e.wavenumber_serial WHERE e.serial = q.{})")
        sql = (f"SELECT {kq.format('k_wavenumber_exit_serial')}, {kq.format('q_wavenumber_exit_serial')}, "
               f"{kq.format('r_wavenumber_exit_serial')}, (SELECT z FROM redshift WHERE serial = q.z_response_serial), "
               + ", ".join(f'q."{c}"' for c in tc) + " FROM QuadSourceIntegral q")
        for row in con.execute(sql):
            if tuple(row[:4]) in want:
                out[repr(tuple(row[:4]))] = {c: (v.hex() if isinstance(v, float) else v) for c, v in zip(tc, row[4:])}
        con.close()
    return out
print(json.dumps({p: read(p) for p in sys.argv[1:]}, indent=1))
