"""写 200 行(两个文件交替,同 states.csv + events.csv)到 NFS 上的 out/:每行开关一次文件(旧)对整段只打开一次(新,每 100 行落盘一次)。"""
import os, sys, time
sys.path.insert(0, "<repo>")
from molink.rows import Rows
D = os.path.dirname(os.path.abspath(__file__)) + "/out/"; row = "x" * 400 + "\n"
for rep in range(2):
    P = [D + f"rows_{k}.tmp" for k in "ab"]
    t = time.perf_counter()
    for i in range(100):
        for p in P:
            with open(p, "a") as fh: fh.write(row)
    old = time.perf_counter() - t; t = time.perf_counter(); R = [Rows(p) for p in P]
    for i in range(100):
        [r.write(row) for r in R]
        if i % 50 == 49: [r.sync() for r in R]
    [r.close() for r in R]; new = time.perf_counter() - t
    print(f"200 rows: open per row {old * 1e3:.0f} ms ({old * 5:.2f} ms/row), one open file {new * 1e3:.1f} ms ({new * 5:.3f} ms/row)", flush=True); [os.remove(p) for p in P]
