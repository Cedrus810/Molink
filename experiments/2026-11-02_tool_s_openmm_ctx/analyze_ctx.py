"""nsys sqlite of the OpenMM-context Tool S path: contexts used by kernels, step period, and GPU idle right before
gatherKernel / right after scatterKernel (compare experiments/2026-11-02_tool_s_nsys/analyze_gaps.py, 108 / 107 us).
Usage: python analyze_ctx.py <dhfr_mixed_tool_s.sqlite>"""
import sqlite3, statistics, sys

db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id, value from StringIds"))
k = [(s, e, names.get(n, "?"), c) for s, e, n, c in
     db.execute("select start, end, shortName, contextId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
print("kernel contexts:", sorted({x[3] for x in k}))
before, after = [], []
for i, (s, e, n, c) in enumerate(k):
    if n.startswith("gatherKernel") and i > 0:
        before.append(s - max(x[1] for x in k[max(0, i - 50):i]))
    if n.startswith("scatterKernel") and i + 1 < len(k):
        after.append(k[i + 1][0] - e)
starts = [s for s, e, n, c in k if n == "integrateLangevinMiddlePart1"]
period = [(b - a) / 1e3 for a, b in zip(starts, starts[1:])][200:]
for label, v in (("idle before gather (us)", [x / 1e3 for x in before][200:]),
                 ("idle after scatter (us)", [x / 1e3 for x in after][200:]), ("step period (us)", period)):
    if v:
        print(f"{label}: n={len(v)} median={statistics.median(v):.1f}")
