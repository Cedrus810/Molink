"""GPU idle around the Tool S force path (nsys sqlite, DHFR mixed): for every step, the gap from the last
kernel before gather to gather start, and from scatter end to the next kernel; plus the contexts involved.
Usage: python analyze_gaps.py <dhfr_mixed_tool_s.sqlite>"""
import sqlite3, statistics, sys

db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select start, end, shortName, contextId, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
k = [(s, e, names.get(n, "?"), c, st) for s, e, n, c, st in rows]
before, after, inside, ctx = [], [], [], set()
# Kokkos kernels all share the short name cuda_parallel_launch_local_memory: gather is the one right before
# harmonic_forces_kernel (Tool S module), scatter the one right after reduce_energy_kernel.
K = "cuda_parallel_launch_local_memory"
for i, (s, e, n, c, st) in enumerate(k):
    if n == K and i > 0 and i + 1 < len(k) and k[i + 1][2] == "harmonic_forces_kernel":
        prev_end = max(x[1] for x in k[max(0, i - 50):i])
        before.append(s - prev_end)
        j = i + 1
        while j < len(k) and not (k[j][2] == K and k[j - 1][2] == "reduce_energy_kernel"):
            j += 1
        if j + 1 < len(k):
            after.append(k[j + 1][0] - k[j][1])
            inside.append(k[j][1] - s)
            ctx.add((c, k[j + 1][3]))
    if n == K and i > 0 and k[i - 1][2] == "reduce_energy_kernel":
        pass
tail = lambda v: v[len(v) // 3:]   # drop warm-up
for label, v in (("idle before gather (us)", before), ("gather..scatter span (us)", inside), ("idle after scatter (us)", after)):
    v = tail(v)
    print(f"{label}: n={len(v)} median={statistics.median(v)/1e3:.1f} p10={sorted(v)[len(v)//10]/1e3:.1f} p90={sorted(v)[9*len(v)//10]/1e3:.1f}")
print("contexts (tool_s kernel ctx, next kernel ctx):", sorted(ctx)[:5])
print("all kernel contexts:", sorted({x[3] for x in k}))
