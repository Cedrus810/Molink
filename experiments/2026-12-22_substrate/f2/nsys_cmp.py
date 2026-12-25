"""从 nsys sqlite 取每次力评估里各模块 kernel 的跨度(第一个 kernel 开始到最后一个结束),与 getModuleTimings 比。nsys_cmp.py <sqlite> <json>"""
import json, sqlite3, statistics, sys
db = sqlite3.connect(sys.argv[1])
rows = db.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.demangledName").fetchall()
try:  # XLA 把 kernel 收进 CUDA graph 执行时,nsys 只记整张图
    rows += [(a, b, "cuda_graph") for a, b in db.execute("select start, end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE")]
except sqlite3.OperationalError:
    pass
rows.sort()
memset = sorted(db.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMSET"))  # 反向实例先清零累加器
fw = [i for i, r in enumerate(rows) if "flag_kernel" in r[2]]
spans = {0: [], 1: [], 2: []}
for a, b in list(zip(fw, fw[1:]))[-300:]:
    ev = rows[a:b]
    nm = [r[2].split("(")[0] for r in ev]
    w = next((i for i, x in enumerate(nm) if "write_kernel" in x), None)
    p = next((i for i, x in enumerate(nm) if "backward_kernel" in x), None)
    q = next((i for i, x in enumerate(nm) if "backward_finish" in x), None)
    if None in (w, p, q) or p <= w + 1:
        continue
    model = ev[w + 1:p]
    spans[0].append((ev[w][1] - ev[0][0]) / 1e3)
    spans[1].append((max(r[1] for r in model) - min(r[0] for r in model)) / 1e3)
    t0 = max(r[1] for r in model)
    first = min([x[0] for x in memset if t0 <= x[0] < ev[p][0]] + [ev[p][0]])
    spans[2].append((ev[q][1] - first) / 1e3)
t = json.load(open(sys.argv[2]))[0]
print(f"{len(spans[1])} evaluations with model kernels; one evaluation:", [r[2].split("(")[0][-40:] for r in rows[fw[-2]:fw[-1]]])
for m in t["modules"]:
    k = statistics.median(spans[m["module"]]) if spans[m["module"]] else float("nan")
    print(f"module {m['module']}: events (median) {m["time_us"]["median"]:.1f} us, nsys kernel span {k:.1f} us ({100 * (m["time_us"]["median"] / k - 1):+.1f}%)")
