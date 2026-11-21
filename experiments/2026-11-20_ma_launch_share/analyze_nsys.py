"""M-A 第 0 步：从现有 nsys sqlite（只读）算 MOLINK 模块每步的发射开销占比。

数据：openmm-ES experiments/2026-11-10_molink_perf/run_fulda_v2/nsys/<case>.sqlite（5090，DHFR 23,558 原子，mixed，
预热 200 步 + 1000 步，LangevinMiddle）。只取最后 1000 步（按 integrateLangevinMiddlePart1 的开始时刻分步）。

每步算：
  wall      相邻两步 Part1 开始时刻之差（GPU 时间轴）
  busy      该步内全部 kernel 区间的并集长度
  idle      wall - busy（GPU 空闲）
  mk_gpu    MOLINK kernel 的 GPU 时间之和
  mk_launch MOLINK kernel 对应的发射 API（按 correlationId 关联）的 CPU 时间之和
  mm_launch OpenMM kernel 的发射 API CPU 时间之和
  sync      cuEventSynchronize 的 CPU 时间之和
  mk_gap    从 MOLINK 第一个 kernel 开始到最后一个 kernel 结束这段里，GPU 的空闲时间
用法: python3 analyze_nsys.py <sqlite> [...]
"""
import sqlite3
import sys

MOLINK = {"gatherKernel", "scatterKernel", "hydKernel", "hydSoluteKernel", "pairForceKernel",
          "geomBiasKernel", "pairReduceKernel", "msdKernel"}


def union_len(iv):
    iv = sorted(iv)
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


def analyze(path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(c.execute("select id, value from StringIds"))
    ks = [(s, e, names[n], cid) for s, e, n, cid in
          c.execute("select start, end, shortName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
    rt = {cid: (s, e, names[n]) for s, e, n, cid in
          c.execute("select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME")}
    syncs = [(s, e) for s, e in c.execute(
        "select r.start, r.end from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId "
        "where s.value like 'cuEventSynchronize%' order by r.start")]
    p1 = [s for s, e, n, _ in ks if n == "integrateLangevinMiddlePart1"]
    edges = p1[-1001:]  # 1000 个完整步
    out = []
    import bisect
    kstarts = [k[0] for k in ks]
    sstarts = [s for s, _ in syncs]
    for a, b in zip(edges[:-1], edges[1:]):
        i0, i1 = bisect.bisect_left(kstarts, a), bisect.bisect_left(kstarts, b)
        step = ks[i0:i1]
        busy = union_len([(max(s, a), min(e, b)) for s, e, _, _ in step])
        mk = [k for k in step if k[2] in MOLINK]
        mm = [k for k in step if k[2] not in MOLINK]
        mk_gpu = sum(e - s for s, e, _, _ in mk)
        mk_launch = sum(rt[cid][1] - rt[cid][0] for _, _, _, cid in mk if cid in rt)
        mm_launch = sum(rt[cid][1] - rt[cid][0] for _, _, _, cid in mm if cid in rt)
        # 该步对应的 CPU 时间窗：用本步第一个 / 下一步第一个 kernel 的发射时刻
        ca = rt[step[0][3]][0] if step and step[0][3] in rt else a
        j0, j1 = bisect.bisect_left(sstarts, ca), bisect.bisect_left(sstarts, ca + (b - a))
        sync = sum(e - s for s, e in syncs[j0:j1])
        if mk:
            ms, me = mk[0][0], max(e for _, e, _, _ in mk)
            inside = [(max(s, ms), min(e, me)) for s, e, _, _ in step if e > ms and s < me]
            mk_gap = (me - ms) - union_len(inside)
        else:
            mk_gap = 0
        out.append((b - a, busy, b - a - busy, mk_gpu, mk_launch, mm_launch, sync, mk_gap, len(mk), len(mm)))
    n = len(out)
    avg = [sum(r[i] for r in out) / n / 1000.0 for i in range(8)]  # ns -> µs
    cnt = [sum(r[i] for r in out) / n for i in (8, 9)]
    return n, avg, cnt


if __name__ == "__main__":
    hdr = ["wall", "busy", "idle", "mk_gpu", "mk_launch", "mm_launch", "sync", "mk_gap"]
    print("case\tsteps\t" + "\t".join(h + "(us)" for h in hdr) + "\tmk_kern\tmm_kern")
    for p in sys.argv[1:]:
        n, avg, cnt = analyze(p)
        print(p.split("/")[-1].replace(".sqlite", "") + f"\t{n}\t" + "\t".join(f"{v:.1f}" for v in avg)
              + f"\t{cnt[0]:.1f}\t{cnt[1]:.1f}")
