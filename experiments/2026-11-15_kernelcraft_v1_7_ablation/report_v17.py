"""V1-7 汇总:<dir>/<tag>/*.json → summary_<tag>.md 与 summary.json。用法:python report_v17.py <dir> <tag>..."""
import json
import sys
from pathlib import Path

ORDER = ["K0_N1000", "K2_N1000", "K8_N1000", "K32_N1000", "K0_N4096", "K2_N4096", "K8_N4096",
         "K32_N4096", "S256_N4096", "L256_N4096"]
V = ["B1", "B2", "B3", "B4", "B5"]


def main(d, tags):
    d = Path(d)
    allj = {}
    for tag in tags:
        rows = {p.stem: json.loads(p.read_text()) for p in sorted((d / tag).glob("*_N*.json"))}
        allj[tag] = rows
        L = [f"# V1-7 消融汇总:{tag}\n",
             "## p50 ms(3 次重复中位数)与相对 B1 加速\n",
             "| 负载 | " + " | ".join(V) + " | B2/B1 | B3/B1 | B4/B1 | B5/B1 | 重复间 p50 最大离散 |",
             "|---" * (len(V) + 6) + "|"]
        for k in ORDER:
            if k not in rows:
                continue
            vs = rows[k]["variants"]
            p = {v: vs[v]["p50_ms_median"] for v in V}
            spread = max((vs[v]["p50_ms_range"][1] - vs[v]["p50_ms_range"][0]) / vs[v]["p50_ms_range"][0]
                         for v in V)
            L.append(f"| {k} | " + " | ".join(f"{p[v]:.3f}" for v in V) + " | " +
                     " | ".join(f"{p['B1'] / p[v]:.2f}×" for v in V[1:]) + f" | {100 * spread:.1f} % |")
        L += ["\n## 计划层与一次性成本\n",
              "| 负载 | kernel/步 B1→B3 | graph 节点 B2 / B4 | 融合组(cost model) | build_step_ir ms | 融合+cost 选择 ms | "
              "lower ms(B3) | graph 捕获+实例化 ms B2 / B4 | 首步 ms B1 / B4 | 分配字节 B4 → B5 | 末态 record 与 B1 最大相对差 |",
              "|---" * 11 + "|"]
        for k in ORDER:
            if k not in rows:
                continue
            r = rows[k]
            vs = r["variants"]
            g2, g4 = vs["B2"]["runs"][0]["graph"], vs["B4"]["runs"][0]["graph"]
            cap = lambda g: g["capture_ms"] + g["instantiate_ms"]  # noqa: E731
            m4, m5 = vs["B4"]["runs"][0]["memory"], vs["B5"]["runs"][0]["memory"]
            fg = ", ".join(f"{a.replace('kc_tpl_', '')}×{b}" for a, b in r["fusion_groups"])
            diff = max(vs[v]["final_record_rel_diff_vs_B1"] for v in V)
            L.append(f"| {k} | {vs['B1']['kernels_per_step']} → {vs['B3']['kernels_per_step']} | "
                     f"{g2['nodes_per_graph'][0]} / {g4['nodes_per_graph'][0]} | {fg} | "
                     f"{1000 * r['compile_s']['build_step_ir']:.0f} | {1000 * r['compile_s']['fusion_and_cost_select']:.0f} | "
                     f"{1000 * r['compile_s']['lower']['B3']:.0f} | {cap(g2):.2f} / {cap(g4):.2f} | "
                     f"{vs['B1']['runs'][0]['first_step_ms']:.2f} / {vs['B4']['runs'][0]['first_step_ms']:.2f} | "
                     f"{m4['allocated_bytes']} → {m5['allocated_bytes']} | {diff:.1e} |")
        sm = [x["gpu_before"].get("sm_mhz") for r in rows.values() for v in V for x in r["variants"][v]["runs"]]
        tc = [x["gpu_before"].get("temp_c") for r in rows.values() for v in V for x in r["variants"][v]["runs"]]
        sm = [x for x in sm if x is not None]
        tc = [x for x in tc if x is not None]
        L.append(f"\nGPU 状态(每次运行前采样,共 {len(sm)} 次):SM 时钟 {min(sm):.0f}–{max(sm):.0f} MHz,温度 {min(tc):.0f}–{max(tc):.0f} °C。\n")
        (d / f"summary_{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
    (d / "summary.json").write_text(json.dumps(
        {t: {k: {v: r["variants"][v]["p50_ms_median"] for v in V} for k, r in rows.items()}
         for t, rows in allj.items()}, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
