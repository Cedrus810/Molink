"""汇总 run_c0c3.py 的结果为 summary.json(机器可读,无时间戳)+ summary.md(人读)。

用法:python benchmarks/kernelcraft/report.py <out>(读 <out>/<机器标签>/*.json)
**基线数字,不是加速声明**(04 §4)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(out):
    out = Path(out)
    rows = []
    # 只取机器标签目录(含 env_manifest.json);smoke_* 等其他子目录跳过
    for tagdir in sorted(p for p in out.iterdir()
                         if p.is_dir() and (p / "env_manifest.json").exists()):
        env = json.loads((tagdir / "env_manifest.json").read_text(encoding="utf-8"))
        for f in sorted(tagdir.glob("[CK]*_N*.json")):  # C0–C3 与 V1-0 CV 扫描 K*
            r = json.loads(f.read_text(encoding="utf-8"))
            rows.append({"machine": tagdir.name, "gpu": (env.get("gpus") or ["?"])[0],
                         "arch": env.get("kernelcraft_lib", {}).get("arch"),
                         **{k: r[k] for k in ("config", "n_particles", "p50_ms_median_over_repeats",
                                              "p95_ms_median_over_repeats", "p50_ms_range",
                                              "repeats", "measured_steps",
                                              "logical_launches_per_step",
                                              "kernel_launches_per_step",
                                              "planned_device_bytes")}})
    rows.sort(key=lambda r: (r["machine"], r["config"][0], r["n_particles"],
                             int(r["config"][1:])))  # C0–C3 / K0,K2,K8,K32 按数字序
    (out / "summary.json").write_text(json.dumps(rows, sort_keys=True, indent=2,
                                                 ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# KERNELCRAFT V0 基准汇总(基线数字,不是加速声明)", "",
             "| 机器 | 配置 | N | p50 ms | p95 ms | p50 范围(各次) | 逻辑发射/kernel 数 每步 | 计划显存 MB |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['machine']} | {r['config']} | {r['n_particles']} | "
                     f"{r['p50_ms_median_over_repeats']:.3f} | {r['p95_ms_median_over_repeats']:.3f} | "
                     f"{r['p50_ms_range'][0]:.3f}–{r['p50_ms_range'][1]:.3f} | "
                     f"{r['logical_launches_per_step']} / {r['kernel_launches_per_step']} | "
                     f"{r['planned_device_bytes'] / 2**20:.2f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
