"""λ 窗口的自由能差(2026-12-23;docs/DESIGN_2026-12-23_FREE_ENERGY.md)。典型用法:MM → ML/MM 的校正,λ = 0 全 MM,λ = 1 区域内换成模型。

  molink fe prepare --spec spec.yaml --parameter lam --lambdas 0,0.1,…,1 --every 100 --out fe     每个窗口一份 fe/w<k>/spec.json
  molink run --manifest …/compose.yaml --instance fe/w00/spec.json --driver … --out fe/w00/run …   逐个窗口跑(各自可续跑)
  molink fe analyze fe --temperature 300 [--skip 帧数]                                              TI 与 MBAR 的 ΔG(λ 末 − λ 初)
配置里要用到 λ 的地方(模型的 weight、switch_region_mm 补丁;多时间步用 subtract_region_mm 的 parameter)写同一个参数名;prepare 把它们的初值换成各窗口的 λ,并加上 states
(每个窗口的构型在全部 λ 下的能量,和 dU/dλ)。模型的绝对能量含原子能常数,单独一条腿的 ΔG 没有意义,要取两条腿(结合态 − 溶液)的差。
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys

KB = 0.00831446261815324   # kJ/mol/K


def _defaults(spec: dict, name: str, value: float) -> int:
    """把 spec 里参数 name 的初值都换成 value,返回换了几处。"""
    n = 0
    for c in spec["components"]:
        if isinstance(c.get("weight"), dict) and c["weight"].get("parameter") == name:
            c["weight"]["default"], n = value, n + 1
        if name in (c["instance"].get("globals") or {}):
            c["instance"]["globals"][name], n = value, n + 1
    for p in spec.get("system_patches") or []:
        if p.get("op") in ("switch_region_mm", "subtract_region_mm") and p.get("parameter") == name:
            p["default"], n = value, n + 1
    return n


def windows(spec, parameter: str, lambdas, every) -> list:
    """每个 λ 一份组合配置(规范化过的 dict)。"""
    from molink.compose import load_spec
    spec, lam = load_spec(spec), [float(x) for x in lambdas]
    if len(lam) < 2 or not all(math.isfinite(x) for x in lam) or any(b <= a for a, b in zip(lam, lam[1:])):
        raise ValueError(f"free_energy: lambdas must be at least two increasing numbers; got {lam}")
    if spec.get("states") is not None:
        raise ValueError("free_energy: the composition already has states; prepare writes its own")
    out = []
    for x in lam:
        s = copy.deepcopy(spec)
        if not _defaults(s, parameter, x):
            raise ValueError(f"free_energy: nothing in the composition uses the parameter {parameter!r} (model weight, model globals, switch_region_mm, subtract_region_mm)")
        s["states"] = {"every": every, "states": [{parameter: y} for y in lam], "derivatives": [parameter]}
        out.append(load_spec(s))
    return out


def prepare(spec, parameter: str, lambdas, every, out: str) -> list:
    specs, dirs = windows(spec, parameter, lambdas, every), []
    if os.path.isdir(out) and os.listdir(out):
        raise ValueError(f"free_energy: {out} exists and is not empty")
    for k, s in enumerate(specs):
        d = os.path.join(out, f"w{k:02d}")
        os.makedirs(d)
        with open(os.path.join(d, "spec.json"), "w", encoding="utf-8") as fh:
            json.dump(s, fh, indent=1, ensure_ascii=False)
        dirs.append(d)
    with open(os.path.join(out, "windows.json"), "w", encoding="utf-8") as fh:
        json.dump({"parameter": parameter, "lambdas": [float(x) for x in lambdas], "windows": [os.path.basename(d) for d in dirs]}, fh, indent=1)
    return dirs


# ---- 分析 ----

def inefficiency(x) -> float:
    """统计低效因子 g = 1 + 2 Σ (1 − t/N) C(t),加到自相关第一次不为正为止(前 3 个延迟总是算);相邻 g 个样本相当于一个独立样本。"""
    import numpy as np
    x = np.asarray(x, float) - np.mean(x)
    n, v = len(x), float(np.mean(x * x)) if len(x) else 0.0
    if n < 3 or v == 0.0:
        return 1.0
    g = 1.0
    for t in range(1, n - 1):
        c = float(np.dot(x[:-t], x[t:])) / ((n - t) * v)
        if c <= 0 and t > 3:
            break
        g += 2 * c * (1 - t / n)
    return max(g, 1.0)


def _log_sum(a, axis):
    import numpy as np
    m = a.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.exp(a - m).sum(axis=axis))


def mbar(u, counts, start=None):
    """u:N×K 约化能(样本 × 状态);counts:每个状态抽了几个样本。返回 (f:K,f[0] = 0;权重 W:N×K)。"""
    import numpy as np
    u = np.asarray(u, float)
    shift = (u - u[:, :1]).mean(axis=0)    # 状态之间的大常数(模型的原子能)先拿掉,解完加回来;不然从 0 起步会下溢
    u = u - shift
    u = u - u.min(axis=1, keepdims=True)   # 每个样本加常数不改变结果
    n = np.asarray(counts, float)
    used, logn = n > 0, np.log(np.where(n > 0, n, 1.0))
    f = np.zeros(u.shape[1]) if start is None else np.array(start, float) - shift

    def weights(f):
        return np.exp(f - u - _log_sum((logn + f - u)[:, used], 1)[:, None])

    def iterate(f):
        new = -_log_sum(-u - _log_sum((logn + f - u)[:, used], 1)[:, None], 0)
        return new - new[0]

    def gradient(f):
        w = weights(f)
        return w, n * (1.0 - w.sum(axis=0))
    w, g = gradient(f)
    tol = 1e-10 * n.sum()   # 梯度的单位是样本数
    for _ in range(1000):
        if np.abs(g).max() <= tol:
            break
        step = None
        k = np.flatnonzero(used)[1:]   # 牛顿法;第一个状态的 f 固定。没变好就退回自洽迭代
        if len(k):
            h = (np.diag(n * w.sum(axis=0)) - (w * n).T @ (w * n))[np.ix_(k, k)]
            try:
                step = np.zeros_like(f); step[k] = np.linalg.solve(h, g[k])
            except np.linalg.LinAlgError:
                step = None
        if step is not None and np.isfinite(step).all():
            w1, g1 = gradient(f + step)
            if np.isfinite(g1).all() and np.abs(g1).max() < np.abs(g).max():
                f, w, g = f + step, w1, g1
                continue
        f = iterate(f)
        w, g = gradient(f)
    f = iterate(f)   # 没抽样的状态也由此定下
    return f + shift, weights(f)


def _table(path: str, parameter: str, k: int):
    """states.csv → (U:T×K, 自己这个窗口的 dU/dλ:T)"""
    import csv

    import numpy as np
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(fh) if r]
    head, a = rows[0], np.array(rows[1:], float).reshape(len(rows) - 1, len(rows[0]))
    K = sum(h.startswith("U_") for h in head)
    return a[:, [head.index(f"U_{i}") for i in range(K)]], a[:, head.index(f"dU_d{parameter}_{k}")]


def estimate(U: list, dU: list, lambdas, temperature: float, skip: int = 0, bootstrap: int = 200, seed: int = 0) -> dict:
    """U[k]:窗口 k 的 T_k×K 能量(kJ/mol);dU[k]:T_k 个 dU/dλ。先丢掉每个窗口前 skip 帧。"""
    import numpy as np
    if not temperature > 0:
        raise ValueError(f"free_energy: temperature must be > 0; got {temperature!r}")
    kt, lam = KB * temperature, np.asarray(lambdas, float)
    U, dU = [np.asarray(x, float)[skip:] for x in U], [np.asarray(x, float)[skip:] for x in dU]
    if len(U) != len(lam) or any(len(x) < 2 or x.shape[1] != len(lam) for x in U):
        raise ValueError(f"free_energy: every one of the {len(lam)} windows needs at least 2 frames after skipping {skip}, with {len(lam)} energies each; "
                         f"got {[x.shape for x in U]}")
    if not all(np.isfinite(x).all() for x in U + dU):
        raise ValueError("free_energy: the energies are not all finite")
    g = np.array([inefficiency(x) for x in dU])
    mean, sem = np.array([x.mean() for x in dU]), np.array([x.std(ddof=1) * math.sqrt(k / len(x)) for x, k in zip(dU, g)])
    w = np.zeros(len(lam)); w[:-1] += np.diff(lam) / 2; w[1:] += np.diff(lam) / 2   # 梯形
    keep = [x[::int(math.ceil(k))] for x, k in zip(U, g)]   # 近似独立的样本
    f, W = mbar(np.concatenate(U) / kt, [len(x) for x in U])   # ΔG 用全部样本,误差用独立样本自助
    rng, reps = np.random.default_rng(seed), []
    for _ in range(bootstrap):
        reps.append(mbar(np.concatenate([x[rng.integers(0, len(x), len(x))] for x in keep]) / kt, [len(x) for x in keep], f)[0])
    n = np.array([len(x) for x in U], float)
    O = W.T @ W * n
    err = np.std(reps, axis=0, ddof=1) * kt if bootstrap > 1 else np.full(len(lam), np.nan)
    return {"lambdas": lam.tolist(), "temperature_K": temperature, "skipped_frames": skip, "frames": n.astype(int).tolist(), "independent_frames": [len(x) for x in keep],
            "dU_dlambda_kJmol": mean.tolist(), "dU_dlambda_error_kJmol": sem.tolist(),
            "TI_kJmol": float(w @ mean), "TI_error_kJmol": float(np.sqrt(((w * sem) ** 2).sum())),
            "MBAR_kJmol": float(f[-1] * kt), "MBAR_error_kJmol": float(err[-1]), "MBAR_profile_kJmol": (f * kt).tolist(),
            "neighbor_overlap": [float(O[i, i + 1]) for i in range(len(lam) - 1)], **_halves(U, dU, w, kt)}


def _halves(U, dU, w, kt) -> dict:
    """每个窗口的前一半、后一半数据各自算一遍。差得比报的误差大很多 = 还没采样够:有慢的跳变时,重叠、TI 与 MBAR 是否一致都看不出来(2026-12-25)。"""
    import numpy as np
    if min(len(x) for x in U) < 4:
        return {}
    a, b = [x[:len(x) // 2] for x in U], [x[len(x) // 2:] for x in U]
    d = [[float(x[:len(x) // 2].mean()) for x in dU], [float(x[len(x) // 2:].mean()) for x in dU]]
    return {"dU_dlambda_halves_kJmol": d, "TI_halves_kJmol": [float(w @ np.array(x)) for x in d],
            "MBAR_halves_kJmol": [float(mbar(np.concatenate(x) / kt, [len(y) for y in x])[0][-1] * kt) for x in (a, b)]}


def analyze(d: str, temperature: float, skip: int = 0, run: str = "run", bootstrap: int = 200) -> dict:
    with open(os.path.join(d, "windows.json"), encoding="utf-8") as fh:
        w = json.load(fh)
    paths = [os.path.join(d, x, run, "states.csv") for x in w["windows"]]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise ValueError(f"free_energy: no {missing[0]} ({len(missing)} of {len(paths)} windows have no output)")
    t = [_table(p, w["parameter"], k) for k, p in enumerate(paths)]
    return {"parameter": w["parameter"], **estimate([a for a, _b in t], [b for _a, b in t], w["lambdas"], temperature, skip, bootstrap)}


def text(r: dict) -> str:
    h = r.get("dU_dlambda_halves_kJmol")
    out = [f"{'lambda':>8} {'frames':>7} {'indep.':>7} {'<dU/dl>':>14} {'+-':>9} {'overlap->':>10}" + (f" {'2nd-1st half':>13}" if h else "")]
    for k, x in enumerate(r["lambdas"]):
        o = f"{r['neighbor_overlap'][k]:10.3f}" if k < len(r["lambdas"]) - 1 else " " * 10
        out.append(f"{x:8.3f} {r['frames'][k]:7d} {r['independent_frames'][k]:7d} {r['dU_dlambda_kJmol'][k]:14.3f} {r['dU_dlambda_error_kJmol'][k]:9.3f} {o}" + (f" {h[1][k] - h[0][k]:+13.3f}" if h else ""))
    out += [f"TI   (trapezoid) {r['TI_kJmol']:.3f} +- {r['TI_error_kJmol']:.3f} kJ/mol", f"MBAR             {r['MBAR_kJmol']:.3f} +- {r['MBAR_error_kJmol']:.3f} kJ/mol"]
    if h:
        (a, b), (c, d) = r["TI_halves_kJmol"], r["MBAR_halves_kJmol"]
        out.append(f"first / second half of every window: TI {a:.3f} / {b:.3f}, MBAR {c:.3f} / {d:.3f} kJ/mol (converged runs agree within the errors above)")
    return "\n".join(out)


def add_arguments(p) -> None:
    s = p.add_subparsers(dest="sub", required=True)
    q = s.add_parser("prepare", help="write one composition per lambda window")
    q.add_argument("--spec", required=True, help="composition (YAML / JSON) that uses the parameter")
    q.add_argument("--parameter", required=True)
    q.add_argument("--lambdas", required=True, help="comma list, increasing")
    q.add_argument("--every", type=int, required=True, help="steps between samples of the energies at every lambda")
    q.add_argument("--out", required=True)
    q = s.add_parser("analyze", help="free energy difference from the finished windows (TI and MBAR)")
    q.add_argument("dir")
    q.add_argument("--temperature", type=float, required=True, help="K, the temperature of the runs")
    q.add_argument("--skip", type=int, default=0, help="frames to drop at the start of every window")
    q.add_argument("--run", default="run", help="name of the output directory inside each window")


def run(args) -> int:
    try:
        if args.sub == "prepare":
            dirs = prepare(args.spec, args.parameter, [float(x) for x in args.lambdas.split(",")], args.every, args.out)
            print("\n".join(f"molink run --instance {d}/spec.json --out {d}/run" for d in dirs) + "\n(add --manifest .../compose.yaml, --driver and --total-steps)")
            return 0
        r = analyze(args.dir, args.temperature, args.skip, args.run)
        with open(os.path.join(args.dir, "free_energy.json"), "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=1)
        print(text(r))
        return 0
    except (ValueError, OSError) as e:
        print(f"molink fe {args.sub}: {e}", file=sys.stderr)
        return 1
