"""共享缓冲的 GPU 统计(2026-12-23;docs/DESIGN_2026-12-23_BUFFER_STATS.md):订阅模块图里的一块缓冲,每次 observe 累积一个样本。

  module(library, "evec", "float64", rows=E, components=3, norm=True, count_buffer="ecount", edge_set="edges",
         histogram={"min": 0, "max": 0.6, "bins": 60})      module_graph 的一项(只观测的模块,放进 instance["modules"])
  molink.forces.hamiltonian.observe(context)                 取一个样本;统计留在 GPU 上
  read(context)                                              {名字: 结果};只有这一步把结果拷回来
结果:{"samples", "n", "mean", "std", "min", "max", "nonfinite"}(除 samples 外每个序列一个数),有直方图时另有
"edges"(bins + 1 个)、"counts"(序列 × bins)、"below"、"above"。一个构型是一个样本:坐标没变时重算只替换上一个样本。
模块库:scripts/build_all.sh <tag> buffer_stats。
组合配置里写 buffer_stats 键(parse_spec)时,molink.compose 自动接上模块,`molink run` 按步号取样、每次存恢复点时写 buffer_stats.json(Writer)。
"""
from __future__ import annotations

import json
import math
import os

FORMAT = "molink.buffer_stats/1"


def module(library: str, buffer: str, dtype: str, rows: int, components: int = 1, norm: bool = False, count_buffer: str | None = None,
           edge_set: str | None = None, histogram: dict | None = None, name: str | None = None) -> dict:
    cfg = {"name": name or buffer, "buffer": buffer, "dtype": dtype, "rows": rows, "components": components, "norm": norm}
    cfg.update({k: v for k, v in (("count_buffer", count_buffer), ("edge_set", edge_set), ("histogram", histogram)) if v is not None})
    return {"library": library, "config": cfg, "inputs": [buffer] + ([count_buffer] if count_buffer else []), "produces_forces": False,
            "observe_only": True}


def parse_spec(spec, components: list, observe=None) -> dict:
    """组合配置的 buffer_stats → {"every", "items": [{"of", "component"(可缺), "histogram"(可缺), "name"}]}。
    of:edge_lengths(边长,nm)| edge_gradients(某个模型的 |dE/dr_ij|,kJ/mol/nm,要写 component)。
    observe:多模型集成(committee)的步号表。observe() 一次执行全部只观测的模块,所以两者只能用同一张;这时 every 可以不写。"""
    from molink.runtime.events import ORDER_OBSERVE, EventSchedule
    what = "compose: buffer_stats"
    if not isinstance(spec, dict) or set(spec) - {"every", "items"} or not isinstance(spec.get("items"), list) or not spec["items"]:
        raise ValueError(f"{what} needs every and items (a non-empty list); got {spec!r}")
    every = spec.get("every", observe)
    if every is None:
        raise ValueError(f"{what} needs 'every' (a period or a list of steps)")
    every = EventSchedule({"observe": every}, ORDER_OBSERVE).spec()["observe"]
    if observe is not None and every != observe:
        raise ValueError(f"{what}: every {every} differs from committee.every {observe}: one observation runs both, so they share one schedule")
    models, items = [c["id"] for c in components if os.path.basename(c["manifest"]) == "jax_mlp.yaml"], []
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # noqa: E731
    for it in spec["items"]:
        if not isinstance(it, dict) or it.get("of") not in ("edge_lengths", "edge_gradients") or set(it) - {"of", "component", "histogram", "name"}:
            raise ValueError(f"{what}: an item needs of (edge_lengths or edge_gradients), optionally component, histogram, name; got {it!r}")
        c, h = it.get("component"), it.get("histogram")
        if c is None and it["of"] == "edge_gradients" or c is not None and c not in models:
            raise ValueError(f"{what}: {it['of']}: component must be one of the jax_mlp components {models}; got {c!r}")
        if h is not None and (not isinstance(h, dict) or set(h) != {"min", "max", "bins"} or not number(h["min"]) or not number(h["max"])
                              or not h["max"] > h["min"] or isinstance(h["bins"], bool) or not isinstance(h["bins"], int) or h["bins"] < 1):
            raise ValueError(f"{what}: histogram needs min < max and bins >= 1; got {h!r}")
        name = it.get("name") or it["of"] + (f"_{c}" if c is not None else "")
        if not isinstance(name, str) or set(name) & set('"\\') or name in [i["name"] for i in items]:
            raise ValueError(f"{what}: every item needs its own name without quotes or backslashes; got {name!r}")
        items.append({"of": it["of"], "name": name, **({"component": c} if c is not None else {}), **({"histogram": dict(h)} if h is not None else {})})
    return {"every": every, "items": items}


def decode(data: bytes) -> dict:
    """模块状态(布局见 buffer_stats.cu 的 save_state)→ 结果,另带 "name"。"""
    import numpy as np
    size = int(np.frombuffer(data, "<i8", 1)[0])
    key, at = json.loads(data[8:8 + size].decode()), 8 + size

    def take(dtype, shape):
        nonlocal at
        a = np.frombuffer(data, dtype, int(np.prod(shape)), at).reshape(shape)
        at += a.nbytes
        return a
    s, bins = key["series"], key["bins"]
    _differs, have, samples, _dropped = take("<i8", (4,))
    m, last = take("<f8", (2, s, 6))
    hist = take("<u8", (2, s, bins + 2)) if bins else None
    if have:   # 最后一个样本还没并进去
        m = np.concatenate([m[:, :3] + last[:, :3], np.minimum(m[:, 3:4], last[:, 3:4]), np.maximum(m[:, 4:5], last[:, 4:5]), m[:, 5:] + last[:, 5:]], axis=1)
    n = m[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = m[:, 1] / n
        std = np.sqrt(np.maximum(m[:, 2] / n - mean ** 2, 0.0))
    out = {"name": key["name"], "samples": int(samples + have), "n": n.astype(np.int64), "mean": mean, "std": std,
           "min": np.where(n > 0, m[:, 3], np.nan), "max": np.where(n > 0, m[:, 4], np.nan), "nonfinite": m[:, 5].astype(np.int64)}
    if bins:
        h = hist[0] + hist[1] * np.uint64(have)
        out.update({"edges": np.linspace(key["min"], key["max"], bins + 1), "counts": h[:, 1:-1].astype(np.int64),
                    "below": h[:, 0].astype(np.int64), "above": h[:, -1].astype(np.int64)})
    return out


def read(context) -> dict:
    from molink.forces.lifecycle import _modules
    out = {}
    for _i, f, m in _modules(context):
        if f.getModuleStateFormat(context, m) == FORMAT:
            r = decode(f.getModuleState(context, m))
            name = r.pop("name")
            if name in out:
                raise ValueError(f"buffer_stats: two modules are named {name!r}; give them different names")
            out[name] = r
    return out


class Writer:
    """buffer_stats.json:到最近一个恢复点为止的全部统计,每次存恢复点时整份重写。续跑时统计随模块状态恢复,接着累积。`molink run` 用。"""

    def __init__(self, context, outdir: str, scopes=()):
        self.context, self.scopes, self.path = context, scopes, os.path.join(outdir, "buffer_stats.json")

    def start(self, step: int) -> None:
        if step == 0 and os.path.isfile(self.path):   # 这个目录里以前的运行留下的
            os.remove(self.path)

    def observe(self) -> None:
        from molink.forces import hamiltonian
        from molink.runtime import commit_checks
        hamiltonian.observe(self.context)
        commit_checks.run(self.scopes)

    def write(self, step: int) -> None:
        import numpy as np

        def plain(v):
            v = np.asarray(v).tolist()
            clean = lambda x: [clean(y) for y in x] if isinstance(x, list) else None if isinstance(x, float) and not math.isfinite(x) else x  # noqa: E731
            return clean(v)
        r = {n: {k: plain(v) for k, v in s.items()} for n, s in read(self.context).items()}
        with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"step": step, "statistics": r}, fh, indent=1, ensure_ascii=False)
        os.replace(self.path + ".tmp", self.path)
