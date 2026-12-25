"""组合配置的 replace:`molink run` 按步号换模型(2026-12-23;docs/DESIGN_2026-12-23_MODULE_LIFECYCLE.md)。

  r = Replacer(context, spec)      spec = compose.load_spec 的结果;立刻核对每个新模型能不能换上(形式、原子数、全局参数……),不等到那一步
  r.resume(step, done)             续跑:done = 恢复点里记的已换过的;与配置里 at <= step 的不同时抛 ValueError。相同就换成那时用的模型
  r.at(step)                       到了这一步:换,返回说明文字
已换过的记在 state.json 的 "replaced" 里;at 在恢复点之后的可以增删改。
"""
from __future__ import annotations

import json
import os


def parse(items, components: list, absp) -> list:
    """→ [{"at", "component", "model_dirs"}],按步号排序(同一步按写的顺序)。"""
    if not isinstance(items, list):
        raise ValueError(f"compose: replace must be a list; got {items!r}")
    ids, out = {c["id"]: c for c in components}, []
    for r in items:
        if not isinstance(r, dict) or not {"at", "component"} <= set(r) or len(set(r) & {"model_dir", "model_dirs"}) != 1 \
                or set(r) - {"at", "component", "model_dir", "model_dirs"}:
            raise ValueError(f"compose: replace: every item needs at, component and model_dir (or model_dirs); got {r!r}")
        dirs = r.get("model_dirs", [r["model_dir"]] if "model_dir" in r else None)
        if isinstance(r["at"], bool) or not isinstance(r["at"], int) or r["at"] < 1:
            raise ValueError(f"compose: replace: at must be a step >= 1; got {r['at']!r}")
        if r["component"] not in ids:
            raise ValueError(f"compose: replace: no component {r['component']!r} (there are {sorted(ids)})")
        if os.path.basename(ids[r["component"]]["manifest"]) != "jax_mlp.yaml":
            raise ValueError(f"compose: replace: component {r['component']!r} is not a jax_mlp model")
        if not isinstance(dirs, list) or not dirs or not all(isinstance(d, str) for d in dirs):
            raise ValueError(f"compose: replace: model_dirs must be a list of export directories; got {dirs!r}")
        if any((o["at"], o["component"]) == (r["at"], r["component"]) for o in out):
            raise ValueError(f"compose: replace: component {r['component']!r} is replaced twice at step {r['at']}")
        out.append({"at": r["at"], "component": r["component"], "model_dirs": [absp(d) for d in dirs]})
    return sorted(out, key=lambda r: r["at"])


class Replacer:
    def __init__(self, context, spec: dict):
        from molink.forces.replace import _meta_differences
        from molink.jaxmlp.force import read_meta
        self.context, self.items, self.where, self.done = context, spec["replace"], self._locate(context, spec["components"]), []
        for r in self.items:
            f, m, cfg = self.where[r["component"]]
            old, tried = read_meta(os.path.dirname(cfg["meta"])), {}
            for d in r["model_dirs"]:   # 换上去的要与正在用的是同一种导出形式
                tried[d] = _meta_differences(old, read_meta(d))
                if not tried[d] and not os.path.isfile(os.path.join(d, "model.pjrt")):
                    tried[d] = ["no model.pjrt"]
            r["use"] = next((d for d, bad in tried.items() if not bad), None)
            if r["use"] is None:
                raise ValueError(f"compose: replace at {r['at']}: no export fits where component {r['component']!r} is used: "
                                 + "; ".join(f"{d}: {', '.join(bad)}" for d, bad in tried.items()))

    @staticmethod
    def _locate(context, components) -> dict:
        """组件 → (force, 模块, config):同一个 force group 里的 jax_mlp 模块按下标的顺序就是组件的顺序(compose.graph.build)。"""
        from molink.forces import lifecycle
        from molink.forces.quantities import _forces
        found, out = {}, {}
        for f in _forces(context.getSystem()):
            for m in range(f.getNumModules()):
                cfg = json.loads(lifecycle.identity(f, context, m)["config"] or "{}")
                if "executable" in cfg and "meta" in cfg:
                    found.setdefault(f.getForceGroup(), []).append((f, m, cfg))
        for c in components:
            if os.path.basename(c["manifest"]) == "jax_mlp.yaml":
                g = int(c["instance"].get("force_group") or 0)
                if not found.get(g):
                    raise ValueError(f"compose: replace: component {c['id']!r} is not in the Context")
                out[c["id"]] = found[g].pop(0)
        return out

    def record(self) -> list:
        return [{"at": r["at"], "component": r["component"], "model_dir": r["use"]} for r in self.done]

    def check(self, step: int, done) -> None:
        want = [{"at": r["at"], "component": r["component"], "model_dir": r["use"]} for r in self.items if r["at"] <= step]
        if list(done or []) != want:
            raise ValueError(f"replace: up to step {step} this output replaced {list(done or [])}, the configuration now says {want} "
                             "(only replacements after the resume point can change)")

    def resume(self, step: int, done) -> None:
        self.check(step, done)
        for r in [r for r in self.items if r["at"] <= step]:
            self._apply(r, trial=False, state="fresh")   # 内部状态从恢复点里读

    def _apply(self, r, **kw) -> dict:
        from molink.forces.replace import replace_module
        f, m, _cfg = self.where[r["component"]]
        out = replace_module(self.context, f, m, model_dir=r["use"], **kw)
        self.done.append(r)
        return out

    def at(self, step: int) -> str:
        said = []
        for r in [r for r in self.items if r["at"] == step and r not in self.done]:
            got = self._apply(r)
            if got["old_status"]:
                raise RuntimeError(f"replace: component {r['component']!r}: the old model reports {got['old_status'].strip()}")
            said.append(f"{r['component']} -> {r['use']}")
        return "; ".join(said)
