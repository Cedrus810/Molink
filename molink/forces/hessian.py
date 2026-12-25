"""整个 Context 的势能对坐标的二阶导数(P22.2,2026-12-24;docs/DESIGN_2026-12-24_SECOND_DERIVATIVES.md)。分析用。

  H = ContextHessian(context, batch=16, step_nm=1e-4)
  H.hvp(v)                       # N×3 或 V×N×3 → 同形状,Hv = ∂²U/∂x²·v(kJ/mol/nm²),当前坐标、盒子、参数
  H.operator(atoms, masses)      # 矩阵自由算子,见 molink.jaxmlp.hessian.Operator
  H.force_parameter_derivative("lam", step=1e-3)   # ∂F/∂λ,N×3
  print(H.plan_text())           # 哪些力怎么算
按 force group 分开:
  只有 MOLINKForce、给能量的模块全是 jax_mlp   JAX 求导(molink.jaxmlp.hessian),各模块按当前权重相加
  其余(力场、别的模块)                       力的中心差分 [∇U(x + h·v̂) − ∇U(x − h·v̂)]·|v| / 2h;h = step_nm 是位移最大的原子移动的距离,
                                               没有缺省值:合适的值取决于平台精度
约束不参与:这是势能的二阶导数,不是约束面上的。System 有虚拟位点时报错。算完坐标、参数、模块内部状态都恢复。
"""
from __future__ import annotations

from molink.forces import lifecycle
from molink.forces.quantities import weights
from molink.units import nm


class ContextHessian:
    def __init__(self, context, batch: int, step_nm: float | None = None):
        from molink.forces import states
        system = context.getSystem()
        self.context, self.batch, self.step, self.n = context, batch, step_nm, system.getNumParticles()
        if step_nm is not None and (isinstance(step_nm, bool) or not isinstance(step_nm, (int, float)) or not 0 < step_nm < float("inf")):
            raise ValueError(f"ContextHessian: step_nm must be > 0; got {step_nm!r}")
        if any(system.isVirtualSite(i) for i in range(self.n)):
            raise ValueError("ContextHessian: the System has virtual sites; their positions depend on other atoms and this is not handled")
        groups, molink = {}, {}
        for f in states._forces(system):
            molink.setdefault(f.getForceGroup(), []).append(f)
        for f in system.getForces():
            r = f.getReciprocalSpaceForceGroup() if hasattr(f, "getReciprocalSpaceForceGroup") else -1
            for g in {f.getForceGroup()} | ({r} if r >= 0 else set()):
                groups.setdefault(g, []).append(f)
        self._native = {g: molink[g] for g, fs in groups.items() if len(molink.get(g, [])) == len(fs)}
        self._models, self._running = {}, None
        self._refresh()
        self._native = {g: fs for g, fs in self._native.items() if g in self._models}
        self._rest = {g: fs for g, fs in groups.items() if g not in self._native}
        self._running = self._identities()

    def _identities(self) -> dict:
        return {g: [lifecycle.identity(f, self.context, m) for f in fs for m in range(f.getNumModules())] for g, fs in self._native.items()}

    def _refresh(self) -> None:
        """换过模块(replaceModule)就按现在的重建。"""
        from molink.forces import states
        now = self._identities()
        if now == self._running:
            return
        made = {g: [states._batch_models(f, self.context, self.batch, "hessian") for f in fs] for g, fs in self._native.items()}
        if self._running is not None and any(None in v for v in made.values()):
            raise ValueError("ContextHessian: a module was replaced by one that is not jax_mlp; make a new ContextHessian")
        self._models, self._running = {g: v for g, v in made.items() if None not in v}, now

    def _modules(self):
        """[(权重, 权重对各参数的常数因子, 模型, 它的全局参数名)…],只列权重不为 0 或随参数变的。"""
        out = []
        for g, fs in self._native.items():
            for f, models in zip(fs, self._models[g]):
                w = weights(f, self.context)
                for m, model in models.items():
                    p = f.getModuleWeightParameter(m) if hasattr(f, "getModuleWeightParameter") else ""
                    names = [f.getGlobalParameterName(k, m) for k in range(f.getNumGlobalParameters(m))]
                    if w[m] != 0 or p:
                        out.append((w[m], {p: f.getModuleWeight(m)} if p else {}, model, names))
        return out

    def _here(self):
        st = self.context.getState(getPositions=True)
        return nm(st.getPositions(asNumpy=True)), nm(st.getPeriodicBoxVectors(asNumpy=True))

    def _forces(self):
        import openmm.unit as u
        st = self.context.getState(getForces=True, groups=set(self._rest))
        return st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)

    def hvp(self, vectors):
        import numpy as np
        v = np.asarray(vectors, float)
        single, v = v.ndim == 2, v[None] if v.ndim == 2 else v
        if v.ndim != 3 or v.shape[1:] != (self.n, 3):
            raise ValueError(f"ContextHessian: vectors must be {self.n} x 3 or V x {self.n} x 3; got {np.shape(vectors)}")
        if self._rest and self.step is None:
            raise ValueError(f"ContextHessian: give step_nm: {self._names()} are differentiated by finite differences of their forces")
        self._refresh()
        x, box = self._here()
        out = np.zeros(v.shape)
        for w, _c, model, names in self._modules():
            if w != 0:
                g = [[self.context.getParameter(n) for n in names]]
                out += w * model.hvp(x[None], box[None], v[None], states=g)["hvp"][0, 0]
        if self._rest:
            kept = lifecycle.save(self.context)
            try:
                for k, d in enumerate(v):
                    size = np.sqrt((d * d).sum(axis=1)).max()
                    if size == 0:
                        continue
                    dx = d * (self.step / size)
                    self.context.setPositions(x + dx)
                    hi = self._forces()
                    self.context.setPositions(x - dx)
                    out[k] -= (hi - self._forces()) * (size / (2 * self.step))
            finally:
                self.context.setPositions(x)
                if kept:
                    lifecycle.load(self.context, kept)
        return out[0] if single else out

    def operator(self, atoms=None, masses=None):
        """当前构型的矩阵自由算子;atoms 缺省是全部原子。算子每次用 Context 当时的坐标,用的时候不要推进动力学。"""
        import numpy as np
        from molink.jaxmlp.hessian import Operator
        return Operator(self.hvp, self.n, np.arange(self.n) if atoms is None else atoms, masses, self.batch)

    def force_parameter_derivative(self, name: str, step: float | None = None):
        """∂F/∂λ(N×3)。λ 是 jax_mlp 模块的权重或全局参数时用 JAX;别的力用到它时按步长 step 做中心差分。"""
        import numpy as np
        from molink.forces.states import _parameters
        if name not in dict(self.context.getParameters()):
            raise ValueError(f"ContextHessian: the Context has no parameter {name!r}")
        molink = {id(f) for fs in self._native.values() for f in fs}
        uses = [f.getName() for fs in self._rest.values() for f in fs if id(f) not in molink and ((p := _parameters(f)) is None or name in p)]
        if uses and (step is None or not step > 0):
            raise ValueError(f"ContextHessian: {uses} use {name!r}: give a difference step")
        self._refresh()
        x, box = self._here()
        out = np.zeros((self.n, 3))
        for w, c, model, names in self._modules():
            own = name in names and w != 0
            if not own and not c.get(name):
                continue
            r = model.hvp(x[None], box[None], states=[[self.context.getParameter(n) for n in names]],
                          want=(("forces",) if c.get(name) else ()) + (("force_parameter_derivatives",) if own else ()))
            out += c[name] * r["forces"][0, 0] if c.get(name) else 0.0
            out += w * r["force_parameter_derivatives"][0, 0, names.index(name)] if own else 0.0
        if uses:
            old, kept = self.context.getParameter(name), lifecycle.save(self.context)
            try:
                self.context.setParameter(name, old + step)
                hi = self._forces()
                self.context.setParameter(name, old - step)
                out += (hi - self._forces()) / (2 * step)
            finally:
                self.context.setParameter(name, old)
                if kept:
                    lifecycle.load(self.context, kept)
        return out

    def _names(self) -> list:
        return sorted({f.getName() for fs in self._rest.values() for f in fs})

    def plan_text(self) -> str:
        out = [f"groups {sorted(self._native)}: {sum(len(m) for v in self._models.values() for m in v)} jax_mlp module(s), differentiated by JAX"] if self._native else []
        if self._rest:
            out.append(f"groups {sorted(self._rest)}: {', '.join(self._names())}, central difference of the forces, step {self.step} nm")
        return "\n".join(out)
