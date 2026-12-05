"""R2 移植测试的夹具(tests 侧;molink 包内不进)。

* DuckConfig / CVStub / BiasStub:给 SidecarRunner / SidecarProcess 用的鸭子 config(.extra["sidecar"]、
  .biases(to_dict + scheduled_values)、.to_dict() 产出通用 worker 布局)。方法工厂统一指到
  molink.runtime.reference_methods(worker 子进程经 PYTHONPATH=仓库根 可导入)。
* 小型确定性 OpenMM 夹具(替代 openmm-ES 的 ala2/TorchForce,那是力侧代码不搬):8 粒子真空链 +
  CustomBondForce 全局参数 restraint;Reference 平台、Verlet 积分器,同输入同调用序列 → 逐位可复现。
  移植的判据与 openmm-ES 相同:strict == local 逐位、续跑逐位、colvar/bias_versions 逐字、D4 背压上界。
"""

import openmm as mm
import openmm.unit as u
import numpy as np

from molink.runtime.reference_methods import scheduled_values_from

METHOD_FACTORY = "molink.runtime.reference_methods:make_method"


class CVStub:
    def __init__(self, name: str, units: str = "nm", period: float = 0.0):
        self.name, self.units, self.period = name, units, float(period)


class BiasStub:
    """MD 侧的 bias:to_dict() 原样回 dict(进 HELLO,snapshot 与 worker 配置一致);scheduled_values 用
    reference_methods 的同一实现(sidecar 侧 ScheduleMethod 也用它),两边逐位一致。"""

    def __init__(self, d: dict):
        self.d = dict(d)
        self.name = d["name"]
        self.kind = d.get("kind", "harmonic")
        self.cvs = list(d.get("cvs", []))
        self.update_schedule = list(d.get("update_schedule", []))

    def to_dict(self) -> dict:
        return dict(self.d)

    def scheduled_values(self, step: int) -> dict:
        return scheduled_values_from(self.d, step)


class DuckConfig:
    """SidecarRunner / SidecarProcess 消费的鸭子 config(对应 openmm-ES 的 Config 的鸭子面)。"""

    def __init__(self, cvs: list, biases: list, sidecar: dict):
        self.cvs = [CVStub(c["name"], c.get("units", "nm"), c.get("period", 0.0)) for c in cvs]
        self.biases = [BiasStub(b) for b in biases]
        self.extra = {"sidecar": dict({"method_factory": METHOD_FACTORY}, **sidecar)}

    def to_dict(self) -> dict:
        """通用 worker 布局(config.yaml / config.resolved.yaml;worker.py 读 cv_names / cv_periods / biases / sidecar)。"""
        return {"cv_names": [c.name for c in self.cvs],
                "cv_periods": [c.period for c in self.cvs],
                "biases": [b.to_dict() for b in self.biases],
                **self.extra}


def duck_config(cvs=None, biases=None, sidecar=None):
    return DuckConfig(cvs or [{"name": "phi", "units": "rad"}, {"name": "d", "units": "nm"}],
                      biases if biases is not None else
                      [{"name": "us", "kind": "harmonic", "cvs": ["phi", "d"], "kappa": [100.0, 200.0],
                        "at": [0.0, 0.5],
                        "update_schedule": [{"step": 0, "at": [-1.0, 0.5]}, {"step": 200, "at": [1.0, 0.7]}]}],
                      sidecar or {})


# ---- 小型确定性 OpenMM 夹具 ------------------------------------------------

N_SYSTEM = 8
RESTRAINT_K = 200.0


def build_context(at0: float = -1.2, seed: int = 11, positions: np.ndarray | None = None):
    """8 粒子真空链:HarmonicBondForce 维持构型,CustomBondForce 的全局参数 us_at / us_k 是日程驱动的
    restraint(0-1 距离,即唯一 CV)。Reference 平台 + Verlet,确定性。返回 (system, context)。"""
    system = mm.System()
    for _ in range(N_SYSTEM):
        system.addParticle(12.0 * u.dalton)
    bonds = mm.HarmonicBondForce()
    for i in range(N_SYSTEM - 1):
        bonds.addBond(i, i + 1, 0.25, 1000.0)
    system.addForce(bonds)
    rest = mm.CustomBondForce("0.5*us_k*(r-us_at_d)^2")   # 全局参数名遵循 <bias>_<param>_<cv> 约定
    rest.addGlobalParameter("us_k", RESTRAINT_K)
    rest.addGlobalParameter("us_at_d", at0)
    rest.addBond(0, 1, [])
    system.addForce(rest)
    integrator = mm.VerletIntegrator(0.002 * u.picosecond)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    if positions is None:
        positions = np.linspace(0.0, 0.25 * (N_SYSTEM - 1), N_SYSTEM)
        x = np.zeros((N_SYSTEM, 3))
        x[:, 0] = positions
    else:
        x = positions
    context.setPositions(x * u.nanometer)
    context.setVelocitiesToTemperature(300 * u.kelvin, seed)
    return system, context


# ---- CommitTarget / Readout / Identity / LocalSchedule 的测试实现 ----------

class ParamTarget:
    """CommitTarget:restraint 的全局参数;tables 为空(路径 A)。"""

    def __init__(self, names=("us_at_d",)):
        self.names = tuple(names)

    def parameters(self, context) -> dict:
        return {n: context.getParameter(n) for n in self.names}

    def set_parameters(self, context, values: dict) -> None:
        for g, v in values.items():
            context.setParameter(g, float(v))


class DistReadout:
    """Readout:CV = 粒子 0-1 的距离(float64,从 State 位置重算)。"""

    cv_names = ["d"]
    cv_units = ["nm"]

    def values_from_state(self, st) -> list:
        x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        return [float(np.linalg.norm(x[0] - x[1]))]


class DictIdentity:
    """Identity:固定的 cvs / biases 节(来自 bias dict,与 openmm-ES 的 _cv_identity/_bias_identity 同形)。"""

    def __init__(self, bias_dict: dict):
        b = BiasStub(bias_dict)
        self.cvs = {"d": {"kind": "distance", "atoms": [0, 1], "parameters": {}, "units": "nm"}}
        self.biases = {b.name: {"kind": b.kind, "cvs": b.cvs,
                                "parameters": {k: v for k, v in b.d.items()
                                               if k not in ("name", "kind", "cvs", "update_schedule")},
                                "update_schedule": list(b.update_schedule)}}

    def identity_sections(self) -> dict:
        return {"cvs": self.cvs, "biases": self.biases}


class RampSchedule:
    """LocalSchedule:线性插值日程(us_at),由 BiasStub.scheduled_values 给出。"""

    def __init__(self, bias_dict: dict):
        self.bias = bias_dict

    def values(self, step: int) -> dict:
        return scheduled_values_from(self.bias, step)
