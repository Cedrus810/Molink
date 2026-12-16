"""kernelcraft_region 的本地 MetaD：在 MD 进程里往 KERNELCRAFT 表上沉积山丘（2026-12-16；用户："继续做就行了"）。

实例键 `metad`，可以是一个 dict，也可以是 dict 的列表（每张表一个）：
  table        表名，对应某个 cv_table_bias / cv_torsion_table_bias 算子的 params.table
  pace         沉积间隔（步）：在 step % pace == 0 的段边界沉积。段长是 driver 的 report_interval，
               pace 不是段长的整数倍时，只在两者公倍数的边界沉积
  height       山丘高度（kJ/mol）
  sigma        各轴的高斯宽度（与轴同单位），长度等于轴数
  bias_factor  可选。给了就做 well-tempered：w = height·exp(−V(s)/(k_B·(γ−1)·T))
  temperature  well-tempered 用的温度（K），给了 bias_factor 时必填
山丘落在表的网格节点上：V_node += w·Π_k exp(−½((g_k − s_k)/σ_k)²)。周期轴取最小镜像，并令末节点 = 首节点。
然后用 OpenMM SplineFitter 的移植（table_spline）拟合系数，setTableValues + updateParametersInContext，
下一次力评估起生效。V(s) 用当前系数在 s 处求值，与 kernel 看到的表一致（非周期轴超出网格时按 kernel 的截断取边界值）。
CV 在宿主上用 KERNELCRAFT oracle 从 Context 位置算（float64；每次沉积读一次位置）。
MetaD 网格从 0 开始，start 时上传 0 表，计划或 tables 里给的初值会被覆盖。续跑由 runtime 存 V 与山丘数后恢复。
每次沉积往 <outdir>/metad_<table>.csv 追加一行（step、各轴 s、w），类似 PLUMED 的 HILLS 文件。续跑时删掉 step 大于
续跑步的行。
没有回火以外的 PLUMED METAD 语义：不做 lag-1 沉积时序，没有多 walker，也不做插值以外的网格外延。
"""
from __future__ import annotations

import math
import os

import numpy as np


def _op_for_table(instance, name):
    for o in instance.get("operators") or ():
        p = o.get("params") or {}
        if o.get("type") in ("cv_table_bias", "cv_torsion_table_bias") and p.get("table") == name:
            return o
    raise ValueError(f"kernelcraft_region metad: no cv_table_bias / cv_torsion_table_bias operator uses table {name!r}")


def _axes(op, base_dir):
    """[(kind, atoms, lo, hi, clamp_lo, clamp_hi, extra)]、periodic、shape(同 oracle / lowering)。"""
    from kernelcraft.lowering import templates as tpl
    p = op["params"]
    if op["type"] == "cv_torsion_table_bias":
        sets = [p["atoms"]] + ([p["atoms2"]] if "atoms2" in p else [])
        from kernelcraft.operators.oracle import _table
        axes = [("torsion", [int(v) for v in _table(t, base_dir)], -math.pi, math.pi, -math.pi, math.pi, {})
                for t in sets]
        return axes, True, tpl.table_shape(p)
    return tpl.table_axes(p, base_dir), bool(int(p.get("periodic", 0))), tpl.table_shape(p)


class TableMetaD:
    def __init__(self, cfg: dict, instance: dict, base_dir: str, force, table_index: int):
        for k in ("table", "pace", "height", "sigma"):
            if k not in cfg:
                raise ValueError(f"kernelcraft_region metad: {k!r} is required ({cfg!r})")
        self.table = str(cfg["table"])
        self.name = f"metad.{self.table}"
        op = _op_for_table(instance, self.table)
        self.axes, self.periodic, self.shape = _axes(op, base_dir)
        self.pace, self.height = int(cfg["pace"]), float(cfg["height"])
        self.sigma = np.asarray(cfg["sigma"], dtype=np.float64).ravel()
        if self.pace < 1 or self.height <= 0 or self.sigma.size != len(self.axes) or np.any(self.sigma <= 0):
            raise ValueError(f"kernelcraft_region metad {self.table!r}: needs pace >= 1, height > 0 and "
                             f"{len(self.axes)} positive sigma values; got {cfg!r}")
        self.gamma = cfg.get("bias_factor")
        self.kT_bias = None
        if self.gamma is not None:
            if "temperature" not in cfg or float(self.gamma) <= 1.0:
                raise ValueError(f"kernelcraft_region metad {self.table!r}: well-tempered needs bias_factor > 1 and "
                                 f"temperature; got {cfg!r}")
            import openmm.unit as u
            kB = u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin)
            self.kT_bias = kB * (float(self.gamma) - 1.0) * float(cfg["temperature"])
        self.limits = [v for ax in self.axes for v in ax[2:4]]
        self.grid = [np.linspace(ax[2], ax[3], n) for ax, n in zip(self.axes, self.shape)]
        self.force, self.index = force, int(table_index)
        self.V = np.zeros(self.shape[::-1])           # [nz, ny, nx]:ravel 后 x 最快,同 table_spline
        self.n = 0
        self.coeffs = None
        self.csv = None

    # ---------------------------------------------------------------- 计算
    def cv(self, context):
        from kernelcraft.operators.oracle.cv import _axis_value_grad
        st = context.getState(getPositions=True)
        x = np.asarray(st.getPositions(asNumpy=True)._value, dtype=np.float64)
        box = None
        if context.getSystem().usesPeriodicBoundaryConditions():
            box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True)._value, dtype=np.float64)
        return [float(np.real(_axis_value_grad(x, ax, box)[0])) for ax in self.axes]

    def bias_at(self, s):
        """当前表在 s 处的值;非周期轴按 kernel 截断到 [clamp_lo, clamp_hi]。"""
        from kernelcraft.runtime import table_spline as ts
        if self.coeffs is None or not self.n:
            return 0.0
        t = [v if self.periodic else min(max(v, ax[4]), ax[5]) for v, ax in zip(s, self.axes)]
        return float(np.real(ts.evaluate(self.coeffs, self.shape, t, self.limits, self.periodic)))

    def hill(self, s, w):
        g = np.ones(self.V.shape)
        for k, (gk, sk, sg, ax) in enumerate(zip(self.grid, s, self.sigma, self.axes)):
            d = gk - sk
            if self.periodic:
                L = ax[3] - ax[2]
                d = d - L * np.round(d / L)
            e = np.exp(-0.5 * (d / sg) ** 2)
            g = g * e.reshape([-1 if j == len(self.axes) - 1 - k else 1 for j in range(len(self.axes))])
        return w * g

    def _upload(self, context):
        from kernelcraft.runtime import table_spline as ts
        V = self.V
        if self.periodic:
            for ax in range(V.ndim):
                sl_first = [slice(None)] * V.ndim
                sl_last = [slice(None)] * V.ndim
                sl_first[ax], sl_last[ax] = 0, -1
                V[tuple(sl_last)] = V[tuple(sl_first)]
        self.coeffs = ts.coefficients(V.ravel(), self.shape, self.limits, self.periodic)
        self.force.setTableValues(self.index, np.ascontiguousarray(self.coeffs))
        if context is not None:
            self.force.updateParametersInContext(context)

    # ---------------------------------------------------------------- runtime 接口(molink.runtime.local_methods)
    def validate(self, state):
        """续跑前核对存档的状态是否属于这张表(runtime 在改写任何输出之前调用,P0.1)。"""
        if set(state) != {"V", "n"}:
            raise ValueError(f"keys {sorted(state)} != ['V', 'n']")
        if int(np.asarray(state["V"]).size) != int(np.prod(self.shape)):
            raise ValueError(f"grid has {np.asarray(state['V']).size} nodes, table {self.table!r} has shape {self.shape}")
        if int(np.asarray(state["n"])) < 0:
            raise ValueError("negative hill count")

    def start(self, context, outdir, step, state, report):
        if state is not None:
            self.V = np.array(state["V"], dtype=np.float64).reshape(self.shape[::-1])
            self.n = int(np.asarray(state["n"]))
        self._upload(context)
        if self.pace % int(report):
            print(f"NOTE metad {self.table!r}: pace {self.pace} is not a multiple of report_interval {report}; "
                  f"hills are deposited only at boundaries where step % pace == 0")
        self.csv = os.path.join(outdir, f"metad_{self.table}.csv")
        if state is None or not os.path.isfile(self.csv):
            with open(self.csv, "w") as fh:
                fh.write("step," + ",".join(f"s{k}" for k in range(len(self.axes))) + ",height\n")
        else:
            lines = open(self.csv).read().splitlines()
            keep = [lines[0]] + [ln for ln in lines[1:] if ln and int(ln.split(",")[0]) <= step]
            with open(self.csv, "w") as fh:
                fh.write("\n".join(keep) + "\n")

    def boundary(self, context, step):
        if step % self.pace:
            return
        s = self.cv(context)
        w = self.height
        if self.kT_bias is not None:
            w = self.height * math.exp(-self.bias_at(s) / self.kT_bias)
        self.V = self.V + self.hill(s, w)
        self.n += 1
        self._upload(context)
        with open(self.csv, "a") as fh:
            fh.write(f"{step}," + ",".join(repr(v) for v in s) + f",{w!r}\n")

    def state(self):
        return {"V": self.V.copy(), "n": np.asarray(self.n)}
