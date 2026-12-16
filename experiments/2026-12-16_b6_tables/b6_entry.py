"""B6 验收用的 builder(2026-12-16;PLAN_2026-12-03 底座 TODO P1.2):kernelcraft_region 的 build 之外登记一个进程内方法
RangeUpdate,在每个 update 边界按固定规则改两张表:
  ang(cv_table_bias angle 的系数表):只改一段 —— 偏移 (7k) mod (L − 10)、长 10,新值 = 旧值 + 0.3·sin(k + i)
  dist(cv_table_bias distance 的系数表):整表 —— 初值 × (1 + 0.05k)
实例 b6.mode = "range":ang 用 setTableValuesRange 只传那一段;"full":ang 也整表 setTableValues。两种模式写进 Context
的表应逐位相同(验收对照)。状态 = 两张表的当前值与 k,随 checkpoint 存取;续跑时整表写回。"""
import numpy as np

from molink.forces.entries import kernelcraft_region as kr
from molink.runtime import local_methods


class RangeUpdate:
    name = "b6.range_update"

    def __init__(self, force, mode):
        self.f, self.mode = force, mode
        names = [force.getTableName(i) for i in range(force.getNumTables())]
        self.ia, self.id = names.index("ang"), names.index("dist")
        self.k = 0
        self.a = self.d = self.d0 = None

    def validate(self, state):
        if set(state) != {"ang", "dist", "dist0", "k"}:
            raise ValueError(sorted(state))

    def _upload_full(self, context):
        self.f.setTableValues(self.ia, np.ascontiguousarray(self.a))
        self.f.setTableValues(self.id, np.ascontiguousarray(self.d))
        self.f.updateParametersInContext(context)

    def start(self, context, outdir, step, state, report):
        if state is None:
            self.a = np.asarray(self.f.getTableValues(self.ia), dtype=np.float64)
            self.d0 = np.asarray(self.f.getTableValues(self.id), dtype=np.float64)
            self.d, self.k = self.d0.copy(), 0
        else:
            self.a, self.d, self.d0 = (np.array(state[k], dtype=np.float64) for k in ("ang", "dist", "dist0"))
            self.k = int(np.asarray(state["k"]))
        self._upload_full(context)

    def boundary(self, context, step):
        self.k += 1
        L = self.a.size
        off = (7 * self.k) % (L - 10)
        seg = self.a[off:off + 10] + 0.3 * np.sin(self.k + np.arange(10))
        self.a = self.a.copy()
        self.a[off:off + 10] = seg
        self.d = self.d0 * (1.0 + 0.05 * self.k)
        if self.mode == "range":
            self.f.setTableValuesRange(self.ia, int(off), np.ascontiguousarray(seg))
        else:
            self.f.setTableValues(self.ia, np.ascontiguousarray(self.a))
        self.f.setTableValues(self.id, np.ascontiguousarray(self.d))
        self.f.updateParametersInContext(context)

    def state(self):
        return {"ang": self.a.copy(), "dist": self.d.copy(), "dist0": self.d0.copy(), "k": np.asarray(self.k)}


def build(instance, system):
    forces = kr.build(instance, system)
    local_methods.register(RangeUpdate(forces[0], instance["b6"]["mode"]))
    return forces
