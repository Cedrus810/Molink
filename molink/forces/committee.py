"""多模型集成:定期看几个模型的力分歧,记表,把分歧大的构型存下来(2026-12-22;docs/DESIGN_2026-12-22_COMMITTEE.md)。

`molink run` 用组合配置的 committee 键(molink.compose)时自动调用;自己写循环时:
  w = Watcher(context, outdir, select={"metric": "max", "above": 50.0})   # select 可不给:只记表
  w.start(step)          # step = 0 新开跑(清掉这个目录里以前的输出),> 0 续跑(裁掉这一步之后的)
  w.observe(step)        # 返回这一步是否选中
输出:
  deviation.csv          每项统计一行:力分歧的 rms / max、最大分歧的原子、各模型能量、是否选中、统计名
  selected/frame_<步号>.npz  选中的构型:positions(nm)、box(nm)、step,和选中的那项统计的 deviation(每原子)、mean_forces、
                         energies、force_group、statistics(名字)。同一步选中几项时,每项的键前加 "group<force group>/<统计名>/"
  同一个 force group 里几个 MOLINKForce 的统计同名时,第二个起记作 <名字>#2、#3……
分歧 σ_i = sqrt(Σ_t |F_t,i − F̄_i|² / M),kJ/mol/nm。阈值由使用者给,没有缺省值。
"""
from __future__ import annotations

import csv
import glob
import io
import os
import re

from molink.rows import Rows

METRICS = ("max", "rms")
HEADER = "step,force_group,rms_kJmol_nm,max_kJmol_nm,max_atom,energy_mean_kJmol,energy_std_kJmol,selected,energies_kJmol,statistics\n"
_FRAME = re.compile(r"frame_(\d+)\.npz$")


def parse_select(s, what="committee") -> dict | None:
    if s is None:
        return None
    if not isinstance(s, dict) or set(s) != {"metric", "above"} or s["metric"] not in METRICS or isinstance(s["above"], bool) \
            or not isinstance(s["above"], (int, float)) or not 0 <= s["above"] < float("inf"):
        raise ValueError(f"{what}: select must be {{\"metric\": one of {list(METRICS)}, \"above\": kJ/mol/nm >= 0}}; got {s!r}")
    return {"metric": s["metric"], "above": float(s["above"])}


def _csv_field(s: str) -> str:
    fh = io.StringIO()
    csv.writer(fh, lineterminator="").writerow([s])
    return fh.getvalue()


class Watcher:
    def __init__(self, context, outdir: str, select: dict | None = None, scopes=()):
        """scopes:commit_checks.scopes_of(context);给了就在写输出之前查一次模块状态(只观测的模型也要查)。"""
        self.context, self.select, self.scopes = context, parse_select(select), scopes
        self.csv, self.frames = os.path.join(outdir, "deviation.csv"), os.path.join(outdir, "selected")
        self.rows = Rows(self.csv)

    def _frame_files(self) -> list:
        return [(int(m.group(1)), p) for p in glob.glob(os.path.join(self.frames, "frame_*.npz")) if (m := _FRAME.search(p))]

    def start(self, step: int) -> None:
        self.rows.close()
        for k, p in self._frame_files():
            if step == 0 or k > step:
                os.remove(p)
        rows = open(self.csv).read().splitlines()[1:] if step > 0 and os.path.isfile(self.csv) else []
        with open(self.csv, "w") as fh:
            fh.write(HEADER + "".join(r + "\n" for r in rows if r and int(r.split(",")[0]) <= step))

    def observe(self, step: int) -> bool:
        import numpy as np

        from molink.forces import hamiltonian
        from molink.runtime import commit_checks
        found = hamiltonian.observe(self.context)
        commit_checks.run(self.scopes)
        rows, picked, seen = [], [], {}
        for r in found:
            for name, s in r["statistics"].items():
                n = seen[r["force_group"], name] = seen.get((r["force_group"], name), 0) + 1
                name = name if n == 1 else f"{name}#{n}"
                e = np.array(s["term_energies"])
                hit = self.select is not None and s[self.select["metric"]] > self.select["above"]
                rows.append(f"{step},{r['force_group']},{s['rms']!r},{s['max']!r},{s['max_atom']},{float(e.mean())!r},{float(e.std())!r},"
                            f"{int(hit)},{';'.join(repr(float(x)) for x in e)},{_csv_field(name)}\n")
                if hit:
                    picked.append((r["force_group"], name, s, e))
        if not rows:
            raise ValueError("committee: no MOLINKForce in this Context has statistics (module_graph \"statistics\")")
        if picked:  # 先写构型再写表:表里标了选中的构型一定在
            self._save(step, picked)
        self.rows.write("".join(rows))
        return bool(picked)

    def _save(self, step, picked) -> None:
        import numpy as np
        import openmm.unit as u
        st = self.context.getState(getPositions=True)
        out = {"step": step, "positions": np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)),
               "box": np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))}
        for g, name, s, e in picked:
            p = "" if len(picked) == 1 else f"group{g}/{name}/"
            out.update({p + "deviation": s["deviation"], p + "mean_forces": s["mean_forces"], p + "energies": e, p + "force_group": g,
                        p + "statistics": name})
        os.makedirs(self.frames, exist_ok=True)
        path = os.path.join(self.frames, f"frame_{step}.npz")
        with open(path + ".tmp", "wb") as fh:
            np.savez(fh, **out)
        os.replace(path + ".tmp", path)


def load_selected(outdir: str) -> list:
    """选中的构型,按步号排序:[{"step", "positions", "box", "deviation", "mean_forces", "energies", …}]。"""
    import numpy as np
    w = Watcher.__new__(Watcher)
    w.frames = os.path.join(outdir, "selected")
    out = []
    for _k, p in sorted(w._frame_files()):
        with np.load(p) as z:
            out.append({k: np.array(z[k]) for k in z.files})
    return out
