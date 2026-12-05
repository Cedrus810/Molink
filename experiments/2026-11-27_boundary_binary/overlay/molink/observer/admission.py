"""observer 启动前的 HamiltonianIR 准入核对(施工计划 docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md H1-5;
HamiltonianIR ADR-007)。

可选(用户 2026-11-18 对"查登记是可选的,还是强制的?"答"A"):实例配置写了 `admission` 块才查;
没写照跑,meta.json 标 `{"status": "not_admitted"}`。

    "admission": {
      "registry":    登记目录(ADR-007 第 1 条),
      "declaration": observable_record 声明 JSON(config 留空:运行时用本实例的 module.config 填进去,
                     所以 config 里文件的路径 / 大小也在身份核对之内),
      "system_xml", "structure": HamiltonianIR 导入体系用的 System XML 与结构文件(ADR-005)
    }

拒跑:没登记 / 阻断类身份变了 → HI-PLG-007;已退出 → HI-PLG-008(AdmissionRefused)。
记录类变化(文件修改时间、入口代码、包版本)只作 warnings 返回。hamiltonianir 只在这里惰性导入。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_HIR_SRC = Path(__file__).resolve().parents[2] / "physics" / "hamiltonianir" / "src"
_KEYS = ("registry", "declaration", "system_xml", "structure")


class AdmissionRefused(RuntimeError):
    def __init__(self, code: str, message: str, diffs=()):
        self.code, self.diffs = code, tuple(diffs)
        super().__init__(f"{code}: {message}" + ("" if not diffs else ":\n  " + "\n  ".join(diffs)))


def _hir():
    try:
        import hamiltonianir  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(_HIR_SRC))
    from hamiltonianir.hir.schema import PhysicalSystemDoc
    from hamiltonianir.importers.openmm_system import import_openmm_system
    from hamiltonianir.plugins import check, parse_declaration
    return PhysicalSystemDoc, import_openmm_system, check, parse_declaration


def check_admission(instance: dict) -> dict:
    """返回写进 meta.json 的核对结果;拒跑时抛 AdmissionRefused,配置错抛 ValueError。"""
    block = instance.get("admission")
    if not block:
        return {"status": "not_admitted"}
    missing = [k for k in _KEYS if not block.get(k)]
    if missing:
        raise ValueError(f"instance admission 块缺 {missing}(需要 {list(_KEYS)})")
    PhysicalSystemDoc, import_openmm_system, check, parse_declaration = _hir()
    d = json.loads(Path(block["declaration"]).read_text())
    d["config"] = (instance.get("module") or {}).get("config")
    decl = parse_declaration(d)
    doc, _, _ = import_openmm_system(block["system_xml"], block["structure"])
    system = PhysicalSystemDoc.model_validate(doc)
    res = check(block["registry"], decl.name, decl, system)
    if not res.ok:
        raise AdmissionRefused(res.code, res.message, res.diffs)
    return {"status": "admitted", "plugin": decl.name,
            "registry": os.path.abspath(block["registry"]),
            "admitted_at": (res.entry or {}).get("admitted_at"),
            "warnings": list(res.warnings)}
