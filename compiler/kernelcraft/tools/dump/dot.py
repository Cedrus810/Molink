"""计划层 DOT dump(06 §3.2)。

节点:算子 = box("id\\ntype",elaborated 加 `elab:` 前缀);buffer 实例 =
ellipse("name@epoch",carried_in 填充浅灰)。
边:
- IR Edge 直连(算子→算子,label=实例[+ marker];样式:RAW 黑实线 /
  WAW 橙 / WAR 紫 / PHYSICAL 红虚线);
- def/use 关联边(灰色点线:产生 op→buffer、buffer→消费 op)。
确定性(I5):节点序 = topo 序(算子)/ 字典序(实例);边序固定;属性
输出序固定;无时戳/路径(I8)。
"""
from __future__ import annotations

_EDGE_STYLE = {
    "RAW": "color=black",
    "WAW": "color=orange",
    "WAR": "color=purple",
    "PHYSICAL": "color=red, style=dashed",
}


def dump_dot(ir):
    lines = ["digraph step {", "  rankdir=LR;"]
    by_id = {op["id"]: op for op in ir["operators"]}
    carried = {inst for inst, e in ir["epoch_table"].items()
               if e["kind"] == "carried_in"}

    # 算子节点(topo 序)
    for op_id in ir["topo_order"]:
        op = by_id[op_id]
        label_type = f"elab:{op['type']}" if op["elaborated"] else op["type"]
        lines.append(f'  "{op_id}" [label="{op_id}\\n{label_type}", shape=box];')

    # buffer 实例节点(字典序)
    for inst in sorted(ir["epoch_table"]):
        attrs = "shape=ellipse"
        if inst in carried:
            attrs += ", style=filled, fillcolor=lightgray"
        lines.append(f'  "{inst}" [label="{inst}", {attrs}];')

    # def/use 关联边(topo 序遍历算子,views 按声明序)
    for op_id in ir["topo_order"]:
        op = by_id[op_id]
        for v in op["outputs"]:
            lines.append(f'  "{op_id}" -> "{v["instance"]}" '
                         '[label="def", style=dotted, color=gray60];')
        for v in op["inputs"]:
            lines.append(f'  "{v["instance"]}" -> "{op_id}" '
                         '[label="use", style=dotted, color=gray60];')

    # IR Edge 直连(已按 (src,dst,type,marker,instance) 排序)
    for e in ir["edges"]:
        label = e["instance"]
        if e["marker"]:
            label += f' ({e["marker"]})'
        lines.append(f'  "{e["src"]}" -> "{e["dst"]}" '
                     f'[label="{label}", {_EDGE_STYLE[e["type"]]}];')

    lines.append("}")
    return "\n".join(lines) + "\n"
