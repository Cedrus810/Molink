# 让模型只作用在一部分原子上（局部原子映射，ML/MM）— 2026-12-22

> **状态：已实施，验收通过（2026-12-22，180）**，结果 [`experiments/2026-12-22_region/RESULTS.md`](../experiments/2026-12-22_region/RESULTS.md)。用户 12-22："好的 我们 继续 开工往下做啊？"（没有点名做这一项，是本窗口接着归约层往下选的）。

## 做法

映射放在导出这一步：导出的函数收全体系坐标，只把区域内的边交给模型，自动求导把力写回原来的原子，区域外为 0。插件和 `jax_mlp` 模块不用改。

## 用法

```python
from molink.jaxmlp import region
region.write("lig.json", topology, atoms)      # 有共价键跨出区域时报错
```
```bash
python -m molink.jaxmlp.export --region lig.json --periodic --capacity <区域内候选对> --pair-capacity <截断内的对> --model … --out …
```
```yaml
system_patches:                                # 用模型替换区域内部的 MM
  - {op: mask_region_bonded, atoms: [...]}
  - {op: add_nonbonded_exclusions, atoms: [...], on_conflict: zero}
components:
  - {id: lig, manifest: jax_mlp, instance: {periodic: true, model_dir: …, force_group: 5}}
```

- 得到 E = E_MM(全部) − E_MM(区域内部) + E_ML(区域)。区域与环境之间仍是 MM 的静电和 LJ（机械嵌入）。
- Δ-模型不写 `system_patches`，直接叠在 MM 上。
- 组合报告会写明区域里还留着哪些 MM 项，只报告，不拦。

## 几个区域（P16 第一步，2026-12-23；2080 Ti 验收通过）

[结果](../experiments/2026-12-23_regions_stats/RESULTS.md)。不共享边表（`edge_sharing: none`）要用 jax_mlp `20261224a` 或更新的构建，旧的会读错边。

- 每个区域各导出一份，各是一个 `jax_mlp` 组件；`system_patches` 每个区域各写一组。
- 区域有重叠：`region.overlap_terms({"a": […], "b": […]})` 用容斥给出要导出的各项和权重（两个区域时是 A、B 各 +1，A∩B 为 −1），权重写进组件的 `weight`。任一区域内的原子对恰好算一次；只在 A 和只在 B 的原子之间仍是 MM。
- 组合报告写明重叠了多少原子、这些原子上模型权重之和；容斥写对时是 1。只报告，不拦。
- 共用边表：导出时加 `--shared-edges` 或 `--shared-vec`，并给 `--superset-capacity`（几份导出要相同）。`molink.compose` 的边表只含这些区域的原子。规则见 [数据流设计](MODULE_DATAFLOW_DESIGN.md) §13，需要新构建的插件、jax_mlp、edge_builder。

## 切断共价键：链接原子（P18 第一步；2080 Ti 小测试通过 2026-12-24，[结果](../experiments/2026-12-24_links/RESULTS.md)）

```python
region.write("site.json", topology, atoms, links=True)      # 每根切断的键在里面的原子上补一个 H
```

- 只要侧链：切 CA–CB。要整个残基：用下面的 `peptide_atoms`。切在哪里由调用方定，该切在非极性的单键上。
- 链接 H 不是 System 的原子：位置 = 里面的原子 + 固定距离 × 指向外面原子的方向。它受的力由求导分到这两个原子上，每原子能量记在里面的原子上。
- 距离：里面是 C 时取 1.09 Å（Amber QM/MM 的缺省值），是 N 时取 1.01 Å（ff14SB 主链 N–H 键长），别的元素要自己给。`link_distance_nm` 给一个数时全部切键都用它，给 `{元素: nm}` 时按里面那个原子的元素取。用固定距离而不用固定比例：外面那根键的伸缩只由 MM 管。
- MM 一侧照旧用 `mask_region_bonded` 的缺省方式：全部原子都在区域里的键项去掉，含外面原子的保留。边界上的键角和二面角因此 MM 与 ML 各算一份，这是加和式 QM/MM 的通常做法。
- 不能用 `--shared-vec`（链接边依赖坐标）；`--shared-edges`、按批算、维里、λ 开关都能用。
- 有链接原子的区域不要用 `overlap_terms`：交集的边界没有处理。

### 整个残基（P18 第二步，2026-12-24；2080 Ti 验收通过，[结果](../experiments/2026-12-24_residue/RESULTS.md)）

```python
atoms = region.peptide_atoms(topology, [39])                # Topology 的残基序号，可以给几个
region.write("res.json", topology, atoms, links=True)       # 要带配体就写 atoms + 配体原子
```

- 取的是：残基本身 + 前一个残基的 C、O + 后一个残基的 N 和它的 H。切在前面的 CA–C 和后面的 N–CA 上，两个肽键完整留在 ML 里。
- 链接 H 补在 C 和 N 上，区域成为 H–CO–NH–CHR–CO–NH₂。
- 后一个残基是脯氨酸时，它的 N 上切 N–CA 和 N–CD 两根，补两个 H，同样成为 –CO–NH₂。
- 两个残基只隔一个时，中间那个 CA 两边都切，两个链接 H 会挤在一起：`write` 给出警告但照写，把中间的残基也放进区域即可。
- 二硫键不处理，会报错点名。
- 验收用 TYK2 的 ALA39（两处切键）和 VAL92 + 配体（三处切键）。切断处的能量没有对照 QM。

## 边界

- 没有链接原子时区域要是完整的分子。
- 共享边要用插件、edge_builder `20261223d`，jax_mlp `20261224a` 或更新的构建；更早的只支持 `edges` 和 `positions` 两种导出形式。
- 报告不数 CustomNonbondedForce 等自定义非键力里的对。
- 换体系（原子数或区域变了）要重新导出。
