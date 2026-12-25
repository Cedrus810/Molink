# MM → ML/MM 的自由能校正（P17 第一步）— 2026-12-23

> 用户 12-23："我们开始横向扩展功能 还有啥功能没扩展过"。本窗口建议先做这一项。
> **状态：单元测试通过（CPU）。TYK2 在 5090 上跑过（2026-12-25），溶液腿没收敛。** 用现有构建就能跑，不依赖当天没编译的 C++ 改动。

## 算什么

U(λ) = U_MM(全部) − λ·U_MM(区域内部) + λ·E_ML(区域)。λ = 0 是全 MM，λ = 1 是 ML/MM。

一条腿的 ΔG 含模型的原子能常数，没有意义；要在结合态和溶液里各算一遍取差，得到"配体换成 ML 势后结合自由能变多少"。

## 用法

```yaml
system_patches:
  - {op: switch_region_mm, atoms: [...], parameter: lam}
components:
  - {id: lig, manifest: jax_mlp, weight: {parameter: lam, default: 0}, instance: {…}}
```
```bash
molink fe prepare --spec spec.yaml --parameter lam --lambdas 0,0.1,…,1 --every 100 --out fe
molink run --manifest …/compose.yaml --instance fe/w00/spec.json --driver … --total-steps … --out fe/w00/run   # 每个窗口一次，各自可续跑
molink fe analyze fe --temperature 300 --skip 50
```

## 做法

- `switch_region_mm`：先用现有补丁把区域内的 MM 从力场里摘掉，再用几个自定义力乘 (1 − λ) 加回来。NonbondedForce 不随 λ 变，加回来的力默认单独占一个力组，所以多状态求值时 PME 只算一次；dU/dλ 是解析的。
- 每个窗口的 `states.csv` 记下全部 λ 的能量和 dU/dλ。
- 分析给 TI（梯形）和 MBAR 两个结果。误差：TI 按自相关折算，MBAR 用近似独立的样本自助 200 次。同时给出相邻窗口的重叠。
- 每个窗口再拆成前后两半，各自算一遍 dU/dλ、TI、MBAR（2026-12-25）。两半差得比误差大很多就是没收敛：TYK2 溶液腿的重叠和 TI/MBAR 一致性都好，MBAR 误差只报 0.2，两半却差 3.0 kJ/mol（结合态只差 0.09）。只报数，没有阈值。
- 模型能量带 −10⁵ kJ/mol 量级的常数，MBAR 先减掉各状态的平均偏移再解，否则会下溢成 NaN。

## 多时间步

模型可以隔几步算一次：把 `switch_region_mm` 换成 `subtract_region_mm`（同一个 `parameter`，`force_group` 与模型相同），再加 `mts`。势相同，见[多时间步](DESIGN_2026-12-23_MTS.md)和[结果](../experiments/2026-12-24_mts_lambda/RESULTS.md)。

## 边界

- 只认 NoCutoff、Ewald、PME。区域里有 CMAP 项或自定义键力、System 里有 CustomNonbondedForce 时报错。
- 区域内的约束（如 X–H）不随 λ 变，两条腿要用同一套约束。
- λ 窗口取几个、每个跑多长没有缺省值，看相邻重叠和误差定。

## 没做

- 真实体系：TYK2–ejm_31 两条腿跑完，溶液腿 1 ns 没收敛，没有得到自由能差（[结果](../experiments/2026-12-23_tyk2_fe/RESULTS.md)）。
- 一条命令跑完全部窗口。
