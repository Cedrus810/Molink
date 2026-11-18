# ADR-006: 观测插件类别 `observable_record`(多字段记录;首例 JAXPBSA 在线 MM/PBSA)

状态:**已接受**(2026-11-18,用户对"ADR-006 按这个草稿定下来可以吗?"答:"可以";Claude 起草,kasuga 窗口)· 用户决定:插件形状选 A——新类别(2026-11-18,对"JAXPBSA 每帧 20 列,按哪种形状准入?A 新类别 `observable_record` / B 沿用 `energy_term` 只准入 ΔG"答:"A");平移判据沿用 v0.1 平移门(2026-11-18,"可以",见第 5 条)· 影响:`docs/PROJECT_DESIGN.md` §3.2"观测或后处理模块"一行、§10 R1;施工计划 `/home/ruigengji/molink/docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md` H1-0

## 背景

第一条真实插件闭环选 JAXPBSA(三层分工 ADR 用户原话 7:"先过 HamiltonianIR 准入👉 属于完全 新的算法 比如 jaxpbsa    然后不用了我就可以拆了")。
现行准入 v0.1(ADR-004)只有 `energy_term` 一种形状:callable 返回一个能量(或能量 + 力)。JAXPBSA 每帧输出一行 18 个分析字段
(MOLINK manifest `molink/observer/manifests/jaxpbsa_observer.yaml` 的 `outputs.records.fields`)加 runtime 列,装不进一个标量。
PROJECT_DESIGN §3.2 已把"观测或后处理模块"列为目标类别,状态"只有能量项形状的 observable;通用求解器接口待设计";§1 规定扩张插件类别先 ADR。

## 决策

1. **新类别,不动旧类别。** 新增 `ObservablePluginDoc`(`kind: "observable_record"`,`schema_version: "0.2"`);`PluginDoc`(`energy_term`,`0.1`)
   一字不改——它的 `model_dump` 进 `declaration_hash`,改动会让既有准入报告全部过期。`parse_declaration` 按 `kind` 分派。
2. **声明字段**(frozen pydantic、extra=forbid,同 ADR-004):
   - `name`、`entry_point`、`selection_atoms`、`param_contract`:含义同 v0.1。
   - `outputs`:有序列表,每项 `{name, kind, unit}`;`kind ∈ {quantity, count, flag, text}`。`quantity` 必须带能被 `hamiltonianir.units.parse_unit`
     解析的单位;`count` / `flag` / `text` 不带单位。可空的字段写 `nullable: true`。
   - `config`:可选 JSON 对象(路径与数值),原样交给入口工厂(见第 3 条)。
   - 不出现 `provides_forces` / `differentiability` / `energy_channel` / `displaces_terms` / `lambda_namespace`:观测插件不进哈密顿量,
     这些字段对它没有意义;`role_in_hamiltonian` 固定为 `observable`,不让作者填。
3. **callable 契约**:`entry_point` 指向工厂 `build(config) -> fn`;`fn(positions, box, params, lambdas) -> Mapping[str, scalar]`,
   参数含义同 v0.1(`positions` 只含选择的行、规范序、nm)。返回的键必须与 `outputs` 的名字**完全一致**(不多不少),
   值的类型与 `kind` 对应(`quantity`:有限 float;`count`:int;`flag`:bool;`text`:str;`nullable` 时可为 None)。
   JAXPBSA 要 Å:单位换算由它的薄适配器做(×10),插件只见规范 nm,与 v0.1 一致。
4. **静态检查**(不执行插件代码):选择引用、名字唯一、`outputs` 单位可解析且量纲与声明一致;**与 MOLINK manifest 的一致性**——
   同一插件在 MOLINK 侧声明的 `outputs.records.fields` 必须与 `outputs` 同名、同单位。不一致 → 拒绝。
5. **黑盒 oracle**:
   - 返回形状 / 类型、工厂或调用抛异常 → 违反契约 HI-PLG-005;`quantity` 字段非有限 → HI-PLG-004(实现时按 semantics §5 错误码表:有限性属 HI-PLG-004;草稿原写两者都是 005,2026-11-18 H1-3 施工时更正);
   - 确定性:同一输入重复调用,逐字段逐位相同 → HI-PLG-004;
   - **平移**:沿用 v0.1 平移门(`plugin_oracle_v1`:平移量 `_TRANSLATION_DELTA`,相对容差 1e-10,分母 `max(|x|, 1)` 规范单位),
     对每个 `quantity` 字段逐个查 → HI-PLG-004(用户 2026-11-18 对"[平移判据]按这个定可以吗?"答"可以")。
     依据:H1-1 实测(`/home/ruigengji/molink/experiments/2026-11-18_h1_jaxpbsa_admission_probe/RESULTS.md`)——JAXPBSA 每帧把溶质质心归位到网格中心,
     平移 0.01–1 Å 后 11 个能量 / SASA 字段逐位不变,`margin_*` 相对变化 ≤ 1.4e-14,余量约 7000×(ADR-003 要求 >100×)。
     (更正:本 ADR 草稿曾写"JAXPBSA 网格固定在空间里、平移改变离散化",是没看 `recenter_com` 的推断,被实测否定。)
6. **求值**:`observable_record` 不进 `evaluate_with_plugins`(那里只有能量项);传进去 → HI-PLG-006。它的执行由运行时(MOLINK observer)负责。
7. **错误码**:沿用 HI-PLG-001/004/005/006,不新增。登记、退出、身份比对属于下一份 ADR(施工计划 H1-4,依赖用户定"身份怎么判")。

## 不做(本 ADR 范围外)

- 登记 / 退出 / 重验(下一份 ADR);MOLINK 侧的调用接口(三层分工 ADR §4 待定 2)。
- 字段之间的物理关系检查(如 ΔG = 各分项之和):属于"模型对应"层,不是本 ADR 的硬门;是否加,另议。
- 沙箱:oracle 仍在进程内执行插件(同 ADR-004);JAXPBSA 会在准入进程里加载 JAX。

## 后果

- 新 schema 版本 `0.2` 只用于 `observable_record`;`0.1` 文档与已有报告不受影响。
- **立即暴露的一处不一致**(2026-11-18 实测):MOLINK manifest 里 SASA 的单位写作 `A^2`,`parse_unit("A^2")` 得到 `ampere ** 2`(量纲 [current]²),
  不是 Å²;`angstrom**2` 才对。按第 4 条,这份 manifest 会被拒绝,要改成 `angstrom**2`(MOLINK 侧改动,施工时一并做,改前告诉用户)。
- `bool` 不是单位(`parse_unit("bool")` 报 HI-UNT-002),所以 `converged` / `sa_ok` 在声明里是 `kind: flag`,不写单位。

## 未确认(Claude 推断)

- `outputs` 与 MOLINK manifest 的一致性检查放在 HamiltonianIR 侧(第 4 条):也可以放 MOLINK 侧;正式接口未定前先放这里,只读 manifest。
- 字段数"20 列"= 18 个分析字段 + `flag` + runtime 列中的 `step`:按 MOLINK observer 的 CSV 布局推的,未逐列核对。
