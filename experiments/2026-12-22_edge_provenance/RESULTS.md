# 共享边数据的同源与梯度契约（2026-12-22）

起因：用户 2026-12-22 贴来复核意见，指出共享边表与边向量缺少同源校验（两个 edge_builder 的输出交叉连接时，现有契约检查会放行）。设计见 `docs/MODULE_DATAFLOW_DESIGN.md` §11。

## 改动

- `sdk/modules/edge_builder/edge_builder.cu`、`sdk/modules/jax_mlp/jax_mlp_module.cpp`：边表、边数、边向量、梯度的契约都加 `edge_set` = 所对应边表的缓冲名；梯度契约另加 `units`、`definition`、`reduce: once`。
- `projects/openmm-kokkos/src/backends/AbiToolSCuda.cpp`：带 `reduce: once` 的缓冲必须恰好被一个模块汇总成力。`edge_set` 用原有的逐键比对，插件不用改。CUDA 后端和宿主中转共用这个函数。
- 只在建 Context 时检查，每步执行的代码没改（计时没有重测）。

## 错接用例（180，2080 Ti，CUDA mixed，pair_mlp 306 原子，`provenance_check.py`）

边表 A 的 cutoff 为 0.5 nm，B 为 0.4 nm，容量相同；模型按 0.5 导出。正确能量 586.705 kJ/mol。力差是 max|F − F_正确| / max|F_正确|。

| 用例 | 旧构建（`old_20261222T082215`） | 新构建（`new_20261222T082620`） |
|---|---|---|
| C1 edges_A、count_A、vec_B | 不报错；能量 204829，力差 1.3e7 | 拒绝，点名 `vecB` |
| C2 edges_A、count_B、vec_A | 不报错；能量 381.0，力差 0.79 | 拒绝，点名 `countB` |
| C3 模型读 A，梯度按 B 汇总 | 不报错；**能量正确**，力差 1.64 | 拒绝，点名梯度缓冲 |
| C4 梯度没有模块汇总 | 不报错；能量正确，力为 0 | 拒绝（reduced by 0 modules） |
| C5 梯度被汇总两次 | 不报错；能量正确，力翻倍 | 拒绝（reduced by 2 modules） |
| C6 shared_edges 模型读 edges_A、count_B | 不报错；能量 376.8，力差 0.69 | 拒绝，点名 `countB` |
| P1 一个模型；P2 同一 Force 里两套边表各接各的 | 通过 | 通过，力差 2.7e-7（限 3.9e-6） |

C1–C3、C6 是复核指出的一类；C4、C5 是修的时候发现的同类漏洞。

## 回归（新构建）

- `regress_20261222T082622/`：契约验收 `contract_check.py`、边向量验收 `vcheck.py`（306 与 2448 原子）都 ALL PASS，开并发前后力逐位相同。
- 插件（`../2026-12-16_module_dataflow/runs/20261222T082301/`）：4 个 C++ 测试与旧构建相同，数据流检查 66 项通过；`molink run` 连续与续跑的能量文件相同。
- MOLINK 单元测试 318 passed（`tests/`，分四份跑）。

## 构建

插件 `projects/openmm-kokkos/build/df-20261222T082301`，`build/jax_mlp-20261222`，`build/edge_builder-20261222`。旧构建没动。

## 边界

- 三个新构建要一起用：新 jax_mlp 配旧 edge_builder 会被拒绝（旧的不报 `edge_set`）；旧 jax_mlp 配新 edge_builder 能跑，但它不要求 `edge_set`，错接仍拦不住。
- 第三方模块不声明契约时仍不比对（§9 的规则没变）。
- host-b（5090）和 DPA4 / MACE 没有用新构建重跑。
