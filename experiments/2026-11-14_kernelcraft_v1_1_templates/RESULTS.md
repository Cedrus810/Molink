# KERNELCRAFT V1-1:预编译模板实例化(2026-11-14)

用户:"可以 试试"(对"要我接着做 V1-1 吗?")。计划:`docs/KERNELCRAFT_V1_PLAN_DRAFT.md` §4 V1-1。

## 做了什么

- `compiler/kernelcraft/backends/cuda/kernels/templates.cuh`:两类模板
  - 批量(水平)`k_batch<Op>` + contact 三段批量 kernel:同 type 的多个算子一次 launch,参数在设备端描述符表,
    blockIdx.y = 算子序号;能量与 record 仍按算子写回各自下标(IR 语义不变)。
  - 逐元素(纵向)链 `k_chain<Ops...>`:VV kick → drift 在同一下标上依次施加,v_half 仍写回。
  - 数学形式与归约顺序逐字照抄 B1 kernel;**B1 的 kernel 文件未改**。
- `templates.cu`:显式实例化 `batch:cv_distance_bias`、`batch:cv_contact_bias`、`chain:vv_v_half`、`chain:vv_x`、
  `chain:vv_v_half+vv_x`,C ABI `kc_tpl_*`;ABI 6。
- `compiler/kernelcraft/lowering/templates.py`:实例化表 `lookup()`(未命中返回 None → 回退 B1 unfused)、
  描述符打包、与库内清单一致性核对。
- 容差策略 `tolerance/kernelcraft-v1/base.json` 0.1.0(V1 新条目单独成文件,V0 文件不动)。

## 验收(181 RTX 2080 Ti,sm_75)

```
openmm_8.6_dev/bin/python -m pytest compiler/kernelcraft/tests -q → 154 passed, 2 skipped
tests/kernels/test_templates.py → 7 passed
```

| 比较 | 结果 |
|---|---|
| 16 个 distance bias:批量 vs 逐个 unfused(PBC/真空) | 能量、cv_value **逐位相同**;力逐位相同 |
| 8 个 contact bias(含 A/B 组重叠):批量 vs 逐个 unfused | 能量、cv_value **逐位相同**;力相对差 3.3e-16(PBC)/ 9.1e-17(真空),atomic 次序;三次重复同值 |
| VV kick∘drift 链、单独 kick / drift vs B1 vv_v_half / vv_x | v_half、x_new **逐位相同** |
| 回退 | `lookup("batch","lj_cutoff")`、次序颠倒的链 → None;Python 表与库内清单一致 |
| 守卫 | 模板入口别名拒绝、越界在同步点报 KC_ERR_INDEX 后标志清零 |

容差条目 `template_vs_unfused_force` tau 1e-10,实测最坏 3.3e-16。

## 没做 / 待做

- ~~5090 未跑~~ → 用户释放后(2026-11-14 "继续 5090 开始")补跑:fulda RTX 5090(sm_120)全套
  154 passed, 2 skipped(运行前 0 %、无计算进程)。sm_86/89 只编译。
- 模板 kernel 未接入执行器与计划:哪些算子可合并(合法性、PHYSICAL 边、RMSD 归约边界)属 V1-2;
  执行器支持批量发射与身份变换 gate 属 V1-2/V1-3。
- 速度未测:单独比 ctypes 逐次调用与批量调用会把 Python 调用开销混进来,不公平;
  在执行器里接入后(V1-3)按 B1 基线同法测。
