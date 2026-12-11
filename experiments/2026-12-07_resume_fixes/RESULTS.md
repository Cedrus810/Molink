# 续跑正确性两处修复（2026-12-07）

用户 2026-12-07 先说"好的 我们继续做好还是 横向拉开"；我建议横向、先修续跑 bug，用户答"可以 我们横向接啥呢"。做的是 `docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md` §1 的两项。改动的正式文件未提交；备份为同目录的 `*.bak_20261207`。全程没跑 git。

## 结论

| bug | 旧代码上复现 | 修复 | 新代码 |
|---|---|---|---|
| 共享 runtime 的 `resume_from` 回退：先删较新快照、覆盖 `state.json`，再读旧恢复点；旧恢复点坏了就报错，较新的恢复点也已丢失 | 新回归在旧代码上 8 个损坏用例全部失败（坏 `.chk` 3 种、步数错配、Sidecar 的 `.npz` 缺失、损坏、缺键、缺 sidecar 块） | `SegmentRunner._validate_resume`（身份、CV 列、`.chk` 能读回且步数对）＋ `SidecarRunner._validate_resume`（再读一遍 `tables_<step>.npz`，用副本读）。校验通过后，先发布 `state.json`，再清理较新快照，最后在 `_resume` 里截断输出 | 11 passed（`tests/runtime/test_resume_from.py`） |
| `molink run` 的 force_provider：每段覆盖同一个 `checkpoint.chk`，然后才写 `state.json`；两次写之间中断时，旧步数会指向新的 checkpoint | `repro_cli_old.py old`：续跑后标为第 100 步的那一行，时间是 `0.300000`，能量等于连续作业第 150 步（见 `repro.log`），与 PLAN 描述一致 | 写成 `checkpoint_<step>.chk`，由 `state.json` 的 `checkpoint` 字段指名，发布后再删别的 `.chk`。续跑时先核对 Context 步数，再截断 csv。旧版单文件 `checkpoint.chk`：步数一致照常续跑，不一致时报错退出 1，不动 csv | `repro_cli_old.py new`：与连续作业逐行相同；新增 2 个回归 |

## 改动文件

- `molink/runtime/segment.py`：`_start()` 的回退顺序调整为先校验、再发布、再清理；新增 `_validate_resume()`。
- `molink/runtime/sidecar_runner.py`：新增 `_validate_resume()`，额外读一遍 `tables_<step>.npz`；`import copy`。
- `molink/cli.py`：force_provider 的 checkpoint 改为按步编号，`state.json` 指名对应文件；续跑先核对步数；兼容旧版单文件；结束提示里的文件名同步改了。
- `tests/runtime/test_resume_from.py`（新）：11 个用例。
- `tests/test_run.py`：新增 `test_interrupt_between_checkpoint_and_state_resumes_right`、`test_legacy_single_checkpoint`。

## 测试

- 新增的 13 个用例都通过。换回旧代码后，与 bug 相关的 10 个都失败，3 个正常回退用例通过。
- 整套 `openmm_dev/bin/python -m pytest tests tests/observer tests/runtime`：251 passed、4 failed。4 个失败是 `test_jaxmlp_pair_mlp.py` 的 3 个和 `test_observer_jaxpbsa_entry.py` 的 1 个，在 GPU 上报 `No FFI handler registered for cusolver_getrf_ffi on a platform CUDA`。用 `JAX_PLATFORMS=cpu` 重跑，这 4 个连同 CLI 与 resume_from 的测试共 37 passed。这 4 个与本次改动的文件无关。

## 已知边界（没处理）

- **截断的 `.chk` 可能读不出错**：2026-12-07 实测，Reference 平台的 `.chk` 截掉后 2/3 时，`loadCheckpoint` 不报错、步数照对，OpenMM 不校验完整性。要查出这种损坏只能存校验和，按规矩不加。
- **`state.json` 在、它指名的 `.chk` 不在**：`molink run` 会照旧从头开始并覆盖 `energies.csv`。这是改动前就有的行为，没有改。
- 普通续跑（不带 `resume_from`）时，Sidecar 的 `_resume` 仍然是先截断输出、后读 `.npz`。因为截到的就是最新步，不丢数据；没有改。
