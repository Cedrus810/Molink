# JAX 作为 MLP 底座：逐步施工计划（2026-11-23，kasuga 窗口 molink-ea）

> **2026-12-07 状态（整理文档时补）**：✅ 7 项任务全部完成（存档交接 `docs/archive/handoffs/HANDOFF_2026-11-27.md` 第 6 行）；下面"待用户审，没有写任何代码"已过时。

> **2026-11-24 挂起**：用户"然后 你那面计划  往后挂着 先解决 openmm-es的问题"（先做 MOLINKForce 与 OpenMM 力计算并行）。**2026-11-25 恢复**：用户"好了 然后你继续往下干吧"，从任务 1 开工。**任务 1 已做（2026-11-25）**：`experiments/2026-11-25_jaxmlp_base/RESULTS.md`（判据由"逐位相同"改为"运行间噪声内"，原因见该文件）。**任务 2 已做（2026-11-25）**：同一 RESULTS §3。**任务 3 已做（2026-11-25）**：RESULTS §4（2080 Ti 70.6 → 25.5 ms/步）。**任务 4 只做了 HLO 统计（2026-11-25）**：RESULTS §5；180 无 nsys，时间分布未拆。**任务 5 已做（2026-11-25）**：RESULTS §6。**任务 6 已做（2026-11-25）**：`experiments/2026-11-25_jaxmlp_fulda/RESULTS.md`（5090 上压实版 5.12 ms/步，DeepmdForce 5.05；nsys 拆了时间分布）。**任务 7 已做（2026-11-25）**：RESULTS §7（8.6.1 上结果对；shim 加 cuCtxCreate_v4 后在 8.6 下生效，RESULTS §8）。
> **状态：Claude 起草（2026-11-23）；2026-11-24 按用户"类似像 openmm-torch"改版（基本入口 `E(positions, box, globals)`、全局参数、`JaxForce` 构造器、8.5.2 / 8.6.1 双版本插件）。待用户审，没有写任何代码。**
> 方向见 `docs/PLAN_2026-11-23_JAX_OPERATORS.md`（X1–X6；用户 2026-11-23 对方向答"可以  你先写计划 。。。"）。本文把它展开到文件、函数、命令、验收。
> 不跑 git；每个任务做完写 `.commit_drafts/` 草稿，由用户提交。

**目标**：做 openmm-torch 的替代品。
- 用法和 TorchForce 一样：任意 JAX 写的模型，导出成一个目录，OpenMM 脚本里一行 `JaxForce(目录)` 加进 System；可以在 Context 里改全局参数。
- 运行时不带框架：只加载 PJRT 插件和 `.pjrt`，不加载 libtorch，也不 import jax。
- 可以用 OpenMM 的邻居表，也能和别的模块挂进同一个 MOLINKForce。
- DPA4 是第一个用户；再加一个小模型，证明换模型不用改代码。

## 0. 用户原话

- 2026-11-23："然后我们  jax  的 主要是 给 mlp 做底座 的  不用管那面  （嗯"；"可以  你先写计划 。。。"
- 2026-11-24："jax 底座  类似像 openmm-torch 那个玩意儿 你理解了吧"；"这是真的嫌弃 openmm-torch"；"对的 而且 jax 在ml 情况下 也要比torch 快 啊"
- 2026-11-24（8.5.2 / 8.6.1 头文件比对之后）："那么问题 不大"
- 2026-10-27（痛点）："问题是 我们一大问题叫做 openmm 带一个torch  加载能慢到爆炸"

**与你说的可能不同（速度）**：你说 JAX 在 ML 场景下应当比 torch 快，但我们自己的实测现在正好相反。5090 上 306 原子 DPA4：JAX 版 14.2 ms/步，DeepmdForce（torch `.pt2`）5.0 ms/步（`experiments/2026-11-19_dpa4_fulda/RESULTS.md`）。
已知原因有两条：对表里约 3.7 倍的空槽；`.pt2` 有 deepmd 手写的 Triton kernel。任务 3（压实）、任务 4（拆慢在哪）就是去查这个差距。本计划只测、只拆，不把"比 torch 快"设成验收门。

**架构**：
- 构建期：`molink/jaxmlp/` 是通用导出工具，负责和模型无关的部分：求力、静态形状、lowering、meta。模型有两种接法：
  - **基本形式**（对应 TorchForce 的 `forward(positions, box)`）：`energy(pos_nm, box, g) → E`。邻居由模型自己处理，任何模型都能接，不需要 OpenMM 的邻居表。
  - **按边形式**（快路径）：`edge_energy(src, dst, vec_nm, mask, g) → E`。工具从 OpenMM 邻居表取原子对，做最小镜像，把截断以内的对压实后交给模型。DPA4 走这条。
  - 两种形式都带全局参数向量 `g`，对应 MOLINKForce 的 `addGlobalParameter`。模块从 host 端的 `globals` 缓冲读这些值，按 Context 参数实时传入，改参数不用重新导出。
- 运行期：`sdk/modules/jax_mlp/` 是通用 `abi.module`。由 `sdk/examples/jax_dpa4/jax_dpa4_module.cpp` 复制改名而来，那份代码本来就没有 DPA4 专有的逻辑。
- 接入：`molink/forces/entries/jax_mlp.py` 是 `openmm_force` 适配器的 builder，返回 MOLINKForce。不新增适配器类型，也不改 `abi.h` 和 MOLINKForce。

**技术栈**：JAX 0.10.2（构建期；DPA4 在 `openmm_dpa4c`，小模型在 `openmm_dev`，都只读使用）、PJRT C API（`openmm_dev` 自带的 `jax_plugins/xla_cuda12/xla_cuda_plugin.so`）、C++17、OpenMM 8.5.2、MOLINKForce 插件。

**不做**：能量对全局参数的导数（TorchForce 的 `addEnergyParameterDerivative`）。要做另报。

**依据**：`docs/JAX_MLP_DESIGN.md` §3（做法 C）、§4.3–§4.6（已验收的部分与坑）；`docs/NEIGHBOR_LIST_DESIGN.md`（邻居表规则：§1.2 第 5、12 条，§2 "d_max ≤ 表的 cutoff"）；`molink/forces/__init__.py`（builder 契约）。

## 全局约束

- 运行期进程不 import jax（ARCH §1.1；用户 10-27 "openmm 带一个torch  加载能慢到爆炸"）。
- primary-context shim 照 11-19 的用户决定使用："第 2 步采用 primary-context shim；生产使用以真 OpenMM 验收通过为条件。"
- 对数超过导出容量就报错停下（用户 11-19 同意："对数超过导出容量就报错停下"）；不加别的门。
- 不改生产环境：`openmm_dev`、`openmm_dpa4c`、`openmm_8.6_dev`，以及 180 上的 `openmm_dev` 副本。
- 不改 `abi.h`、MOLINKForce 源码、`sdk/examples/jax_dpa4/`（旧版留作对照）。全局参数用 MOLINKForce 已有的 `addGlobalParameter` → `globals` 缓冲（`projects/openmm-kokkos/src/MOLINKForce.h:17-29`、`:108`）。
- OpenMM 版本：8.5.2（`openmm_dev`）为主，8.6.1（`openmm_8.6_dev`）另编一份插件、冒烟一次（任务 7）。插件用到的 9 个 OpenMM 内部头文件两版逐字相同（2026-11-24 比对）。
- 身份信息（插件版本、GPU 架构、导出形状）写进 meta，不用 hash。
- 对错验证在 180（2080 Ti）；构建和 CPU 导出在 181；fulda 只做计时，用前问 openmm-ES，并给用户计划表。
- 每个任务做完，同一步更新 `docs/JAX_MLP_DESIGN.md` §4 和实验目录的 RESULTS。

## 容易出问题、测试要专门覆盖的情形

1. **运行中对数超过容量**：期望第一次溢出后 1–2 步报错，信息里写出 `--capacity` / `--pair-capacity`，而不是悄悄截断。测试放在任务 3。
2. **`.pjrt` 和卡不匹配**（例如在 5090 上加载 sm_75 的产物）：期望 create 时报错并写出 meta 里记的架构，而不是 PJRT 的原始报错。测试放在任务 1。
3. **体系和导出不一致**（原子数、是否周期、元素）：期望 create 报错并提示重新导出。测试放在任务 1（原子数、周期）和任务 2（元素不在模型的 type_map 里时，导出就报错）。
4. **对表里的空槽让用户模型出 NaN**（例如对 r = 0 求 sqrt 的导数）：期望在空槽很多的情况下力仍然有限。测试放在任务 2（小模型），由导出工具统一给空槽填一个安全值。
5. **没开 shim**：期望结果正确但很慢，create 时打一行提示（只提示，不拦）。测试放在任务 1。

---

### 任务 1（X1）：通用导出工具 + 通用运行期模块，DPA4 改走它们

**文件**
- 新建 `molink/jaxmlp/__init__.py`：空，注释写明构建期才 import，`import molink` 不碰它。
- 新建 `molink/jaxmlp/export.py`：通用导出，从 `sdk/examples/jax_dpa4/export_dpa4.py` 的 `make_fn` / `brute_pairs` / `main` 中与模型无关的部分抽出来。
- 新建 `molink/jaxmlp/models/__init__.py`（空）、`molink/jaxmlp/models/dpa4.py`：DPA4 适配器，搬 `to_jax_params`、`load_model` 和三处绕法。
- 新建 `sdk/modules/jax_mlp/jax_mlp_module.cpp`：复制 `jax_dpa4_module.cpp` 后按下文改。
- 新建 `sdk/modules/jax_mlp/build.sh`：复制 `jax_dpa4/build.sh`，改源文件名、输出名为 `libmolink_jax_mlp.so`；`PROBE` 仍指向 `sdk/examples/jax_probe`，复用 `pjrt_util.h` 和 `third_party`。
- 新建 `tests/test_jaxmlp_export.py`：不用 GPU。
- 新建实验目录 `experiments/2026-11-2x_jaxmlp_base/`：`run_180.sh`、`compare_modules.py`、`RESULTS.md`。

**接口**
- 产出，供任务 2–5 使用：
  - 模型适配器协议：`load(config: dict, symbols: list[str]) -> model`。`model` 有三项：
    - `rcut_nm: float`；
    - `type_index(symbols) -> list[int]`：遇到不认识的元素时抛 `ValueError`，并写出元素名；
    - `edge_energy(src, dst, vec_nm, mask) -> jnp 标量（kJ/mol）`。其中 `src` 是邻居、`dst` 是中心，都是 int64[2·C2]；`vec_nm` = x[src] − x[dst]，float64[2·C2, 3]；`mask` 是 bool[2·C2]。
  - `export.make_fn(model, atype, n, cap, periodic, cap2=None) -> (fn, spec)`，`fn` 的签名与 meta 里的 `signature` 字段相同，和旧版逐字一致。
  - CLI：`python -m molink.jaxmlp.export --model <module:attr> --model-config <json> (--symbols … | --cfg … --case …) --capacity C [--pair-capacity C2] [--periodic] --out DIR [--eval-pos … --eval-box … --eval-tags …] [--matmul-precision highest]`。
  - meta.json 保留旧版全部字段，另加三项：`"format": "molink.jaxmlp/1"`、`"model_adapter": "<module:attr>"`、`"arch": null`（由 jaxc 编完后补写，见第 6 步）。
  - 运行期模块的实例配置与旧版相同：`{"plugin", "executable", "meta"}`。`describe()` 里的名字改为 `jax_mlp`。
  - **两种形式、全局参数（2026-11-24 加）**：
    - meta 加两个字段：`"form": "edges" | "positions"`，`"globals": [名字, …]`（可以为空）。
    - 按边形式的适配器写 `edge_energy(src, dst, vec_nm, mask, g)`；基本形式的适配器写 `energy(pos_nm, box, g)`，其中 `pos_nm` 是 float64[N,3]、`box` 是 float64[3,3]、`g` 是 float64[G]。适配器用 `globals = [名字, …]` 声明全局参数，不声明就是空。
    - 导出函数的签名：

      | 形式 | 签名 |
      |---|---|
      | 按边 | `(pos, pairs, counts, box, [globals f64[G]], forces_in, energy_in, flag_in)` |
      | 基本 | `(pos, box, [globals f64[G]], forces_in, energy_in, flag_in)` |

      方括号表示只有 G > 0 时才有这个输入。所以没有全局参数的 DPA4，签名和旧版逐字相同。输出两种形式都是 `(forces, energy, flag)`；基本形式没有对表，flag 原样传回。
    - 运行期模块按 meta 的 `form` 决定绑哪些缓冲：基本形式不要 `neighbor_pairs` / `neighbor_counts`；G > 0 时要 host 端的 `globals`（double[G]），每次 enqueue 异步拷到模块自己的设备缓冲，再作为 PJRT 输入传入（和 box 同一种做法）。
    - 全局参数的名字和顺序以 meta 为准。`JaxForce`（任务 5）按这个顺序调 `addGlobalParameter`，模块在 create 时核对个数。

**第 1 步：先写不用 GPU 的测试**（`tests/test_jaxmlp_export.py`，用 openmm_dev 的 python、`JAX_PLATFORMS=cpu`）

```python
"""molink.jaxmlp 导出工具（构建期，CPU）。不依赖 deepmd：用一个解析可算的玩具边模型。"""
import json
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from molink.jaxmlp import export  # noqa: E402


class Harmonic:
    """E = Σ_有向边 ½·k·(r − r0)²·½（每个无序对出现两次，各乘 ½）。"""
    rcut_nm = 0.5

    def type_index(self, symbols):
        bad = [s for s in symbols if s not in ("O", "H")]
        if bad:
            raise ValueError(f"unknown element(s) {bad}")
        return [0 if s == "O" else 1 for s in symbols]

    def edge_energy(self, src, dst, vec_nm, mask, g):
        r2 = jnp.sum(vec_nm * vec_nm, axis=1)
        r = jnp.sqrt(jnp.where(mask, r2, 1.0))
        return jnp.sum(jnp.where(mask, 0.25 * 100.0 * (r - 0.1) ** 2, 0.0))


def _run(fn, pos, pairs, cap, box):
    n = len(pos)
    buf = np.zeros((cap, 2), np.int32)
    buf[:len(pairs)] = pairs
    counts = np.array([0, len(pairs), cap], np.int32)
    return jax.jit(fn)(pos.astype(np.float32), buf, counts, np.asarray(box, np.float64),
                       np.zeros((n, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))


@pytest.mark.parametrize("cap2", [None, 8])
def test_energy_force_match_analytic(cap2):
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 1.0, (6, 3))
    box = np.eye(3) * 1.0
    m = Harmonic()
    fn, _spec = export.make_fn(m, m.type_index(list("OHHOHH")), 6, 15, True, cap2)
    pairs = export.brute_pairs(pos, box, m.rcut_nm)
    f, e, flag = _run(fn, pos, pairs, 15, box)
    # 参照：numpy 双精度解析式（最小镜像）
    e_ref, f_ref = 0.0, np.zeros_like(pos)
    for i, j in pairs:
        d = pos[j] - pos[i]
        d -= np.round(d / 1.0) * 1.0
        r = np.linalg.norm(d)
        e_ref += 0.5 * 100.0 * (r - 0.1) ** 2
        g = 100.0 * (r - 0.1) * d / r
        f_ref[i] += g
        f_ref[j] -= g
    # 坐标按 float32 进函数：判据取 float32 坐标舍入引起的一阶误差上界
    eps = 2.0 ** -24 * 1.0 * 100.0 * len(pairs)
    assert abs(float(e[0]) - e_ref) <= 4 * eps
    assert np.abs(np.asarray(f) - f_ref).max() <= 4 * 100.0 * 2.0 ** -24 * 10
    assert int(flag[0]) == 0


def test_masked_slots_finite():
    """空槽远多于有效对：力必须有限（导出工具统一给空槽填安全值）。"""
    m = Harmonic()
    fn, _ = export.make_fn(m, m.type_index(list("OH")), 2, 64, False, None)
    f, e, _ = _run(fn, np.array([[0, 0, 0], [0.12, 0, 0]]), np.array([[0, 1]]), 64, np.eye(3))
    assert np.isfinite(np.asarray(f)).all() and np.isfinite(float(e[0]))


def test_overflow_flag():
    m = Harmonic()
    fn, _ = export.make_fn(m, m.type_index(list("OHHOHH")), 6, 15, False, 2)
    pos = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [0.1, 0.1, 0], [0.1, 0, 0.1]])
    pairs = export.brute_pairs(pos, None, m.rcut_nm)
    assert len(pairs) > 2
    _f, _e, flag = _run(fn, pos, pairs, 15, np.eye(3))
    assert int(flag[0]) == 1


def test_unknown_element_rejected():
    with pytest.raises(ValueError, match="Xe"):
        Harmonic().type_index(["O", "Xe"])


class Spring:
    """基本形式：E = ½·k·|x0 − x1|²（不经对表），k 是全局参数。"""
    globals = ["k"]

    def energy(self, pos, box, g):
        d = pos[0] - pos[1]
        return 0.5 * g[0] * jnp.sum(d * d)


def test_positions_form_with_global():
    fn, spec = export.make_fn_positions(Spring(), 2, 1)
    assert len(spec) == 6
    pos = np.array([[0.0, 0, 0], [0.3, 0, 0]])
    for k in (100.0, 250.0):  # 换参数不重新导出
        f, e, flag = jax.jit(fn)(pos.astype(np.float32), np.eye(3), np.array([k]),
                                 np.zeros((2, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
        assert float(e[0]) == pytest.approx(0.5 * k * 0.09, rel=1e-6)
        assert np.asarray(f)[0, 0] == pytest.approx(k * 0.3, rel=1e-6)
        assert int(flag[0]) == 0


def test_edges_form_no_globals_signature_unchanged():
    """G = 0 的按边形式与旧 jax_dpa4 签名一致（7 个输入）。"""
    m = Harmonic()
    _fn, spec = export.make_fn(m, m.type_index(list("OH")), 2, 4, False, None)
    assert len(spec) == 7
```

**第 2 步**：跑这组测试，确认失败（`molink.jaxmlp` 还不存在）。
`cd /home/ruigengji/molink && JAX_PLATFORMS=cpu /home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m pytest tests/test_jaxmlp_export.py -q -p no:cacheprovider`
预期：ImportError。

**第 3 步：写 `molink/jaxmlp/export.py`**。原则是和旧版逐个运算对应，这样 DPA4 走新工具时 HLO 不变。

```python
"""构建期：基于边的 JAX MLP → 固定形状 StableHLO（+ CPU float32 参照），供 jaxc 编成 .pjrt，由 sdk/modules/jax_mlp 执行。
docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 1。由 sdk/examples/jax_dpa4/export_dpa4.py 抽出与模型无关的部分，
逐运算保持原顺序（DPA4 改走本工具后 HLO 应不变）。

导出函数签名（与 jax_dpa4 相同，模块按此绑定）:
  (pos f32[N,3] nm, pairs i32[C,2], counts i32[3] = (起点, 对数, 绑定容量), box f64[3,3] nm,
   forces_in f32[N,3] donate→0, energy_in f64[1] donate→1, flag_in i32[1] donate→2)
  -> (forces f32[N,3] kJ/mol/nm, energy f64[1] kJ/mol, flag i32[1])
模型适配器（--model module:attr，load(config, symbols) 返回）只需给 rcut_nm、type_index(symbols)、
edge_energy(src, dst, vec_nm, mask)：src = 邻居、dst = 中心（无序对展开成两条有向边），vec_nm = x[src] − x[dst]（最小镜像，nm）。
空槽的 vec_nm 由本工具填成 (2·rcut, 0, 0)，模型不必自己处理 r = 0。
"""
import argparse
import importlib
import json
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402

SIGNATURE = ("pos f32[N,3], pairs i32[C,2], counts i32[3], box f64[3,3], forces f32[N,3]->0, "
             "energy f64[1]->1, flag i32[1]->2")
FORMAT = "molink.jaxmlp/1"


def inv3(m, jnp):
    a, b, c = m[0], m[1], m[2]
    r0, r1, r2 = jnp.cross(b, c), jnp.cross(c, a), jnp.cross(a, b)
    return jnp.stack([r0, r1, r2], axis=1) / jnp.dot(a, r0)


def make_fn(model, atype, n, cap, periodic, cap2=None):
    import jax
    import jax.numpy as jnp
    compact = cap2 is not None
    rcut_nm = float(model.rcut_nm)
    del atype  # 元素由适配器在 load 时按 symbols 定死（type_index 已校验）；这里只为接口对称

    def min_image(d, box):
        if periodic:
            f = d @ inv3(box, jnp)
            d = (f - jnp.round(f)) @ box
        return d

    def edges(pos, i, j, m, box):
        d = min_image((pos[j] - pos[i]).astype(jnp.float64), box)  # 邻居 j − 中心 i
        src = jnp.concatenate([j, i]).astype(jnp.int64)
        dst = jnp.concatenate([i, j]).astype(jnp.int64)
        mask = jnp.concatenate([m, m])
        vec = jnp.concatenate([d, -d])
        if not getattr(model, "handles_padding", False):  # 空槽填 (2·rcut, 0, 0)，模型不会碰到 r = 0
            vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * rcut_nm, 0.0, 0.0]))
        return model.edge_energy(src, dst, vec, mask, jnp.zeros((0,), jnp.float64))  # G = 0 的情形

    def select(pos, pairs, counts, box):
        pos = jax.lax.stop_gradient(pos)
        idx = jnp.arange(cap, dtype=jnp.int32)
        valid = idx < jnp.minimum(counts[1], counts[2])
        i = jnp.clip(pairs[:, 0], 0, n - 1)
        j = jnp.clip(pairs[:, 1], 0, n - 1)
        d = min_image((pos[j] - pos[i]).astype(jnp.float64), box)
        r2 = jnp.sum(d * d, axis=1)
        m = valid & (r2 < rcut_nm * rcut_nm) & (r2 > 0.0) & (i != j)
        k = jnp.cumsum(m.astype(jnp.int32)) - 1
        tgt = jnp.where(m, k, cap2)
        ci = jnp.zeros(cap2, jnp.int32).at[tgt].set(i, mode="drop")
        cj = jnp.zeros(cap2, jnp.int32).at[tgt].set(j, mode="drop")
        nvalid = jnp.sum(m.astype(jnp.int32))
        cmask = jnp.arange(cap2, dtype=jnp.int32) < nvalid
        return ci, cj, cmask & (ci != cj), nvalid

    def energy(pos, ci, cj, cmask, box):
        return edges(pos, ci, cj, cmask, box)

    def energy_direct(pos, pairs, counts, box):
        idx = jnp.arange(cap, dtype=jnp.int32)
        valid = idx < jnp.minimum(counts[1], counts[2])
        i = jnp.clip(pairs[:, 0], 0, n - 1)
        j = jnp.clip(pairs[:, 1], 0, n - 1)
        d = min_image((pos[j] - pos[i]).astype(jnp.float64), box)
        r2 = jnp.sum(d * d, axis=1)
        m = valid & (r2 < rcut_nm * rcut_nm) & (r2 > 0.0) & (i != j)
        return edges(pos, i, j, m, box)

    def fn(pos, pairs, counts, box, forces_in, energy_in, flag_in):
        over = (counts[1] > cap) & (counts[1] <= counts[2])
        if compact:
            ci, cj, cmask, nvalid = select(pos, pairs, counts, box)
            e, g = jax.value_and_grad(energy)(pos, ci, cj, cmask, box)
            over = over | ((nvalid > cap2) & (counts[1] <= counts[2]))
        else:
            e, g = jax.value_and_grad(energy_direct)(pos, pairs, counts, box)
        return ((-g).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64),
                jnp.maximum(flag_in, over.astype(jnp.int32)))

    spec = (jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((cap, 2), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32), jax.ShapeDtypeStruct((3, 3), jnp.float64),
            jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.float64),
            jax.ShapeDtypeStruct((1,), jnp.int32))
    return fn, spec
```

  基本形式另写一个函数 `make_fn_positions`，同一个文件里：

```python
def make_fn_positions(model, n, n_glob):
    import jax
    import jax.numpy as jnp

    def energy(pos, box, g):
        return model.energy(pos.astype(jnp.float64), box, g)

    def fn(pos, box, *rest):
        if n_glob:
            g, forces_in, energy_in, flag_in = rest
        else:
            forces_in, energy_in, flag_in = rest
            g = jnp.zeros((0,), jnp.float64)
        e, grad = jax.value_and_grad(energy)(pos, box, g)
        return (-grad).astype(jnp.float32), jnp.reshape(e, (1,)).astype(jnp.float64), flag_in

    spec = [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((3, 3), jnp.float64)]
    if n_glob:
        spec.append(jax.ShapeDtypeStruct((n_glob,), jnp.float64))
    spec += [jax.ShapeDtypeStruct((n, 3), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.float64),
             jax.ShapeDtypeStruct((1,), jnp.int32)]
    return fn, tuple(spec)
```

  按边形式的 `make_fn` 也照这个写法加可选的 `g`：G = 0 时不加输入，`edge_energy` 收到长度为 0 的数组。上面贴出的那版是 G = 0 的情形，也就是 DPA4。
  lowering 时 donate 的下标随 G 移动：按边形式是 4–6 或 5–7，基本形式是 2–4 或 3–5。`nalias == 3` 的检查保留。

  说明：
  - 旧版把 `* 10.0`（nm→Å）和空槽占位 `where(mask, vec, [2·rcut_A, 0, 0])` 写在 energy 里。新版把这两步移到 DPA4 适配器的 `edge_energy` 开头，运算顺序不变。
  - 第 1 步的 `test_masked_slots_finite` 要求导出工具统一给空槽填安全值，所以 `edges()` 在调用 `model.edge_energy` 之前，先把空槽的 vec 换成 (2·rcut, 0, 0)。
    但这会给 DPA4 的 HLO 多加一个 select，旧新 HLO 就不再逐字相同。处理办法：适配器可以声明 `handles_padding = True`（DPA4 这样声明，自己做占位），这时工具跳过这一步；小模型不声明，由工具来填。
  - `brute_pairs` 和 `main`（CLI）从旧版原样搬来，只改三处：
    - 模型改用 `importlib` 按 `--model module:attr` 加载，并传入 `--model-config` 读出的 dict；
    - meta 多写 `format`、`model_adapter`、`arch: null` 三项；
    - `custom_call` 检查和 `nalias == 3` 检查保留。

**第 4 步：写 `molink/jaxmlp/models/dpa4.py`**。这是 `export_dpa4.py` 的 `to_jax_params`、`load_model` 原样搬过来，再加上：

```python
EV_TO_KJ = 96.48533212331002


class DPA4:
    handles_padding = True  # 空槽占位由本适配器做（与 export_dpa4.py 逐运算相同）

    def __init__(self, model, symbols, charge_spin):
        import jax.numpy as jnp
        self._m = model
        self.rcut_nm = float(model.get_rcut()) / 10.0
        self._rcut_A = float(model.get_rcut())
        self._n = len(symbols)
        self._atype = jnp.asarray(self.type_index(symbols), dtype=jnp.int64)
        self._cs = jnp.asarray([charge_spin], dtype=jnp.float64)

    def type_index(self, symbols):
        tm = list(self._m.get_type_map())
        bad = sorted({s for s in symbols if s not in tm})
        if bad:
            raise ValueError(f"dpa4: element(s) {bad} not in model type_map {tm}")
        return [tm.index(s) for s in symbols]

    def edge_energy(self, src, dst, vec_nm, mask, g):
        import jax.numpy as jnp
        vec = vec_nm * 10.0
        vec = jnp.where(mask[:, None], vec, jnp.array([2.0 * self._rcut_A, 0.0, 0.0]))
        out = self._m.call_common_lower_graph(self._atype, jnp.array([self._n], dtype=jnp.int64),
                                              jnp.stack([src, dst]), vec, mask, charge_spin=self._cs)
        return jnp.sum(out["energy_redu"]) * EV_TO_KJ


def load(config, symbols):
    """config: {"ckpt": <.pt>, "charge_spin": [0, 1]}。要在有 deepmd 的环境（openmm_dpa4c，只读使用）里跑。"""
    import jax
    import jax.numpy as jnp
    model = load_model(config["ckpt"], jax, jnp, len(symbols))
    return DPA4(model, symbols, [float(x) for x in config.get("charge_spin", (0.0, 1.0))])
```

**第 5 步**：跑第 1 步的测试，预期 6 passed。

**第 6 步：写运行期模块 `sdk/modules/jax_mlp/jax_mlp_module.cpp`**。复制 `sdk/examples/jax_dpa4/jax_dpa4_module.cpp`，只改下面几处：
- 文件头注释：说明这是通用 JAX MLP 模块，出处写原文件，并写明"meta 由 molink.jaxmlp.export 产出"。
- 所有 `[jax_dpa4]` 日志前缀改成 `[jax_mlp]`；`describe()` 里 `"name": "jax_dpa4"` 改成 `"jax_mlp"`；环境变量 `MOLINK_JAX_DPA4_COUNTS` 改成 `MOLINK_JAX_MLP_COUNTS`。
- create 里读完 meta 后加两项检查：
  - meta 里 `"signature"` 必须等于 `SIGNATURE` 常量（与 `export.SIGNATURE` 同一个字符串），否则报"executable exported with a different signature; re-export with molink.jaxmlp.export"。
  - meta 里 `"arch"` 不是 null 时，和本卡的 `cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR/MINOR)` 比较，不一致就报"executable compiled for sm_XY, this GPU is sm_ZW (recompile with jaxc on this GPU)"。这条对应前面第 2 种情形。
- **两种形式与全局参数**：
  - create 时读 meta 的 `form` 和 `globals`。基本形式不要求邻居表，也不检查 `neighbor_lists`；按边形式保持旧逻辑。
  - G > 0 时，create JSON 的 `"globals"` 个数必须等于 meta 的个数，否则报错并写出两边的名字。
  - `bind_buffers` 绑 host 端的 `globals`（double[G]）；每次 enqueue 用 `cuMemcpyHtoDAsync` 拷到模块自己的 `d_globals`。
  - PJRT 输入个数和顺序照前面的签名表；输出别名检查不变。
- create 末尾：如果 `create_ctx != primary`，就无条件打一行 stderr 提示："primary-context shim not active: results are correct but each step pays a context switch (~4 ms measured)"。这条对应第 5 种情形，只提示、不拦。
- 第 6 步的另一半：`jaxc` 编完后在 meta 里补写 `"arch": "sm_XY"`。不改 `jaxc.cpp`，由 `run_180.sh` 读 `nvidia-smi --query-gpu=compute_cap` 后用 python 写回 meta。

**第 7 步：在 181 上构建，并用旧、新两套工具各导出一次（只用 CPU）**

```bash
cd /home/ruigengji/molink
E=experiments/2026-11-2x_jaxmlp_base; P=/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks
I=experiments/2026-11-19_dpa4_openmm/inputs; CK=/home/ruigengji/MLP/DPA4/DPA4-OMol/DPA4-Mini-OMol25-100M-v20260820.pt
CXX=/home/ruigengji/miniforge3/envs/openmm_dev/bin/x86_64-conda-linux-gnu-c++ sdk/modules/jax_mlp/build.sh $E/build
DPY=/home/ruigengji/miniforge3/envs/openmm_dpa4c/bin/python
echo "{\"ckpt\": \"$CK\", \"charge_spin\": [0, 1]}" > $E/dpa4.json
# 旧工具（对照）
$DPY -I sdk/examples/jax_dpa4/export_dpa4.py --ckpt $CK --symbols O,H,H,O,H,H --capacity 15 --out $E/old_water2 --eval-pos $I/edge_in_pos.npy --eval-tags edge_in
$DPY -I sdk/examples/jax_dpa4/export_dpa4.py --ckpt $CK --cfg $P/cfg.npz --case cubic --capacity 46665 --out $E/old_cubic --eval-pos $I/cubic_pos.npy,$I/md_pos.npy --eval-box $I/cubic_box.npy --eval-tags cubic,md
# 新工具
PYTHONPATH=$PWD $DPY -m molink.jaxmlp.export --model molink.jaxmlp.models.dpa4:load --model-config $E/dpa4.json --symbols O,H,H,O,H,H --capacity 15 --out $E/new_water2 --eval-pos $I/edge_in_pos.npy --eval-tags edge_in
PYTHONPATH=$PWD $DPY -m molink.jaxmlp.export --model molink.jaxmlp.models.dpa4:load --model-config $E/dpa4.json --cfg $P/cfg.npz --case cubic --capacity 46665 --out $E/new_cubic --eval-pos $I/cubic_pos.npy,$I/md_pos.npy --eval-box $I/cubic_box.npy --eval-tags cubic,md
cmp $E/old_water2/model.mlir $E/new_water2/model.mlir && cmp $E/old_cubic/model.mlir $E/new_cubic/model.mlir && echo MLIR_IDENTICAL
```

  预期：`MLIR_IDENTICAL`，两份 `cpu_ref_*.npz` 的 E 和 F 逐位相同。
  如果 mlir 只差在函数名或 `loc`，记下差异，以第 8 步的 GPU 逐位对比为准。如果有实质差异（运算不同），回到第 3 步对照旧版逐运算查。

**第 8 步：在 180 上做 GPU 对比（冒烟，约 5 分钟）**
- `run_180.sh` 抄 `experiments/2026-11-19_dpa4_openmm/run_181.sh`，只改路径：
  - 插件用 `projects/openmm-kokkos/build/mb-20261120T163052/cuda`（M-B 版，含邻居表）；
  - Python 和 PJRT 插件用 180 本地副本 `/home/canna/miniforge3/envs/openmm_dev`；
  - shim 用 `projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so`。
  - 脚本先对 `old_*`、`new_*` 跑 `jaxc` 生成 `model.pjrt`，再补写 meta 里的 `arch`。
- `compare_modules.py` 复用 `sdk/examples/jax_dpa4/test_jax_dpa4_openmm.py` 的 `build()`、`group1()`，对 water2 的 edge_in 和 cubic 的 cubic / md 三个构型各建两个 Context：
  - Context A：旧模块 `libmolink_jax_dpa4.so` + `old_*`；
  - Context B：新模块 `libmolink_jax_mlp.so` + `new_*`。
  - 比较两边 group 1 的能量和力，要求**逐位相同**（`np.array_equal`）。依据：同一 HLO、同一卡、同一插件，执行是确定的。11-19 的单点里重复计算之差为 0（RESULTS §1）。
- 负对照，也在同一脚本里：
  1. 把 new_cubic 的 meta 复制一份，`arch` 改成 `"sm_120"`，期望 create 报错，信息里含 `recompile`。
  2. 去掉 `LD_PRELOAD` 再跑一次 Context B，期望 stderr 里有 `shim not active`，结果与开 shim 时相同（在 11-19 记的 shim 开 / 关差别范围内）。
- 基本形式 + 全局参数：
  - 用第 1 步测试里的 `Spring`（E = ½·k·|x0 − x1|²，k 是全局参数）导出，在 OpenMM 里和 `HarmonicBondForce`（r0 = 0、同一个 k）比能量和力。
  - 然后 `Context.setParameter("k", 2k)` 再比一次。两次都要求在 float32 坐标舍入的范围内一致。
  - 这一项同时验证了"基本形式不需要邻居表"和"改参数不用重新导出"。
- 先查 180 的负载（`nvidia-smi`、`uptime`），再跑。

**第 9 步**：写文档和 commit 草稿
- `experiments/2026-11-2x_jaxmlp_base/RESULTS.md` §1；`docs/JAX_MLP_DESIGN.md` §4 末尾加"4.7 通用底座 任务 1"；`docs/INDEX.md` 里的计划行更新状态。
- `.commit_drafts/<日期_时间>_jaxmlp_base_t1.md`：逐文件列出，不含 `build/`、`*.pjrt`、`old_*/`、`new_*/` 的大文件，`model.mlir` 也不提交。

---

### 任务 2（X2）：第二个模型，证明"换模型不改代码"

**文件**
- 新建 `molink/jaxmlp/models/pair_mlp.py`：小对势 MLP，参数存 npz，内置 `make_params`。
- 新建 `tests/test_jaxmlp_pair_mlp.py`：不用 GPU。
- 实验目录追加：`ref_pair_mlp.py`（CPU 双精度参照）、`pair_mlp_check.py`（180 GPU 单点 + 闭环）。
- **不改** `molink/jaxmlp/export.py`、`sdk/modules/jax_mlp/*`。验收时用 `cmp` 和任务 1 结束时的快照 `$E/snap_t1/` 比对，证明确实没改。

**接口**
- 用到任务 1 的适配器协议和 CLI。
- 产出 `pair_mlp.load(config, symbols)`；config 为 `{"params": <npz>}`。

**第 1 步：先写测试**

```python
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
from molink.jaxmlp import export  # noqa: E402
from molink.jaxmlp.models import pair_mlp  # noqa: E402


@pytest.fixture
def model(tmp_path):
    p = tmp_path / "p.npz"
    pair_mlp.make_params(str(p), species=["O", "H"], seed=0)
    return pair_mlp.load({"params": str(p)}, list("OHHOHH"))


def test_unknown_element(tmp_path):
    p = tmp_path / "p.npz"
    pair_mlp.make_params(str(p), species=["O", "H"], seed=0)
    with pytest.raises(ValueError, match="C"):
        pair_mlp.load({"params": str(p)}, ["O", "C"])


def test_grad_matches_fd(model):
    """导出函数的力 = −∂E/∂x：对 float64 的 edge_energy 直接做中心有限差分（h = 1e-5 nm）。
    判据：FD 截断误差 ~h²·|E'''|，本模型光滑、取 1e-6 相对。"""
    rng = np.random.default_rng(1)
    pos = rng.uniform(0, 1.2, (6, 3))
    box = np.eye(3) * 1.2
    e, f = pair_mlp.reference(model, pos, box)          # CPU float64，暴力对表，jax.grad
    h = 1e-5
    for a in range(6):
        for k in range(3):
            pp, pm = pos.copy(), pos.copy()
            pp[a, k] += h
            pm[a, k] -= h
            fd = -(pair_mlp.reference(model, pp, box)[0] - pair_mlp.reference(model, pm, box)[0]) / (2 * h)
            assert abs(fd - f[a, k]) <= 1e-6 * max(1.0, np.abs(f).max())


def test_export_matches_reference(model):
    pos = np.random.default_rng(2).uniform(0, 1.2, (6, 3))
    box = np.eye(3) * 1.2
    fn, _ = export.make_fn(model, model.type_index(list("OHHOHH")), 6, 15, True, 15)
    pairs = export.brute_pairs(pos, box, model.rcut_nm)
    buf = np.zeros((15, 2), np.int32); buf[:len(pairs)] = pairs
    f, e, _ = jax.jit(fn)(pos.astype(np.float32), buf, np.array([0, len(pairs), 15], np.int32), box,
                          np.zeros((6, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))
    e_ref, f_ref = pair_mlp.reference(model, pos.astype(np.float32).astype(np.float64), box)
    assert abs(float(e[0]) - e_ref) <= 1e-9 * max(1.0, abs(e_ref))
    assert np.abs(np.asarray(f, np.float64) - f_ref).max() <= 1e-5 * max(1.0, np.abs(f_ref).max())  # 输出 float32
```

**第 2 步**：跑测试，确认失败。

**第 3 步：写 `pair_mlp.py`**

```python
"""JAX 小对势 MLP（任务 2：证明底座换模型不改代码）。物理上不代表任何体系，只用于验证。
E = Σ_无序对 fc(r)·[A_ab·exp(−r/0.03) + MLP_ab(r)]，fc(r) = ½(cos(πr/rc) + 1)，rc = 0.5 nm；
MLP_ab：8 个高斯径向基 → 16（tanh）→ 1，按元素对 (a, b) 各一套参数（对称：用 min/max 索引）。单位 nm、kJ/mol。"""
import numpy as np

RC = 0.5
NB, NH = 8, 16


def make_params(path, species, seed):
    rng = np.random.default_rng(seed)
    t = len(species)
    np.savez(path, species=np.array(species), A=rng.uniform(50, 100, (t, t)),
             W1=rng.normal(0, 0.5, (t, t, NB, NH)), b1=rng.normal(0, 0.1, (t, t, NH)),
             W2=rng.normal(0, 0.5, (t, t, NH)), b2=rng.normal(0, 0.1, (t, t)))


class PairMLP:
    # 不声明 handles_padding：空槽由导出工具填 (2·rcut, 0, 0)

    def __init__(self, params, symbols):
        import jax.numpy as jnp
        self.species = [str(s) for s in params["species"]]
        self.rcut_nm = RC
        self._t = jnp.asarray(self.type_index(symbols), dtype=jnp.int64)
        self._p = {k: jnp.asarray(params[k]) for k in ("A", "W1", "b1", "W2", "b2")}
        self._mu = jnp.linspace(0.05, RC, NB)

    def type_index(self, symbols):
        bad = sorted({s for s in symbols if s not in self.species})
        if bad:
            raise ValueError(f"pair_mlp: element(s) {bad} not in {self.species}")
        return [self.species.index(s) for s in symbols]

    def edge_energy(self, src, dst, vec_nm, mask, g):
        import jax.numpy as jnp
        r = jnp.sqrt(jnp.sum(vec_nm * vec_nm, axis=1))
        a, b = self._t[src], self._t[dst]
        lo, hi = jnp.minimum(a, b), jnp.maximum(a, b)
        p = self._p
        rb = jnp.exp(-((r[:, None] - self._mu[None, :]) / 0.05) ** 2)
        h = jnp.tanh(jnp.einsum("ek,ekh->eh", rb, p["W1"][lo, hi]) + p["b1"][lo, hi])
        mlp = jnp.sum(h * p["W2"][lo, hi], axis=1) + p["b2"][lo, hi]
        fc = 0.5 * (jnp.cos(jnp.pi * jnp.minimum(r, RC) / RC) + 1.0)
        e = fc * (p["A"][lo, hi] * jnp.exp(-r / 0.03) + mlp)
        return 0.5 * jnp.sum(jnp.where(mask, e, 0.0))  # 每个无序对两条有向边


def load(config, symbols):
    return PairMLP(np.load(config["params"]), symbols)


def reference(model, pos, box):
    """CPU float64 参照：暴力对表 + jax.grad（不经导出工具的选对 / 压实，也不经 PJRT）。"""
    import jax
    import jax.numpy as jnp
    from molink.jaxmlp.export import brute_pairs
    pairs = brute_pairs(pos, box, RC)
    i, j = jnp.asarray(pairs[:, 0], jnp.int64), jnp.asarray(pairs[:, 1], jnp.int64)
    B = jnp.asarray(box)

    def E(x):
        d = x[j] - x[i]
        f = d @ jnp.linalg.inv(B)
        d = (f - jnp.round(f)) @ B
        src, dst = jnp.concatenate([j, i]), jnp.concatenate([i, j])
        return model.edge_energy(src, dst, jnp.concatenate([d, -d]), jnp.ones(2 * len(pairs), bool),
                                 jnp.zeros((0,), jnp.float64))

    e, g = jax.value_and_grad(E)(jnp.asarray(pos))
    return float(e), -np.asarray(g)
```

**第 4 步**：跑测试，预期 3 passed；再跑任务 1 的测试，预期仍是 6 passed。

**第 5 步：在 180 上导出、编译，做单点和闭环**
- 构建期导出用 openmm_dev 的 python，在 181 上用 CPU 跑：参数 `--model molink.jaxmlp.models.pair_mlp:load`，体系是 phaseA 的 cubic 306 原子构型，元素用 O / H，容量取全部原子对。
- GPU 部分在 180 上跑，由 `pair_mlp_check.py` 完成：
  - **单点**：取 cubic 和 md 两个构型。参照是 OpenMM 读回坐标后在 CPU 上用 float64 算的结果（`reference`）。
    判据：|ΔE| ≤ 2 × max(CPU float32 坐标与参照之差, 重复噪声)，力也同样判。这和 DPA4 的 single 判据同一写法，判据本身是 Claude 拟定的。
  - **闭环**：Langevin 300 K、0.5 fs，跑 500 步，每 100 步取 OpenMM 读回的坐标算 `reference`，比力。判据同单点。
    这里只验证"GPU 算得和参照一样"，不要求轨迹有物理意义；对数超过容量时会报错停下。
- 两部分合计约 3 分钟，属于冒烟。

**第 6 步：确认没改代码**：`cmp -r` 比较 `molink/jaxmlp/export.py`、`sdk/modules/jax_mlp/` 和 `$E/snap_t1/`。

**第 7 步**：RESULTS §2、`JAX_MLP_DESIGN.md` §4.7 补写，并写 commit 草稿。

---

### 任务 3（X3）：DPA4 边压实

**文件**：只新增实验脚本 `experiments/2026-11-2x_jaxmlp_base/count_pairs.py`、`compact_check.py`。导出工具里早有压实路径（任务 1 从旧版搬来的 `--pair-capacity`），不改代码。

**第 1 步：定 C2**：`count_pairs.py` 用 `export.brute_pairs` 数 cubic、md 两个构型在截断（0.6 nm）以内的原子对数，以及 11-19 NVE 轨迹末态（如果 `nve_dt0.5_183.npz` 里有坐标；没有就只用前两个）里的对数，取最大值 × 1.25 作为 C2。
1.25 没有依据，是 Claude 定的余量：定小了，第一次溢出就会报错（前面说的第 1 种情形），代价是重新导出再跑一次。

**第 2 步**：用新工具导出 `new_cubic_c2`，参数 `--capacity 46665 --pair-capacity C2`。

**第 3 步：在 180 上跑 `compact_check.py`**
- **单点**：压实版对 CPU float32 参照，判据同任务 2；压实版对不压实版，|ΔE|、|ΔF| 应在 11-19 记的重复噪声（`REP["cubic"]`）以内。
- **溢出负对照**：再导出一份 C2 = 实际对数 − 10 的版本，期望第一次 enqueue 之后 1–2 步内报错，信息里含 `--pair-capacity`。
- **计时**：同卡同脚本，压实版和不压实版各跑"预热 20 步、计 100 步"，三轮取中位数。不压实版要在 180 上重测，因为 11-19 的 72 ms/步是在 183 上量的，不能直接拿来比。

**第 4 步**：RESULTS §3 补写，并写 commit 草稿。

---

### 任务 4（X4）：拆开看 JAX 版 DPA4 为什么慢（只拆不改）

**文件**：沿用 `experiments/2026-11-20_dpa4_hlo_fusion/`（11-20 已开头，里面有 `make_dump_options.py`），按它 RESULTS 的"接着做"往下做。

**第 1 步**：`JAX_PLATFORMS=cpu openmm_dev/bin/python make_dump_options.py <out.pb> <dump_dir>` 生成带 `xla_dump_to` 的编译选项。如果 `env_option_overrides` 这样设不进去，就改设 `opts.executable_build_options.debug_options.xla_dump_to`。

**第 2 步**：在 180 上用 `jaxc` 编 `new_cubic`（不压实）和 `new_cubic_c2`（压实）两份，各约 10 秒 GPU 时间。

**第 3 步**：数 `*after_optimizations.txt` 里的 `fusion`，按 kind 分类（kLoop / kInput / kOutput / kCustom），再看有没有 cuBLAS gemm 的 custom-call。

**第 4 步**：开工时先查 180 上有没有 `nsys`（`which nsys`、`/opt/cuda/bin/nsys`）。有就对压实版跑 20 步取一份 profile，按 kernel 名汇总时间；没有就只交 HLO 统计，并在报告里写明"没有 nsys，没拆时间"，不另找机器。

**第 5 步**：RESULTS 补写，回答两件事：编译后有没有核融合、融合了几类；慢 5 倍主要差在哪（有时间数据才下结论，否则写进"未确认"）。写 commit 草稿。

---

### 任务 5（X5）：`JaxForce` 构造器 + 接进 `molink run`

**目标**：像 TorchForce 一样一行加进 System：`system.addForce(JaxForce("导出目录"))`；`molink run` 的 builder 也走同一个构造器。

**文件**
- 新建 `molink/jaxmlp/force.py`：
  - `JaxForce(model_dir, module=None, pjrt_plugin=None, force_group=None) -> MOLINKForce`。`module` 和 `pjrt_plugin` 不给时，取环境变量 `MOLINK_JAX_MLP_LIB`、`MOLINK_PJRT_PLUGIN`。
  - 按 meta 的 `globals` 依次调 `addGlobalParameter(名字, 默认值)`，默认值写在 meta 里，由适配器的 `globals_default` 给出，不给就是 0。
  - 按边形式时调 `addNeighborList("jax_mlp", 全部原子, [], rcut)`。
  - `import molinkforce` 放在函数里面。
  - 另给一个辅助函数 `ensure_neighbor_source(system, rcut, periodic)`：System 里没有带 cutoff 的 NonbondedForce 时，加一个参数全为 0 的。这个函数要用户显式调用，`JaxForce` 自己不往 System 里加别的 Force，和 TorchForce 一样只返回一个 Force。
  - 开工时先读 `projects/openmm-kokkos/src/CudaCalcMOLINKForceKernel.cpp` 里注册 interaction 的那段，确认 System 里完全没有 NonbondedForce 时插件能不能自己让 OpenMM 建表。能的话，这个辅助函数就不需要。
- 新建 `molink/forces/entries/jax_mlp.py`：builder，返回 MOLINKForce。System 里还没有带 cutoff 的 NonbondedForce 时，同时返回一个参数全为 0 的 NonbondedForce。
- 新建 `molink/forces/manifests/jax_mlp.yaml`：仿 `dpa4_deepmd.yaml`，`adapter.framework: jax`，`options.builder: "molink.forces.entries.jax_mlp:build"`。
- 新建 `tests/test_forces_jax_mlp.py`：不用 GPU，只测配置校验。
- 实验目录追加 `run_molink_180.sh`：抄 `experiments/2026-11-19_dpa4_molink_run/` 的做法。

**接口**
- 用到任务 1 的 meta 字段（`n_atoms`、`periodic`、`rcut_nm`）和模块实例配置 `{"plugin", "executable", "meta"}`。
- 实例配置：
  - `module`：`libmolink_jax_mlp.so` 的路径；
  - `pjrt_plugin`：PJRT 插件路径；
  - `model_dir`：包含 `model.pjrt` 和 `meta.json` 的目录；
  - `periodic`：必填，原因同 `dpa4_deepmd`；
  - `force_group`：可选。

**第 1 步：先写测试**

```python
import json
import pytest

mm = pytest.importorskip("openmm")
from molink.forces.entries import jax_mlp  # noqa: E402


def _meta(tmp_path, n=3, periodic=False, rcut=0.6):
    d = tmp_path / "m"; d.mkdir()
    (d / "meta.json").write_text(json.dumps({"format": "molink.jaxmlp/1", "n_atoms": n, "periodic": periodic,
                                             "rcut_nm": rcut}))
    (d / "model.pjrt").write_bytes(b"x")
    return str(d)


def _inst(d, periodic=False):
    return {"module": "/nonexistent.so", "pjrt_plugin": "/p.so", "model_dir": d, "periodic": periodic}


def test_atom_count_mismatch(tmp_path):
    s = mm.System(); [s.addParticle(1.0) for _ in range(4)]
    with pytest.raises(ValueError, match="3 atoms.*4"):
        jax_mlp.check(_inst(_meta(tmp_path)), s)


def test_periodic_mismatch(tmp_path):
    s = mm.System(); [s.addParticle(1.0) for _ in range(3)]
    with pytest.raises(ValueError, match="periodic"):
        jax_mlp.check(_inst(_meta(tmp_path, periodic=True), periodic=False), s)


def test_existing_nonbonded_cutoff_too_small(tmp_path):
    s = mm.System(); [s.addParticle(1.0) for _ in range(3)]
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic); nb.setCutoffDistance(0.5)
    [nb.addParticle(0, 0.1, 0) for _ in range(3)]; s.addForce(nb)
    with pytest.raises(ValueError, match="cutoff 0.5.*0.6"):
        jax_mlp.check(_inst(_meta(tmp_path)), s)


def test_needs_dummy_nonbonded(tmp_path):
    s = mm.System(); [s.addParticle(1.0) for _ in range(3)]
    assert jax_mlp.check(_inst(_meta(tmp_path)), s)["add_nonbonded"] is True
```

**第 2 步**：跑测试，确认失败。

**第 3 步：写 `jax_mlp.py`**。`check(instance, system) -> dict` 按顺序做下面这些：
- 读 meta，核对原子数和 `periodic`，报错信息里写出两边的数值；
- 找 System 里的 NonbondedForce。如果它用了 cutoff，cutoff 必须 ≥ `rcut_nm`，否则报错，因为 d_max 不能超过表的 cutoff（`NEIGHBOR_LIST_DESIGN.md` §2）；
- 如果没有 NonbondedForce，就返回 `add_nonbonded=True`；
- 如果有 NonbondedForce 但不用 cutoff，报错"此体系没有 OpenMM 邻居表"（同上文档 §1.2 第 12 条）。

`build(instance, system)` 先调 `check`，再调 `molink.jaxmlp.force.JaxForce(...)`（写法照抄 `test_jax_dpa4_openmm.build()`，下面是它做的事）：
- `setModuleLibrary`、`setModuleConfig` 传 `{"plugin", "executable", "meta"}`；
- `addNeighborList("jax_mlp", 全部原子, [], rcut)`；
- 需要时再加一个参数全为 0 的 NonbondedForce：周期体系用 `CutoffPeriodic`，否则用 `CutoffNonPeriodic`，cutoff 取 `rcut_nm`；
- 返回 Force 列表。
`import molinkforce` 放在函数里面，保持 `import molink` 轻量。

**第 4 步**：跑测试，预期 4 passed；再跑全量 `openmm_dev/bin/python -m pytest tests tests/observer tests/runtime`，预期 191 + 本计划新增的都通过。

**第 5 步：在 180 上端到端跑**：DPA4 cubic（压实版）经 `molink run`，driver 和 builder 写法同 11-19 的 `dpa4_molink_run`。
- 先跑 400 步，再跑"200 步 + 续 400 步"。期望续跑那次的末态，与一口气跑的同步数末态逐位相同（同 11-19 的验法）。
- 再把同一个模型直接用 `test_jax_dpa4_openmm.build()` 建，比较 100 步末态，期望逐位相同。
- 合计约 5 分钟，冒烟。

**第 6 步**：RESULTS §5、`JAX_MLP_DESIGN.md` §4.7、`docs/INDEX.md` 补写，并写 commit 草稿。

---

### 任务 6（X6）：fulda 5090 计时（只给计划表，你说"跑"才跑）

- 内容：DPA4 cubic，三项各跑"预热 20 步、计 100 步"，三轮：
  - 通用 JAX 模块不压实；
  - 通用 JAX 模块压实；
  - DeepmdForce（`.pt2` 在 fulda 上本机冻结的 sm_120 产物，11-19 已有）。
- `.pjrt` 在 fulda 上本机用 jaxc 编，约 10 秒。
- 用前先问 openmm-es-62，跑前、跑完都通知它。到时另交计划表。

### 任务 7：OpenMM 8.6.1 也编一份插件，冒烟一次

- 背景（2026-11-24 比对）：插件用到的 9 个 OpenMM 内部头文件两版逐字相同。两版的不同在环境：
  - Python 3.12 → 3.14，插件的 SWIG 绑定要对 3.14 再编一份；
  - CUDA 运行库 12.9 → 13 系，`openmm_8.6_dev` 里没有 libcudart；
  - `openmm_8.6_dev` 里的 jax 是 0.11.2，只有 CPU，没有 CUDA 的 PJRT 插件。
- 做法：
  - 照 `projects/openmm-kokkos/build/mb-20261120T163052` 的 CMake 配置，把 OpenMM 和 Python 指向 `openmm_8.6_dev`，新建构建目录 `build/mb86-<时间>`。不改插件源码。
  - 先查目标机器的负载；181 如果被别的项目占着就换机器，并先说明。
- 冒烟（180）：
  - 用 `openmm_8.6_dev` 的 Python 跑任务 2 的 `pair_mlp_check.py` 单点。导出产物不变，因为导出和 OpenMM 版本无关。
  - PJRT 插件先试 `openmm_dev` 里那份 `xla_cuda12`（只给路径，dlopen 加载，不往 8.6 环境装东西）。
  - 期望单点结果和 8.5.2 一致，在同一判据内。
- 如果 CUDA 12 的 PJRT 插件在 8.6 进程里加载失败，停下来报告，不在生产环境里装 CUDA 13 的 jax 插件。

## 不做

- 不改动 `sdk/examples/jax_dpa4/`、`sdk/examples/jax_probe/` 本身，它们保留作对照。
- 不把 M-B 组合（JAX 模块和别的模块共用一个 MOLINKForce）放进本计划。底座不依赖它；要做另报。
- 不提速：X4 只拆不改。
- 不做 openmm-ES 的 ML-CV。

## 未确认（Claude 推断）

- 任务 1 第 7 步期望 mlir 逐字相同：前提是 jax 的 `as_text()` 不带源码位置。旧导出的 mlir 有没有 `loc` 没查过。
- 任务 1 的"空槽安全值"放在工具里做，DPA4 靠 `handles_padding` 跳过：这么设计是为了保住 DPA4 的 HLO 不变；如果第 7 步表明多一个 select 不改变执行结果，可以去掉这个开关，改成工具统一处理。
- 任务 2 的判据沿用 DPA4 single 的写法（Claude 拟定；用户 11-19 认可的是 jax_probe 那套判据，对 DPA4 single 的判据没有单独表态）。
- 任务 3 里 C2 取最大值 × 1.25：余量没有依据，定小了的代价见正文。
- 180 上有没有 nsys：不知道，任务 4 开工时查。
- CUDA 12 的 PJRT 插件能不能在 `openmm_8.6_dev`（CUDA 13 系）的进程里用：不知道，任务 7 测。
- System 里完全没有 NonbondedForce 时，插件自己注册的 interaction 能不能让 OpenMM 建邻居表：没读那段代码，任务 5 开工时读。
