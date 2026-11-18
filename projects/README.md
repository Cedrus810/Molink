# projects/：并入 MOLINK 的项目快照

| 目录 | 来源 | 拷贝日期 | 正式版本在哪 |
|---|---|---|---|
| `openmm-kokkos/` | `/home/ruigengji/openmm_kokkos` | 2026-10-29 | **molink（本目录）**。最初选"拷贝快照，原项目照常"；随后用户 2026-10-29："我们最后 就只剩下 MOLINK 这个项目了" → 从 M2 起只在这里开发，原目录冻结、不删 |
| ~~`hamiltonianir/`~~ → **`../physics/hamiltonianir/`** | `/home/ruigengji/HamiltonianIR` | 2026-11-16 | **molink（本目录）**。原仓冻结、不删（见下方说明） |

## 用户决定（2026-10-29）

- "那么 我们 合并项目啊。。。"；选项问答中选了"代码搬进 molink"、"拷贝快照，原项目照常"。
- "openmm_kokkos 搬过去 剩下的暂时不管。。 那是未来计划 先把他俩 本质 俩性能调控设备融合"

## openmm-kokkos 快照说明

- 拷了：`src/`、`cuda-plugin/`、`tests/`、`docs/`、`benchmarks/`（不含 `systems/`）、`CMakeLists.txt`、`env.sh`、`CLAUDE.md`、`CONSTRUCTION_PLAN.md`、`OpenMM_Kokkos_Hybrid_Execution_Plan.md`。拷完 `src/`、`tests/` 与原目录逐文件比对一致。
- 没拷：`.git/`、`.commit_drafts/`、`__pycache__/`、`build/`、`build-k01/`、`third_party/`（Kokkos 安装）、`kokkos-5.2.2.tar.gz`、`results/`、`benchmarks/systems/`。
- **2026-10-29 M1 已在快照内构建并复跑通过**：构建目录 `openmm-kokkos/build-k01/cuda-plugin`，`KOKKOS_CUDA_DIR` 指向原目录 `third_party/kokkos-install-cuda-sm75`；命令见 `experiments/2026-10-29_M1_kokkos_snapshot/run_m1.sh`。
- **快照不能直接用默认参数构建：** `CMakeLists.txt` 按源码目录找 `third_party/kokkos-install-*`，这里没有。要在这里构建，需要把 `KOKKOS_*_DIR` 指向原目录的 `third_party/`。2026-10-30 已修正 `env.sh` 的 `PROJECT_ROOT`，现指向本目录的快照。
- **2026-10-29 起已偏离原目录**：M2 把 `KokkosForce` 插件栈改成 `MOLINKForce` 公共层 + 后端（`docs/MERGE_KOKKOS_PLAN.md` §3.1），删了 7 个被取代的源文件（原件仍在冻结的 `/home/ruigengji/openmm_kokkos/src/`），库名改为 `OpenMMMOLINK*`。改动清单见 `openmm-kokkos/docs/CHANGELOG.md`。
- **2026-11-01 依赖搬入（用户："那么这俩你做掉"）**：从冻结原目录只读拷入 `third_party/kokkos-install-{host,cuda-sm75,cuda-sm86}`（27 MB）、`results/`（27 MB）、`benchmarks/systems/`（35 MB）、`kokkos-5.2.2.tar.gz`（2 MB），共约 91 MB，NFS 上耗时 54 分钟。未拷 `kokkos-build-*`、`build*`（可重建的中间产物）。三份 `KokkosConfigCommon.cmake` 里写死的原目录路径已改成 molink 路径（CUDA 的 `Kokkos_CXX_COMPILER` 指向各自安装里的 `bin/nvcc_wrapper`，已核实与原源码树那份逐字节相同），改前文件存为同目录 `.orig`。`benchmarks/gpu_probe.pbs` 的输出目录、`experiments/2026-10-30_M2_validation/run_m2.sh` 的依赖根目录也改到 molink。改完后 molink 代码、CMake、脚本里已无对原目录的运行时引用。
- 快照里的 `CLAUDE.md` 是原项目的规则，原样保留未改；其中"只写 `~/openmm_kokkos/` 内"指的是原项目。在快照上工作时，以 molink 根目录的 `CLAUDE.md` 和本文件为准。
- **2026-10-30 M2 验证准备**：入口见 `experiments/2026-10-30_M2_validation/README.md`，每次新建构建和结果目录。旧 `adapters/openmm_plugin` 骨架停止构建/加载，源文件保留。M2 尚未编译、运行，不能沿用 M1 的 83/83 作为 M2 验收。

## hamiltonianir 快照说明（2026-11-16，Claude，kasuga 窗口）

- 用户原话（2026-11-16）："HamiltonianIR 这个项目现在存在 性有问题我想要合并进来"；"作为 KERNELCRAFT（如何安排项目） + HamiltonianIR（验证能不能合并项目） + molink 一个 共同项目的 底座"；
  对 Claude"要我按 KERNELCRAFT 的做法把 HamiltonianIR 搬进 molink 吗？只在 molink 开发、原仓冻结不删"答："好了对面搞定了。。。  对面做好了交接准备"。
- 对面窗口的交接：`hamiltonianir/docs/HANDOFF_MERGE_2026-11-16.md`（原仓同名文件，15:07 写完）。
- 15:12–15:19 `rsync -a` 整仓拷入（约 5 MB 量级，NFS 上 7.5 分钟）。拷了：除下列以外全部。没拷：`.git/`、`.commit_drafts/`（给原仓的提交草稿）、`.pytest_cache/`、`.hypothesis/`、`__pycache__/`。
- 核对：`diff -rq` 与原仓一致；在新位置跑全套 `JAX_PLATFORMS=cpu openmm_dev/bin/python -m pytest -q -p no:cacheprovider` → **244 passed**（131 s，kasuga01；与对面交接记录相同），
  import 路径确认来自本目录 `src/`；`./hamir validate examples/m0_demo.json` 正常。测试后唯一差异是 `cache/jax_compile/` 一条编译缓存元数据（测试写入，预期内）。
- 代码里没有写死原仓路径（`hamir` 按脚本所在目录定位）。整仓放在 `projects/` 下、目录结构不变，所以交接 §10 第 1 条（`Path(__file__).parents[3]` 找根目录）和第 3 条（测试按 `tests.*` 导入）不受影响；
  在本目录运行命令（`cd physics/hamiltonianir`）。
- 原仓 `/home/ruigengji/HamiltonianIR` 本窗口没有改动；从此只在这里开发（冻结是按 Claude 的提议、用户回复上句后执行，原仓里没有写冻结标记）。
- 拆进 molink 的哪一层（与 `molink/legality.py`、`molink/ir.py` 的重叠，HIR ↔ MOLINK 正式接口、最终调度权）未定，见交接 §11。
- **2026-11-16 下午已从 `projects/hamiltonianir/` 改名到 `physics/hamiltonianir/`**(同 NFS `mv`,内部结构不变;用户:"你整理好了  就行 保持 对openmm-ES 等外围支持  不变")。它已是 MOLINK 的正式模块(物理层),与 `compiler/kernelcraft/` 平级;本节保留作并入记录。
