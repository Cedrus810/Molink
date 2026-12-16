# hdex — H-DEX Core（Hamiltonian Decomposition and Exchange）

- 设计稿：`/home/ruigengji/H-DEX/H-DEX_Project_1_and_1.5.md`
- 第一期施工计划（M0–M3）：`/home/ruigengji/H-DEX/docs/plans/2026-12-13-hdex-core-phase1-M0-M3.md`
- 接手状态：`/home/ruigengji/H-DEX/STATE.md`
- Task 0 审计：`docs/AUDIT_2026-12-15.md`
- 施工记录、偏离计划处、输出格式：`docs/NOTES_2026-12-15.md`
- GPU 模块构建：`src/hdex/pme/cuda/build.sh`（产物 `build/cross_pme/libhdex_cross_pme.so`）；GPU 测试需要 CUDA 平台和该库，缺则跳过
- 容差：`tolerance/POLICY.md`

运行（零安装）：

```bash
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
cd /home/ruigengji/molink/projects/hdex
PYTHONPATH=src:/home/ruigengji/molink $PY -m pytest tests/<子目录> -q -p no:cacheprovider
```

本目录只新增 H-DEX 自己的文件，不改 molink 已有代码（计划 D1）。
