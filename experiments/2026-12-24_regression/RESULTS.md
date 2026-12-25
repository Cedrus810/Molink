# 新构建的全量 GPU 回归（2026-12-24，2080 Ti）

构建：插件、edge_builder `20261223d`，jax_mlp `20261224a`，KERNELCRAFT `20261222j`（没变）。脚本 `regress.sh`，在 181 上分两路跑，03:33–03:41。

| 项 | 结果 |
|---|---|
| reduction 45、virial_pair 10、virial_dpa4 4、virial_mace 4 | 全过 |
| committee_pair 4 | 全过 |
| committee_heavy 4（DPA4 + MACE） | 181 上显存不够，没跑成；183 上单独重跑全过（`out/committee_heavy_183.txt`） |
| region_static 4、region_run 1、tyk2_static 2、substrate 6 | 全过 |
| kernelcraft | 471 过、2 跳过，与 12-23 相同 |

显存不够：同一时间 LPSPLUS 的测试占着 8.3 GB，本回归自己又分了两路。committee_heavy 要单独占一张 2080 Ti。
机器上有别人的作业，各项用时不能当测速看。单元测试这次没有重跑（只改了 C++ 模块）。
