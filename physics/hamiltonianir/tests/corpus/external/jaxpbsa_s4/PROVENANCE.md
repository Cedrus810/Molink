# S4 体系（来自 JAXPBSA，只读复制）

- 来源：`/home/ruigengji/JAXPBSA/data/prepared/`（`S4_system.xml`、`S4_complex.cif`、`S4_meta.json`），2026-11-16 用 `cp -p` 复制，对方仓库未做任何修改。
- 用途：ADR-005（导入 OpenMM System）的第一个真实宿主体系。
- 校验：两个文件的 sha256 与 `S4_meta.json` 记录一致（2026-11-16 核对）：
  - `S4_system.xml` = `9c3f833f7810b13a5bfae813f25200355507126e85841cfc818d7dcb7ee5a58d`（`system_sha256`）
  - `S4_complex.cif` = `78d8db8e33247315559a612fff6ecbe32a6a91e39d207d1bee68e7d1250b438e`（`canonical_sha256`）
- 内容：1SPS 的 C 链（SH2）+ F 链（磷酸化肽），1835 原子（受体 1655、配体 180），真空、NoCutoff，四种标准 Amber 力，907 条约束，见 ADR-005 背景表。
- 不要手改这三个文件；需要更新时从来源重新复制并重新核对 sha256。
