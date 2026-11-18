# ADR-007: 插件登记与退出(最小版;首例 JAXPBSA)

状态:**已接受**(2026-11-18,用户对"ADR-007 按这个草稿定下来可以吗?"答:"可以了";Claude 起草,kasuga 窗口)· 用户决定:身份逐字段比较、不用 hash(2026-11-18,对"登记里怎么判断'插件还是不是准入时那一个'?A 逐字段比较 / B 沿用 hash"答:"A  别hash  毕竟稍微升级版本就折腾一下会疯")· 影响:`docs/PROJECT_DESIGN.md` §6、§8;施工计划 `/home/ruigengji/molink/docs/PLAN_2026-11-18_H1_ADMISSION_LOOP.md` H1-4、H1-5

## 背景

三层分工 ADR 用户原话 7:"先过 HamiltonianIR 准入👉 …… 然后不用了我就可以拆了";原话 9:"就查一次+ … 类似插件库的东西"。
PROJECT_DESIGN §8 的生命周期(声明 → 准入 → 组合 → 执行 → 变化检测 → 重验 → 替换或退出 → 历史重放)里,"注册、依赖升级重验和归档治理尚未实现";
§6:"初期按单个真实案例需要实现,不预建通用构建或包管理系统"。ADR-006 第 7 条把登记 / 退出 / 身份比对留给本 ADR。

## 决策

1. **登记是一个目录**,每个插件一个子目录 `<registry>/<插件名>/`,内含:
   - `entry.json`:当前状态(`admitted` / `retired`)、声明全文、身份(第 2 条)、准入报告全文;
   - `history.jsonl`:每次准入、退出、重新准入追加一行(时间、动作、原因、当时的身份与报告)——**旧的永不删除**(PROJECT_DESIGN §8"拆掉时保留旧声明、实现身份与证据")。
   登记目录的位置由调用方给;JAXPBSA 首例用 MOLINK 仓根下的 `registry/`。
2. **身份逐字段记录与比较,不用 hash**(用户决定)。分两类:
   - **阻断类**(变了就拒跑,要求重新准入):
     - 声明:除 `config` 外的全部字段(输出名、类型、单位、选择、参数契约、入口);
     - `config` 的值:非路径值逐项比;是现存文件的路径 → 记 `{path, size}`,路径或大小变了阻断;
     - 体系:名字、粒子数、能量项的(名字、算子、条目数)列表、边界类型;
     - 准入时用的容差策略 id。
   - **记录类**(变了只警告、照跑,警告写进运行日志与 history):
     - `config` 里文件的修改时间(复制、touch 会改它,内容不一定变);
     - 实现:入口模块文件的路径、大小、修改时间;
     - 环境:Python、numpy、jax、openmm 等包的版本号。
   理由:按用户"稍微升级版本就折腾一下会疯",版本升级与文件挪动不强制重准入;声明、输入数据、体系这些决定"算的是什么"的东西变了才阻断。
3. **动作**(HamiltonianIR 侧 API,MOLINK 只调用):
   - `register(registry, decl, system, report, …)`:只收 `verdict == "admitted"` 的报告;已有同名且身份不同 → 旧条目整体进 history,新条目生效;
   - `check(registry, name, decl, system, …) -> (ok, diffs, warnings)`:状态必须是 `admitted`,阻断类逐字段相同;差异按字段名报出
     (如 `config.system_xml.size: 10483921 != 10484007`);
   - `retire(registry, name, reason)`:状态改 `retired`,条目与 history 原样保留;之后 `check` 拒绝;
   - 重新上线 = 重新准入 + `register`(不提供"取消退出"的捷径)。
4. **错误码**(append-only):
   - 身份变了 / 未登记 → 沿用 HI-PLG-007("admission absent, rejected, or stale");
   - **新增 HI-PLG-008**:插件已退出(retired)。与"过期"分开,因为退出是使用者的决定,不是变化检测的结果。

## 不做

- 依赖升级后的自动重验、自动停用(PROJECT_DESIGN §12 第 4 条仍未决);多插件互审;并发写登记的锁(单用户、单作业)。
- 文件内容逐字节比较:只比大小(阻断)与修改时间(警告)。同大小的内容改动查不出来——这是不用 hash、也不存副本的代价,写明在此。

## 后果

- semantics.md §5 追加 HI-PLG-008;新增 §7c 描述登记 / 退出。
- MOLINK `molink run` 的 observer 路径在启动前调 `check`(施工计划 H1-5;接口细节是决定点 4)。

## 未确认(Claude 推断)

- "版本升级只警告"是按用户原话推的范围;哪些包算"环境"、要不要把 jaxpbsa 自己的版本(它不在 openmm_dev 里安装,从 checkout 导入)也列进来,实施时按实际能读到的写。
- 登记放 MOLINK 仓根 `registry/`:也可以放作业目录(每个作业一份)。按"插件库"的说法放仓级。
