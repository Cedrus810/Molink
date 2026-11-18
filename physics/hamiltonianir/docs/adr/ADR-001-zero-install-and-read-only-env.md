# ADR-001: 零安装开发模式;openmm_dev 环境只读

状态:已接受(2026-10-26,用户指定)· 全程有效

## 决策

- 解释器固定为 /home/ruigengji/miniforge3/envs/openmm_dev/bin/python;
- 禁止向该环境写入(pip/conda install、editable 安装一律不做);
- 包以 src 布局 + pyproject 的 pytest pythonpath=src + ./hamir 启动脚本
  (PYTHONPATH 注入)运行;
- JSON Schema 由 pydantic 导出,不引入 jsonschema 依赖。

## 后果

无环境污染、无安装步骤;第三方复现 = 拿到任意含依赖的 Python 3.12 +
设置 PYTHONPATH 即可(README 有命令)。CI 若上,须先固化环境指纹。
