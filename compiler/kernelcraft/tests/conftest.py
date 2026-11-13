"""零安装测试引导(批次 0/1;D-1:不向任何环境安装)。

把 `compiler/` 与 `tests/` 加进 sys.path:`import kernelcraft` 与
`import specutil` 可用——不写 pyproject、不做 editable 安装。
运行:openmm_dev 的 python -m pytest compiler/kernelcraft/tests
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # compiler/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/
