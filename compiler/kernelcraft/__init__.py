"""KERNELCRAFT V0:MD step 的 GPU 执行图编译器(Python 分析层)。

V0 范围与边界:docs/KERNELCRAFT_DESIGN_SUITE.md(索引)、
docs/KERNELCRAFT_CONSTRUCTION_PLAN_V0.md(批次)、
docs/KERNELCRAFT_STEP_SPEC_V0.md(输入规范)、
docs/KERNELCRAFT_IR_MODEL_V0.md(IR 与 pass)。

状态:批次 0(step spec 前端)已实现;批次 1–2(IR/Verifier)、3–6 待做。
零安装(D-1):本包不进 site-packages,测试经 tests/conftest.py 引导 sys.path。
"""

__version__ = "0.0.1"
