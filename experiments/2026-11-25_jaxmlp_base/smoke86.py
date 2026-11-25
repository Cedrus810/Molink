"""任务 7 冒烟:在 OpenMM 8.6.1(openmm_8.6_dev 的 Python 3.14)进程里跑 pair_mlp_gpu.py(同 8.5.2 时的 A 段),
最后从 /proc/self/maps 列出实际装进来的 OpenMM / CUDA 运行库路径(构建的 RPATH 把 openmm_dev/lib 排在前面,要看实际用的是哪套)。"""
import runpy
import sys

import openmm

print("openmm", openmm.__version__, openmm.version.git_revision, "python", sys.version.split()[0], flush=True)
script = sys.argv[1]
sys.argv = sys.argv[1:]  # 被跑的脚本看到的 argv[0] 是它自己
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    if e.code not in (0, None):
        raise
libs = sorted({ln.split()[-1] for ln in open("/proc/self/maps") if any(
    k in ln for k in ("libOpenMM", "libcudart", "libnvrtc", "molink", "xla_cuda"))})
print("loaded:", *libs, sep="\n  ", flush=True)
