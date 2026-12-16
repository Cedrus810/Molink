"""kernel 绑定表 + ctypes 加载器(03 批次 3;06 §1.3 kernel_binding)。

一个架构一份 .so(用户 2026-11-13:"75 一直编译到120 （一人一份）"):
    build/kernelcraft/sm_<arch>/libkernelcraft_v0.so,ARCHS = 75/86/89/120。
load() 按当前设备 compute capability 选库,并核对库内 kc_compiled_arch();
不匹配直接报错(不做 PTX JIT 回退——库里只有 SASS)。
环境变量 KERNELCRAFT_LIB_DIR 可覆盖 build/kernelcraft 根目录。

BINDINGS:内建 type → 符号与发射几何(V0 单 stream,01 §3)。批次 4 的执行器
按 IR 节点的 type 查本表,把 symbol/arch 写进 kernel_binding。
"""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

ARCHS = (75, 86, 89, 120)
ABI_VERSION = 16  # 16:kc_tpl_cv_group 通用 CSE(2026-12-16,P2.1);15:cv_torsion_table_bias / cv_table_bias 可更新表偏置、cv_rmsd_bias(2026-12-15);14:box = double[6] 约化三斜盒(pack_box,2026-12-09);13:torsion 共享模板(CSE lowering,2026-12-08);…5:energy_reduce 连续块(B1);6:V1-1 模板;7:执行器融合 op 码(V1-3);8:CUDA Graph 执行器(V1-4);9:kc_mem_info(V1-5);10:contact 单 block 模板(V1-6);11:kc_exec_forces(M-D);12:cv_torsion_bias + torsion batch(M-D 第二段)

# 每条逻辑发射实际起的 kernel 数(含内部固定顺序归约;批次 6 报 launch 数用)
KERNELS_PER_LAUNCH = {
    "force_zero": 1, "harmonic_bond": 2, "lj_cutoff": 2, "cv_distance_bias": 1,
    "cv_contact_bias": 4, "rmsd_observer": 1, "vv_v_half": 1, "vv_x": 1,
    "vv_v_half2": 1, "energy_reduce": 1, "kinetic_energy": 2,
    "cv_torsion_bias": 1,  # ABI 12
    "cv_torsion_table_bias": 1,  # ABI 15
    "cv_table_bias": 1,  # ABI 15
    "cv_rmsd_bias": 1,  # ABI 15
    "cv_bias": 1,  # ABI 15
}

# 可绑定 Context 全局参数的 bias 参数在发射记录里的位置(注册表 bindable 给出"能不能绑",这里给"在哪"):
#   unfused:单算子发射记录 dbls[i] 的下标(executor.lower);fused:融合组静态 dbls 表里每个成员 fused_stride 个
#   double,参数在其中的偏移(lowering/templates.pack_*)。M-D 第二段 D1 从 runtime/force_region.py 移来。
DBL_LAYOUT = {
    "cv_distance_bias": {"unfused": {"k": 0, "d0": 1}, "fused_stride": 2, "fused": {"k": 0, "d0": 1}},
    "cv_contact_bias": {"unfused": {"r0": 0, "k": 1, "c0": 2}, "fused_stride": 3,
                        "fused": {"r0": 0, "k": 1, "c0": 2}},
    "cv_torsion_bias": {"unfused": {"k": 0, "at": 1}, "fused_stride": 4, "fused": {"k": 0, "at": 1}},  # ABI 12
    "cv_rmsd_bias": {"unfused": {"k": 0, "at": 1}, "fused_stride": 2, "fused": {"k": 0, "at": 1}},  # ABI 15(不融合)
    "cv_bias": {"unfused": {"k": 0, "at": 1}, "fused_stride": 2, "fused": {"k": 0, "at": 1}},  # ABI 15(不融合)
}

# 执行器 op 码与发射记录(与 kc_api.h 一致)
OPCODES = {
    "force_zero": 1, "harmonic_bond": 2, "lj_cutoff": 3, "cv_distance_bias": 4,
    "cv_contact_bias": 5, "rmsd_observer": 6, "vv_v_half": 7, "vv_x": 8,
    "vv_v_half2": 9, "energy_reduce": 10, "kinetic_energy": 11,
    # V1-3 融合组(lowering 符号 → op 码)
    "kc_tpl_distance_batch": 12, "kc_tpl_contact_batch": 13, "kc_tpl_kick_drift": 14,
    "kc_tpl_contact_block": 15,  # V1-6
    "cv_torsion_bias": 16, "kc_tpl_torsion_batch": 17,  # ABI 12(M-D 第二段)
    "kc_tpl_torsion_shared": 18,  # ABI 13(torsion CSE lowering)
    "cv_torsion_table_bias": 19,  # ABI 15(可更新表偏置)
    "cv_table_bias": 20,  # ABI 15(通用表偏置)
    "cv_rmsd_bias": 21,  # ABI 15(RMSD 偏置)
    "cv_bias": 22,  # ABI 15(通用解析偏置)
    "kc_tpl_cv_group": 23,  # ABI 16(通用 CSE:唯一 CV 节点 + 多个偏置消费者)
}
# 融合 op 码在 C 侧计写次数的槽位(与 executor.cu out_slots 一致;Python 据此补齐成员实例写次数)
FUSED_OUT_POS = {12: (4, 5, 6), 13: (5, 6, 7, 8), 14: (4, 5), 15: (5, 6, 7), 17: (4, 5, 6), 18: (4, 5, 6),
                 23: (4, 5, 6, 7)}
# 融合组每次发射实际起的 kernel 数
KERNELS_PER_FUSED = {"kc_tpl_distance_batch": 1, "kc_tpl_contact_batch": 3,
                     "kc_tpl_kick_drift": 1, "kc_tpl_contact_block": 1, "kc_tpl_torsion_batch": 1,
                     "kc_tpl_torsion_shared": 1, "kc_tpl_cv_group": 1}
# V1-4 graph 模式(kc_exec_run 的 graph_mode)
GRAPH_MODES = {None: 0, "instantiate": 1, "update": 2}


class KCLaunch(C.Structure):
    _fields_ = [("op", C.c_int), ("slots", C.c_int * 12), ("ints", C.c_int * 4),
                ("dbls", C.c_double * 4)]

KC_OK, KC_ERR_CUDA, KC_ERR_ARG, KC_ERR_ALIAS, KC_ERR_INDEX = 0, 1, 2, 3, 4

BINDINGS = {
    "force_zero": {"symbol": "kc_force_zero", "launch": "grid(3N/256) × 256"},
    "harmonic_bond": {"symbol": "kc_harmonic_bond",
                      "launch": "grid(nb/256) × 256 + reduce 1×256"},
    "lj_cutoff": {"symbol": "kc_lj_cutoff",
                  "launch": "grid(32N/256) × 256(V0.1:一 warp 一粒子,O(N²))+ reduce 1×256"},
    "cv_distance_bias": {"symbol": "kc_cv_distance_bias", "launch": "1 × 1"},
    "cv_torsion_bias": {"symbol": "kc_cv_torsion_bias", "launch": "1 × 1"},
    "cv_torsion_table_bias": {"symbol": "kc_cv_torsion_table", "launch": "1 × 1"},  # ABI 15
    "cv_table_bias": {"symbol": "kc_cv_table", "launch": "1 × 256(单 block;组轴协作归约)"},  # ABI 15
    "cv_rmsd_bias": {"symbol": "kc_cv_rmsd_bias", "launch": "1 × 256(单 block:补全、归约、转动、施力)"},  # ABI 15
    "cv_bias": {"symbol": "kc_cv_bias", "launch": "1 × 256(同 cv_table_bias 的单 block)"},  # ABI 15
    "cv_contact_bias": {"symbol": "kc_cv_contact_bias",
                        "launch": "s: grid(na·nb/256) × 256 → reduce → f: 同 → e: 1 × 1"},
    "rmsd_observer": {"symbol": "kc_rmsd_observer", "launch": "1 × 256(单 block 两阶段归约)"},
    "vv_v_half": {"symbol": "kc_vv_v_half", "launch": "grid(3N/256) × 256"},
    "vv_x": {"symbol": "kc_vv_x", "launch": "grid(3N/256) × 256"},
    "vv_v_half2": {"symbol": "kc_vv_v_half2", "launch": "grid(3N/256) × 256"},
    "energy_reduce": {"symbol": None,
                      "launch": "执行器内 1 × 1,按算子表序求和(SS-5;见批次 4 RESULTS)"},
    "kinetic_energy": {"symbol": "kc_kinetic_energy",
                       "launch": "grid(N/256) × 256 + reduce 1×256"},
}

_P, _I, _L, _D, _S = C.c_void_p, C.c_int, C.c_long, C.c_double, C.c_size_t
_SIGS = {
    "kc_abi_version": [],
    "kc_compiled_arch": [],
    "kc_device_cc": [C.POINTER(C.c_int), C.POINTER(C.c_int)],
    "kc_malloc": [C.POINTER(C.c_void_p), _S],
    "kc_free": [_P],
    "kc_mem_info": [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)],
    "kc_memset0": [_P, _S],
    "kc_h2d": [_P, _P, _S],
    "kc_d2h": [_P, _P, _S],
    "kc_sync": [],
    "kc_reduce_sum": [_P, _L, _P],
    "kc_force_zero": [_P, _I],
    "kc_harmonic_bond": [_P, _P, _P, _I, _I, _D, _D, _P, _P, _P],
    "kc_lj_cutoff": [_P, _P, _P, _P, _I, _D, _D, _D, _P, _P, _P],
    "kc_cv_distance_bias": [_P, _P, _I, _I, _I, _D, _D, _P, _P, _P],
    "kc_cv_torsion_bias": [_P, _P, _I, _P, _I, _I, _D, _D, _D, _D, _P, _P, _P],  # ABI 12
    "kc_tpl_torsion_batch": [_P, _P, _I, _P, _P, _I, _P, _P, _P],              # ABI 12
    "kc_tpl_torsion_shared": [_P, _P, _I, _P, _P, _I, _I, _P, _P, _P],         # ABI 13
    "kc_cv_torsion_table": [_P, _P, _I, _P, _I, _I, _I, _P, _P, _P, _P],        # ABI 15
    "kc_cv_table": [_P, _P, _I, _P, _P, _I, _I, _I, _P, _P, _P, _P, _P],        # ABI 15
    "kc_cv_rmsd_bias": [_P, _P, _I, _P, _I, _P, _I, _D, _D, _P, _P, _P, _P],     # ABI 15
    "kc_cv_bias": [_P, _P, _I, _P, _P, _I, _I, _D, _D, _D, _D, _P, _P, _P, _P],  # ABI 15
    "kc_cv_contact_bias": [_P, _P, _P, _I, _P, _I, _I, _D, _I, _D, _D, _P, _P, _P, _P],
    "kc_rmsd_observer": [_P, _P, _I, _I, _P, _P],
    "kc_vv_v_half": [_P, _P, _P, _I, _D, _P],
    "kc_vv_x": [_P, _P, _I, _D, _P],
    "kc_vv_v_half2": [_P, _P, _P, _I, _D, _P],
    "kc_kinetic_energy": [_P, _P, _I, _P, _P],
    # V1-1 模板实例化(ABI 6)
    "kc_tpl_distance_batch": [_P, _P, _I, _P, _P, _I, _P, _P, _P],
    "kc_tpl_contact_batch": [_P, _P, _I, _P, _P, _P, _I, _L, _P, _P, _P, _P],
    "kc_tpl_kick": [_P, _P, _P, _I, _D, _P],
    "kc_tpl_drift": [_P, _P, _I, _D, _P],
    "kc_tpl_kick_drift": [_P, _P, _P, _P, _I, _D, _P, _P],
    "kc_tpl_contact_block": [_P, _P, _I, _P, _P, _P, _I, _P, _P, _P],   # V1-6
    "kc_kernel_info": [_I, C.POINTER(C.c_int), C.POINTER(C.c_int)],
    "kc_microbench": [_I, _L, _I, C.POINTER(C.c_double)],
    "kc_exec_run": [_P, _I, _P, _I, _P, _I, _P, _I, _I, _I, _P, _I, _P, _P, _P, _I,
                    _P, _P, _P, _I, _P],
    "kc_exec_forces": [_P, _I, _P, _I, _P],  # ABI 11(M-D)
}


class KCError(RuntimeError):
    def __init__(self, code, where, msg):
        super().__init__(f"{where}: code {code}:{msg}")
        self.code = code


BOX_DOUBLES = 6  # ABI 14:设备 box = {ax, by, cz, bx, cx, cy}(kernels/common.cuh kc_min_image)


def pack_box(box):
    """盒子 → 设备 box 布局 double[6](ABI 14,2026-12-09)。

    接受:3 个边长(正交盒);3×3 盒向量(行 = a、b、c,OpenMM 约化形式:a=(ax,0,0)、b=(bx,by,0)、c=(cx,cy,cz));
    已打包的 6 个数。约化形式里必须为 0 的三项不为 0 时报错(这种盒子装不进 6 个数)。"""
    import numpy as np
    b = np.asarray(box, dtype=np.float64)
    if b.shape == (3,):
        out = np.array([b[0], b[1], b[2], 0.0, 0.0, 0.0])
    elif b.shape == (3, 3):
        if b[0, 1] != 0 or b[0, 2] != 0 or b[1, 2] != 0:
            raise ValueError(f"box vectors are not in OpenMM reduced form (a_y, a_z, b_z must be 0): {b.tolist()}")
        out = np.array([b[0, 0], b[1, 1], b[2, 2], b[1, 0], b[2, 0], b[2, 1]])
    elif b.shape == (BOX_DOUBLES,):
        out = b.copy()
    else:
        raise ValueError(f"box must have shape (3,), (3, 3) or (6,), got {b.shape}")
    return np.ascontiguousarray(out)


def lib_root():
    env = os.environ.get("KERNELCRAFT_LIB_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[4] / "build" / "kernelcraft"


def library_path(arch):
    return lib_root() / f"sm_{arch}" / "libkernelcraft_v0.so"


class Lib:
    """ctypes 包装;每个调用检查返回码,非零即 KCError(带 kc_last_error)。"""

    def __init__(self, path):
        self._dll = C.CDLL(str(path))
        for name, args in _SIGS.items():
            fn = getattr(self._dll, name)
            fn.argtypes = args
            fn.restype = C.c_int
        self._dll.kc_last_error.restype = C.c_char_p
        self._dll.kc_tpl_instantiations.restype = C.c_char_p
        self.path = Path(path)
        self.arch = self._dll.kc_compiled_arch()

    def raw(self, name, *args):
        """调用并返回原始返回码(负向测试用)。"""
        return getattr(self._dll, name)(*args)

    def call(self, name, *args):
        rc = self.raw(name, *args)
        if rc != KC_OK:
            raise KCError(rc, name, self.last_error())
        return rc

    def last_error(self):
        return self._dll.kc_last_error().decode("utf-8", "replace")


def device_arch():
    """当前设备 compute capability(如 75);无 GPU/无驱动返回 None。
    用任一已编译的库查询(查询不依赖架构匹配)。"""
    for a in ARCHS:
        p = library_path(a)
        if p.exists():
            try:
                dll = C.CDLL(str(p))
            except OSError:
                return None
            ma, mi = C.c_int(), C.c_int()
            dll.kc_device_cc.argtypes = [C.POINTER(C.c_int), C.POINTER(C.c_int)]
            if dll.kc_device_cc(C.byref(ma), C.byref(mi)) != 0:
                return None
            return ma.value * 10 + mi.value
    return None


def load(arch=None):
    """按设备架构加载对应 .so;库内编译架构必须与设备一致。"""
    dev = device_arch()
    if dev is None:
        raise RuntimeError("无可用 GPU 或尚未构建(compiler/kernelcraft/tools/build_cuda.sh)")
    arch = dev if arch is None else arch
    if arch != dev:
        raise RuntimeError(f"请求 sm_{arch} 的库,但设备是 sm_{dev}(库里只有 SASS,不能跨架构)")
    if arch not in ARCHS:
        raise RuntimeError(f"设备 sm_{arch} 不在已编架构 {ARCHS}")
    lib = Lib(library_path(arch))
    if lib.arch != arch:
        raise RuntimeError(f"{lib.path} 编译架构 sm_{lib.arch} ≠ 设备 sm_{arch}")
    if lib.raw("kc_abi_version") != ABI_VERSION:
        raise RuntimeError(f"{lib.path} ABI 版本不符")
    return lib
