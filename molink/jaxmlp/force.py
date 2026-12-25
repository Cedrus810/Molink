"""JaxForce:像 openmm-torch 的 TorchForce 一样,一行把 JAX 导出的模型加进 OpenMM System(docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 5)。

    from molink.jaxmlp.force import JaxForce, ensure_neighbor_source
    ensure_neighbor_source(system, 0.6, periodic=True)   # 只有按边形式、且 System 里没有带 cutoff 的 NonbondedForce 时才需要
    system.addForce(JaxForce("导出目录"))                  # 导出目录 = molink.jaxmlp.export 的 --out(含 model.pjrt、meta.json)

运行时不 import jax:JaxForce 返回一个 MOLINKForce("abi.module"),模块是 sdk/modules/jax_mlp 的 libmolink_jax_mlp.so,
经 PJRT 执行导出的 .pjrt。全局参数按 meta 的名字、顺序、默认值 addGlobalParameter,Context.setParameter 改,下一次力评估生效。
需要的路径(参数不给时取环境变量):
  module        libmolink_jax_mlp.so                       MOLINK_JAX_MLP_LIB
  pjrt_plugin   JAX 的 CUDA PJRT 插件 xla_cuda_plugin.so    MOLINK_PJRT_PLUGIN
  MOLINKForce 的 CUDA kernel 插件目录                       OPENMM_KOKKOS_PLUGIN_DIR(设了就在第一次调用时 loadPluginsFromDirectory)
含 cuEquivariance 的导出(meta 格式 molink.jaxmlp/2):运行脚本必设 CUEQUIVARIANCE_OPS_U1D_ALGOS=4(用户 2026-12-04:"写脚本但是务必
文档提示之后所有人";experiments/2026-12-04_cueq_cache/RESULTS.md)。
生产使用要 primary-context shim(LD_PRELOAD libprimary_ctx_shim.so;用户 2026-11-19 的决定);没开时结果对但每步慢几 ms,模块打一行提示。
"""
from __future__ import annotations

import json
import os

_plugins_loaded = False


def read_meta(model_dir: str) -> dict:
    p = os.path.join(model_dir, "meta.json")
    if not os.path.isfile(p):
        raise ValueError(f"jax_mlp: {p} not found (model_dir must be a molink.jaxmlp.export --out directory)")
    meta = json.load(open(p))
    if meta.get("format") not in ("molink.jaxmlp/1", "molink.jaxmlp/2"):  # /2 = 含 cueq custom_call(模块负责装载)
        raise ValueError(f"jax_mlp: {p} is not from molink.jaxmlp.export (format molink.jaxmlp/1 or /2); re-export")
    return meta


def zero_nonbonded(n_atoms: int, cutoff_nm: float, periodic: bool):
    """参数全为 0 的 NonbondedForce(不贡献能量),只为让 OpenMM 建邻居表(docs/NEIGHBOR_LIST_DESIGN.md §2.7)。不加进 System。"""
    import openmm as mm
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic if periodic else mm.NonbondedForce.CutoffNonPeriodic)
    nb.setCutoffDistance(cutoff_nm)
    for _ in range(n_atoms):
        nb.addParticle(0.0, 0.1, 0.0)
    return nb


def neighbor_source_status(system, rcut_nm: float) -> bool:
    """System 能否给按边模型提供邻居表。返回 True = 还要加一个零参数 NonbondedForce;已有合格的返回 False;不合格抛 ValueError。"""
    import openmm as mm
    nbs = [system.getForce(i) for i in range(system.getNumForces()) if isinstance(system.getForce(i), mm.NonbondedForce)]
    if not nbs:
        return True
    nb = nbs[0]
    if nb.getNonbondedMethod() == mm.NonbondedForce.NoCutoff:
        raise ValueError("jax_mlp: the System's NonbondedForce has no cutoff, so there is no OpenMM neighbor list "
                         "(docs/NEIGHBOR_LIST_DESIGN.md §1.2 item 12); use a cutoff method")
    cutoff = nb.getCutoffDistance()
    cutoff = cutoff.value_in_unit(cutoff.unit) if hasattr(cutoff, "unit") else float(cutoff)
    if cutoff + 1e-12 < rcut_nm:
        raise ValueError(f"jax_mlp: NonbondedForce cutoff {cutoff:g} nm < model cutoff {rcut_nm:g} nm "
                         "(neighbor list d_max must not exceed the table cutoff)")
    return False


def neighbor_atoms(meta: dict) -> list:
    """模型要的邻居表的原子:区域模型(molink.jaxmlp.region)只要区域,其余是全部原子。"""
    r = meta.get("region")
    return list(r["atoms"]) if r else list(range(int(meta["n_atoms"])))


def ensure_neighbor_source(system, rcut_nm: float, periodic: bool):
    """按边模型需要 OpenMM 邻居表:System 里没有 NonbondedForce 时加一个零参数的并返回它;已有合格的返回 None。"""
    if neighbor_source_status(system, rcut_nm):
        nb = zero_nonbonded(system.getNumParticles(), rcut_nm, periodic)
        system.addForce(nb)
        return nb
    return None


def _load_plugins():
    global _plugins_loaded
    d = os.environ.get("OPENMM_KOKKOS_PLUGIN_DIR")
    if d and not _plugins_loaded:
        import openmm as mm
        mm.Platform.loadPluginsFromDirectory(d)
        _plugins_loaded = True


def JaxForce(model_dir: str, module: str | None = None, pjrt_plugin: str | None = None, force_group: int | None = None,
             list_name: str = "jax_mlp"):
    """返回配好的 MOLINKForce(一个 Force,同 TorchForce);调用方 system.addForce。"""
    meta = read_meta(model_dir)
    module = module or os.environ.get("MOLINK_JAX_MLP_LIB")
    pjrt_plugin = pjrt_plugin or os.environ.get("MOLINK_PJRT_PLUGIN")
    if not module:
        raise ValueError("JaxForce: module (libmolink_jax_mlp.so) not given and MOLINK_JAX_MLP_LIB not set")
    if not pjrt_plugin:
        raise ValueError("JaxForce: pjrt_plugin (xla_cuda_plugin.so) not given and MOLINK_PJRT_PLUGIN not set")
    _load_plugins()
    import molinkforce
    f = molinkforce.MOLINKForce("abi.module")
    f.setModuleLibrary(module)
    import uuid
    tag = f"jax-{uuid.uuid4().hex[:12]}"  # 2026-12-16: this instance's own overflow check (commit_checks scope)
    f.setModuleConfig(json.dumps({"tag": tag, "plugin": pjrt_plugin, "executable": os.path.join(model_dir, "model.pjrt"),
                                  "meta": os.path.join(model_dir, "meta.json")}))
    for name, default in zip(meta.get("globals", []), meta.get("globals_default", [])):
        f.addGlobalParameter(name, float(default))
    if meta["form"] == "edges":
        f.addNeighborList(list_name, neighbor_atoms(meta), [], float(meta["rcut_nm"]))
    if force_group is not None:
        f.setForceGroup(int(force_group))
    register_overflow_check(module, tag=tag)
    from molink.jaxmlp import vendor
    vendor.warn(model_dir)
    return f


def register_overflow_check(module: str, tag: str | None = None) -> None:
    """把模块 .so 的 molink_jax_mlp_check_overflow 登记为提交前检查（2026-12-08，molink.runtime.commit_checks）。
    同一路径的 .so 在进程里只装一次，这里 ctypes 打开的就是 MOLINKForce 插件用的那一份。旧版 .so 没有这个函数：
    只提示一次，照旧运行（溢出仍在下一次力评估时报错）。"""
    import ctypes

    from molink.runtime import commit_checks
    path = os.path.abspath(module)
    key = ("jax_mlp_overflow", path) + ((tag,) if tag else ())
    if key in commit_checks.registered():
        return
    lib = ctypes.CDLL(path)
    fn = getattr(lib, "molink_jax_mlp_check_overflow", None)
    # 2026-12-16:tag = 模块 config 的 "tag";库有 _tag 版本时只查这个实例,检查只属于带这个 tag 的 Context
    ft = getattr(lib, "molink_jax_mlp_check_overflow_tag", None) if tag else None
    if ft is not None:
        ft.argtypes, ft.restype = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t], ctypes.c_int
        tb = tag.encode()

        def check_tag():
            buf = ctypes.create_string_buffer(1024)
            bad = ft(tb, buf, len(buf))
            if bad != 0:
                raise RuntimeError(f"jax_mlp ({path}, tag {tag}): {buf.value.decode(errors='replace')}; the results "
                                   "since the last checkpoint are not committed")

        commit_checks.register(key, check_tag, scope=tag)
        return
    if fn is None:
        print(f"NOTE: {path} has no molink_jax_mlp_check_overflow (built before 2026-12-08): edge-capacity "
              "overflow is reported at the next force evaluation only, not checked before checkpoints", flush=True)
        commit_checks.register(key, lambda: None)
        return
    fn.argtypes, fn.restype = [ctypes.c_char_p, ctypes.c_size_t], ctypes.c_int

    def check():
        buf = ctypes.create_string_buffer(1024)
        bad = fn(buf, len(buf))
        if bad != 0:
            raise RuntimeError(f"jax_mlp ({path}): {buf.value.decode(errors='replace')}; the results since the last "
                               "checkpoint are not committed")

    commit_checks.register(key, check)
