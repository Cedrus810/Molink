"""MACE-OFF24 medium 三臂的 OpenMM System(water306,周期 1.5 nm)。用户 2026-12-04:"可以 fulda启动"。
  cueq  : JaxForce(molink jax_mlp 模块)+ cuEquivariance uniform_1d(FP32;导出见 experiments/2026-12-03_mace_jax)
  naive : JaxForce,纯 JAX(FP32,无 custom_call)
  torch      : openmm-ml 1.6 的 MACE(mace-torch 0.3.16,PythonForce),FP32 e3nn 模型(torch_models/,make_torch_f32.py)
  torch_cueq : 同上,FP32 模型经 mace 转换器成 cueq 版(mace 官方的 cuEquivariance 加速)
  torch 两臂:openmm-ml 的 precision='single' 对原模型文件报 dtype 错,故用重构的 FP32 文件;returnEnergyType =
  'interaction_energy'(mace FP32 里 E0 求和有 ~0.6 eV 舍入),比较时在 FP64 里加回 E0。
JAX 臂另带一个零参数 NonbondedForce(只为邻居表,能量 0)。JAX 臂势能含 E0(FP64 常数);torch 臂不含。
openmm-ml 的 eV→kJ/mol 用 96.4853,JAX 臂用 96.48533212331002;比较时按此换算(相对差 3.3e-7)。
"""
import os

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

PHASEA = "/home/ruigengji/OpenMMML-DPA4C/experiments/2026-10-19_phaseA_checks"
HERE = os.path.dirname(os.path.abspath(__file__))
TORCH_MODELS = {"torch": os.path.join(HERE, "torch_models", "mace_off24m_f32.model"),
                "torch_cueq": os.path.join(HERE, "torch_models", "mace_off24m_f32_cueq.model")}
C = np.load(os.path.join(PHASEA, "cfg.npz"))
O = np.load(os.path.join(PHASEA, "omm.npz"))
SYM = [str(x) for x in C["cubic/sym"]]
BOX = np.asarray(C["cubic/box"], np.float64)
CONFS = {"cubic": np.asarray(C["cubic/pos"], np.float64), "md": np.asarray(O["md/pos"], np.float64)}
TORCH_EV = 96.4853
JAX_EV = 96.48533212331002


def topology():
    top = app.Topology()
    chain = top.addChain()
    el = {"O": app.element.oxygen, "H": app.element.hydrogen}
    for w in range(len(SYM) // 3):
        res = top.addResidue("HOH", chain)
        for s in SYM[3 * w:3 * w + 3]:
            top.addAtom(s, el[s], res)
    top.setPeriodicBoxVectors([mm.Vec3(*r) for r in BOX] * u.nanometer)
    return top


def system(arm, model_dir=None, lib=None):
    if arm in TORCH_MODELS:
        from openmmml import MLPotential
        return MLPotential("mace", modelPath=TORCH_MODELS[arm]).createSystem(topology(),
                                                                            returnEnergyType="interaction_energy")
    from molink.jaxmlp.force import JaxForce, ensure_neighbor_source, read_meta
    s = mm.System()
    for x in SYM:
        s.addParticle({"H": 1.008, "O": 15.999}[x])
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in BOX])
    ensure_neighbor_source(s, float(read_meta(model_dir)["rcut_nm"]), periodic=True)
    s.addForce(JaxForce(model_dir, module=lib, force_group=1))
    return s


def context(arm, integ, model_dir=None, lib=None):
    return mm.Context(system(arm, model_dir, lib), integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})


def state(ctx, forces=True):
    st = ctx.getState(getEnergy=True, getForces=forces, getPositions=forces)
    e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    if not forces:
        return e
    return (e, np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)),
            np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)))
