"""`molink run --driver s4_driver:build_simulation`:S4 溶剂化体系(23847 原子)的 OpenMM Simulation,CUDA mixed。
体系 / 力场同 2026-11-15 A2(a2_s4.system():S4_solvated.pdb + ff14SB/tip3p,PME 1.0 nm,HBonds);
状态(坐标、速度、盒子)取 S4_prod_final.xml;LangevinMiddle 300 K / 1 ps⁻¹ / 2 fs,随机种子固定(两次运行逐位可比)。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "2026-11-15_jaxpbsa_observer_acceptance"))


def build_simulation(manifest, instance):
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    import a2_s4
    sysm, top, _, _, _, _ = a2_s4.system()
    state = mm.XmlSerializer.deserialize((a2_s4.R / "data/md/S4_prod_final.xml").read_text())
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261118)
    # DeterministicForces(OpenMM 8.5.2 默认 'false'):两次运行的力累加顺序相同,A/B 才能逐位比较(H1-6 第二次)
    sim = app.Simulation(top, sysm, integ, mm.Platform.getPlatformByName("CUDA"),
                         {"Precision": "mixed", "DeterministicForces": "true"})
    sim.context.setState(state)
    return sim
