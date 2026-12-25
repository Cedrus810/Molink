"""来源坐标是配体半解耦(lambda_sterics = 0.5)的状态,放回完整的配体后有 H–H 坏接触(0.115 nm):用全 MM 极小化(CPU)。"""
import json, os
import numpy as np, openmm as mm
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
s = mm.XmlSerializer.deserialize(open(f"{M}/system_mm.xml").read()); X = np.load(f"{M}/pos.npy"); lig = json.load(open(f"{M}/region.json"))["atoms"]
c = mm.Context(s, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("CPU")); c.setPositions(X); c.applyConstraints(1e-6)
q = lambda: (lambda st: (st.getPotentialEnergy()._value, np.linalg.norm(np.asarray(st.getForces(asNumpy=True)._value), axis=1), np.asarray(st.getPositions(asNumpy=True)._value)))(c.getState(getEnergy=True, getForces=True, getPositions=True))  # noqa: E731
e0, f0, _ = q(); mm.LocalEnergyMinimizer.minimize(c, 10.0, 500); e1, f1, Y = q()
rest = np.setdiff1d(np.arange(len(X)), lig); g = np.linalg.norm(Y[lig][:, None] - Y[rest][None], axis=-1).min()
np.save(f"{M}/pos_min.npy", Y); np.save(f"{M}/pos_lig_min.npy", Y[lig])
print(f"energy {e0:.0f} -> {e1:.0f} kJ/mol; largest force {f0.max():.0f} -> {f1.max():.0f} kJ/mol/nm (ligand {f1[lig].max():.0f}); closest ligand-environment distance {g:.3f} nm; ligand moved at most {np.linalg.norm(Y[lig] - X[lig], axis=1).max():.3f} nm")
