"""Smoke test of the SWIG wrapper molinkforce (docs/ABI_MODULE_LOADER_DESIGN.md §2.6 A, §4 step 1).

Python builds the System and the MOLINKForce, then OpenMM runs it on CUDA:
  [1] abi_probe module (all standard buffers) vs a CustomExternalForce with the same global parameter, mixed precision;
      setParameter, getParticleParameters, cast / isinstance after system.getForce.
  [2] openmm-ES φ/ψ umbrella module on DHFR vs Reference CustomTorsionForce (same inputs as exp_abi_module_cuda,
      so the numbers can be compared with that C++ run).
  [3] XML round trip of a System holding a MOLINKForce from Python; backend-table queries and the M4 execution order.
Prints numbers; exits 1 on an exception or a failed structural check. No new numeric thresholds.

Environment: PYTHONPATH=<build>/cuda/python, OPENMM_KOKKOS_PLUGIN_DIR=<build>/cuda/plugins,
MOLINK_ABI_PROBE_LIB, MOLINK_ABI_MODULE_LIB, argv[1] = DHFR system dir.
"""
import math
import os
import random
import sys

import openmm as mm

import molinkforce

failures = 0


def check(ok, what):
    global failures
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    if not ok:
        failures += 1


def max_abs_diff(a, b):
    return max(abs(x[d] - y[d]) for x, y in zip(a, b) for d in range(3))


def group_state(ctx, mask):
    s = ctx.getState(getEnergy=True, getForces=True, groups=mask)
    e = s.getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
    f = s.getForces(asNumpy=False).value_in_unit(mm.unit.kilojoule_per_mole / mm.unit.nanometer)
    return e, [(v[0], v[1], v[2]) for v in f]


def probe_section(cuda):
    print("[1 abi_probe from Python, mixed, vacuum]")
    rnd = random.Random(7)
    n = 300
    pos, ref, k = [], [], []
    for _ in range(n):
        p = mm.Vec3(rnd.uniform(0, 3), rnd.uniform(0, 3), rnd.uniform(0, 3))
        pos.append(p)
        ref.append(p + mm.Vec3(rnd.uniform(-0.8, 0.8), rnd.uniform(-0.8, 0.8), rnd.uniform(-0.8, 0.8)))
        k.append(rnd.uniform(100, 2000) if rnd.random() < 0.6 else 0.0)

    def system(with_probe):
        s = mm.System()
        for _ in range(n):
            s.addParticle(12.0)
        if with_probe:
            f = molinkforce.MOLINKForce("abi.module")
            f.setModuleLibrary(os.environ["MOLINK_ABI_PROBE_LIB"])
            for name in ("k", "x0", "y0", "z0"):
                f.addPerParticleParameter(name)
            f.addGlobalParameter("s", 0.7)
            for i in range(n):
                f.addParticle([k[i], ref[i][0], ref[i][1], ref[i][2]])
        else:
            f = mm.CustomExternalForce("s*0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
            f.addGlobalParameter("s", 0.7)
            for name in ("k", "x0", "y0", "z0"):
                f.addPerParticleParameter(name)
            for i in range(n):
                f.addParticle(i, [k[i], ref[i][0], ref[i][1], ref[i][2]])
        f.setForceGroup(1)
        s.addForce(f)
        return s

    props = {"Precision": "mixed"}
    sys_mol, sys_cef = system(True), system(False)
    ctx_mol = mm.Context(sys_mol, mm.VerletIntegrator(0.001), cuda, props)
    ctx_cef = mm.Context(sys_cef, mm.VerletIntegrator(0.001), cuda, props)
    for c in (ctx_mol, ctx_cef):
        c.setPositions(pos)
    for s in (0.7, 2.5):
        for c in (ctx_mol, ctx_cef):
            c.setParameter("s", s)
        e_mol, f_mol = group_state(ctx_mol, 2)
        e_cef, f_cef = group_state(ctx_cef, 2)
        print(f"  [INFO] s={s}: E molink={e_mol:.6f} cef={e_cef:.6f} |dE|={abs(e_mol - e_cef):.3e}"
              f" max|dF|={max_abs_diff(f_mol, f_cef):.3e}")
    f = molinkforce.MOLINKForce.cast(sys_mol.getForce(0))
    check(molinkforce.MOLINKForce.isinstance(sys_mol.getForce(0)), "isinstance(system.getForce(0))")
    check(f.getBackend() == "abi.module" and f.getNumPerParticleParameters() == 4
          and f.getPerParticleParameterName(3) == "z0" and f.getNumGlobalParameters() == 1
          and f.getGlobalParameterName(0) == "s", "getters through cast")
    check(f.getParticleParameters(5) == [k[5], ref[5][0], ref[5][1], ref[5][2]], "getParticleParameters returns the list")
    t = molinkforce.MOLINKForce("abi.module")
    i = t.addTable("w", [2, 3])
    t.setTableValues(i, [float(v) for v in range(6)])
    check(t.getNumTables() == 1 and t.getTableName(0) == "w" and t.getTableShape(0) == [2, 3]
          and t.getTableValues(0) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "table API (addTable / getTableShape / getTableValues)")
    try:
        e = molinkforce.MOLINKForce("abi.module")   # a separate force: the probe System stays as built
        e.addPerParticleParameter("k")
        e.addParticle([1.0])
        e.addPerParticleParameter("w")
        raised = False
    except Exception as e:
        raised = "before addParticle" in str(e)
    check(raised, "C++ exception surfaces as a Python exception")
    return sys_mol, ctx_mol


def serialization_section(cuda, sys_mol, ctx_mol):
    print("[3 XML round trip and backend queries from Python]")
    xml = mm.XmlSerializer.serialize(sys_mol)
    back = mm.XmlSerializer.deserialize(xml)
    check(mm.XmlSerializer.serialize(back) == xml, "serialize -> deserialize -> serialize gives identical XML")
    f = molinkforce.MOLINKForce.cast(back.getForce(0))
    check(molinkforce.MOLINKForce.isinstance(back.getForce(0)) and f.getBackend() == "abi.module"
          and f.getNumGlobalParameters() == 1, "deserialized force is a MOLINKForce with its fields")
    ctx = mm.Context(back, mm.VerletIntegrator(0.001), cuda, {"Precision": "mixed"})
    ctx.setPositions(ctx_mol.getState(getPositions=True).getPositions())
    ctx.setParameter("s", ctx_mol.getParameter("s"))
    e1, f1 = group_state(ctx_mol, 2)
    e2, f2 = group_state(ctx, 2)
    check(max_abs_diff(f1, f2) == 0.0, f"deserialized System: same forces (|dE| {abs(e1 - e2):.3e})")
    check(molinkforce.MOLINKForce.getBackendParameterNames("kokkos.restraint") == ["k", "x0", "y0", "z0"]
          and molinkforce.MOLINKForce.getBackendGlobalSlots("kokkos.restraint") == [("scale", 1.0)]
          and [t["id"] for t in molinkforce.MOLINKForce.getBackendTasks("abi.tool_s")]
          == ["abi.tool_s/gather", "abi.tool_s/module", "abi.tool_s/scatter"], "backend-table queries")
    r = molinkforce.MOLINKForce("kokkos.restraint")
    r.setExecutionOrder(["kokkos.restraint/restraint"])
    check(r.getExecutionOrder() == ["kokkos.restraint/restraint"] and r.resolveExecutionOrder() == [0],
          "setExecutionOrder / getExecutionOrder / resolveExecutionOrder")


def torsion_section(cuda, dhfr):
    print("[2 openmm-ES φ/ψ module from Python, DHFR, mixed]")
    torsions = [[1260, 1262, 1264, 1275], [1262, 1264, 1275, 1277]]
    names = ["kappa_phi", "kappa_psi", "at_phi", "at_psi"]
    p0, p1 = [200.0, 150.0, -1.2, 2.9], [300.0, 100.0, 0.5, -0.5]
    with open(os.path.join(dhfr, "system.xml")) as fh:
        xml = fh.read()
    with open(os.path.join(dhfr, "state.xml")) as fh:
        state = mm.XmlSerializer.deserialize(fh.read())

    def build(molink):
        s = mm.XmlSerializer.deserialize(xml)
        if molink:
            f = molinkforce.MOLINKForce("abi.module")
            f.setModuleLibrary(os.environ["MOLINK_ABI_MODULE_LIB"])
            f.setModuleConfig('{"torsions": [[1260, 1262, 1264, 1275], [1262, 1264, 1275, 1277]]}')
            for name, v in zip(names, p0):
                f.addGlobalParameter(name, v)
            f.setForceGroup(1)
            s.addForce(f)
        else:
            for c in range(2):
                kappa, at = names[c], names[2 + c]
                f = mm.CustomTorsionForce(f"0.5*{kappa}*d^2; d = dt - 6.283185307179586*floor((dt + 3.141592653589793)"
                                          f"/6.283185307179586); dt = theta - {at}")
                f.addGlobalParameter(kappa, p0[c])
                f.addGlobalParameter(at, p0[2 + c])
                f.addTorsion(*torsions[c])
                f.setForceGroup(1)
                s.addForce(f)
        return s

    ctx_ref = mm.Context(build(False), mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx_mol = mm.Context(build(True), mm.VerletIntegrator(0.001), cuda, {"Precision": "mixed"})
    for c in (ctx_ref, ctx_mol):
        c.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
        c.setPositions(state.getPositions())
    for tag, p in (("P0 initial", p0), ("P1 after setParameter", p1)):
        for c in (ctx_ref, ctx_mol):
            for name, v in zip(names, p):
                c.setParameter(name, v)
        e_ref, f_ref = group_state(ctx_ref, 2)
        e_mol, f_mol = group_state(ctx_mol, 2)
        print(f"  [INFO] {tag}: E_ref={e_ref:.6f} |dE| molink={abs(e_mol - e_ref):.3e} max|dF| molink={max_abs_diff(f_mol, f_ref):.3e}")


def main():
    # `import openmm` already loaded OpenMM's own plugin directory (CUDA platform); only MOLINK's kernels are added here.
    loaded = mm.Platform.loadPluginsFromDirectory(os.environ["OPENMM_KOKKOS_PLUGIN_DIR"])
    check(any("OpenMMMOLINKCuda" in name for name in loaded), "libOpenMMMOLINKCuda.so loaded via plugin protocol")
    cuda = mm.Platform.getPlatformByName("CUDA")
    print(f"molinkforce from {molinkforce.__file__}")
    sys_mol, ctx_mol = probe_section(cuda)
    torsion_section(cuda, sys.argv[1])
    serialization_section(cuda, sys_mol, ctx_mol)
    print(f"== smoke_molinkforce: {'OK' if failures == 0 else 'FAILED'} ({failures} failures)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
