"""Task 5: |Delta_cached - Delta_direct| on ala2 (Reference), 4 states x 4 frames, relative to beta*sum|U|."""
import sys
sys.path.insert(0, "tests"); sys.path.insert(0, "tests/replica")
import numpy as np, openmm, openmm.unit as u
from conftest import load_ala2
from test_runner import ala2_aux, ala2_graph, T
from hdex.replica.exchange import log_acceptance
from hdex.replica.runner import KB
ts = load_ala2(); aux = ala2_aux(ts); graph = ala2_graph(aux); beta = 1 / (KB * T)
rng = np.random.default_rng(4)
frames = [ts.positions + rng.normal(0, 0.003, ts.positions.shape) for _ in range(4)]
ctx = openmm.Context(aux.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
ctx.setPeriodicBoxVectors(*ts.box)
def U(s, x):
    ctx.setPositions(x * u.nanometer); aux.set_state(ctx, graph.states[s])
    return ctx.getState(getEnergy=True).getPotentialEnergy()._value
phis = []
for x in frames:
    ctx.setPositions(x * u.nanometer); phis.append(aux.phi(ctx))
worst = 0
for i in range(4):
    for j in range(i + 1, 4):
        us = [U(i, frames[j]), U(j, frames[i]), U(i, frames[i]), U(j, frames[j])]
        direct = beta * (us[0] + us[1] - us[2] - us[3])
        cached = log_acceptance(graph.states[i].theta, graph.states[j].theta, phis[i], phis[j], beta)
        rel = abs(cached - direct) / (beta * sum(map(abs, us)))
        worst = max(worst, rel)
        print(f"({i},{j}) Delta direct {direct: .10f} cached {cached: .10f} diff {cached-direct: .2e} rel {rel:.2e}")
print("worst rel", worst)
