"""module_graph 的 builder,另加一个零参数 NonbondedForce,让准入用的 System 是周期的(同 molink.forces.entries.jax_mlp 的做法)。"""
from molink.forces.entries import module_graph
from molink.jaxmlp.force import zero_nonbonded


def build(instance, system):
    return [zero_nonbonded(system.getNumParticles(), 0.7, True)] + module_graph.build(instance, system)
