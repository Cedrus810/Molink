"""MOLINKForce 各模块输出的组合与归约:读数(2026-12-22;docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md)。

权重、只观测的模块和统计在 module_graph / molink.compose 的配置里写。这里读结果:
  observe(context)            当前坐标做一次力评估(连只观测的模块与统计),返回各模块能量与力分歧
  energy_matrix(energies, W)  U_k = Σ_m W[k, m]·E_m:同一构型在多个 Hamiltonian(权重不同)下的能量
  parameter_derivative(...)   dE/dλ:λ 只作模块权重的参数时 = Σ 常数因子·E_m
观测不改变轨迹:积分器下一步会重算力,同 getState(groups=…)。
"""
from __future__ import annotations

from molink.forces.quantities import _forces, weights


def _reducing(system):
    return [f for f in _forces(system) if hasattr(f, "observe")]


def observe(context) -> list:
    """每个 MOLINKForce 一项:{"force_group", "energies": K 个(kJ/mol,未乘权重;不给力的模块为 NaN), "weights": K 个,
    "statistics": {名字: {"deviation": N 个 σ_i(kJ/mol/nm), "mean_forces": N×3, "max", "max_atom", "rms", "term_energies"}}}。
    σ_i = sqrt(Σ_t |F_t,i − F̄_i|² / M);rms 是 σ_i 的均方根。"""
    import numpy as np
    out = []
    for f in _reducing(context.getSystem()):
        f.observe(context)
        stats, energies = {}, np.asarray(f.getModuleEnergies(context))
        for i in range(f.getNumStatistics()):
            s = np.asarray(f.getStatisticsDeviation(context, i))
            a = int(np.argmax(s))
            stats[f.getStatisticsName(i)] = {"deviation": s, "mean_forces": np.asarray(f.getStatisticsMeanForces(context, i)).reshape(-1, 3),
                                             "max": float(s[a]), "max_atom": a, "rms": float(np.sqrt(np.mean(s ** 2))),
                                             "term_energies": np.array([energies[f.getStatisticsTerm(i, t)].sum() for t in range(f.getNumStatisticsTerms(i))])}
        out.append({"force_group": f.getForceGroup(), "energies": energies,
                    "weights": np.asarray(weights(f, context)), "statistics": stats})
    return out


def energy_matrix(energies, W):
    """energies:K 个或 T×K(每行一个构型);W:H×K。返回 H 个或 T×H。某个 Hamiltonian 里权重为 0 的模块不参与它的能量
    (模块能量可以是 NaN / inf,只影响用到它的那些 Hamiltonian)。"""
    import numpy as np
    e, w = np.asarray(energies, dtype=float), np.asarray(W, dtype=float)
    if w.ndim != 2 or e.shape[-1] != w.shape[1]:
        raise ValueError(f"energy_matrix: W must be H x {e.shape[-1]} (one column per module); got shape {w.shape}")
    return np.stack([e[..., r != 0] @ r[r != 0] for r in w], axis=-1) if len(w) else np.zeros(e.shape[:-1] + (0,))


def parameter_derivative(force, energies, name: str) -> float:
    """dE/dλ,λ = Context 参数 name,只作权重时有效。name 同时是进合力的某个模块(包括以它为权重的模块:
    U = λ·E(λ))自己的全局参数时报错:还差 w·∂E_m/∂λ,这里算不出。"""
    total, found = 0.0, False
    for m in range(force.getNumModules()):
        weighted = force.getModuleWeightParameter(m) == name
        found = found or weighted
        if force.getModuleObserveOnly(m):
            continue
        if weighted and force.getModuleWeight(m) != 0:
            total += force.getModuleWeight(m) * float(energies[m])
        # 反向汇总的模块(能量恒为 0)按权重加各模型的梯度时也绑这个参数,不改变能量
        if name in [force.getGlobalParameterName(i, m) for i in range(force.getNumGlobalParameters(m))] \
                and "grad_weight_globals" not in force.getModuleConfig(m):
            raise ValueError(f"parameter_derivative: {name!r} is also a parameter of module {m} itself")
    if not found:
        raise ValueError(f"parameter_derivative: no module weight uses {name!r}")
    return total
