"""demo_deriv 的参照:只写能量(numpy,float64),力、维里由 `molink sdk check` 对它差分得到。要独立于 module.cu 写,不要照抄。"""
import numpy as np

GLOBALS = {"demo_deriv_scale": 1.0}   # 全局参数(Context 参数)与缺省值,顺序同模块里 b.globals 的下标


def energy(x, box, config, g):
    """x:N×3(nm,未折回);box:3×3(行是盒矢量)或 None;g:{全局参数: 值}。返回 kJ/mol。"""
    e = 0.0
    for i, j, r0, k in config["bonds"]:
        d = x[int(j)] - x[int(i)]
        if box is not None:
            s = d @ np.linalg.inv(box)
            d = (s - np.round(s)) @ box
        e += 0.5 * k * (np.linalg.norm(d) - r0) ** 2
    return g["demo_deriv_scale"] * e


def cases():
    """验收用的体系:{"name", "positions": N×3, "box": 3×3 或 None, "config": 模块的 config, "globals": 另取的一组参数值}。
    要有自己关心的形状:非周期、斜盒子、有原子不参与、键跨过盒子边界。各体系的 config 要不一样:几个实例误用同一份状态时才看得出来。"""
    rng = np.random.default_rng(1)
    tri = np.array([[3.0, 0.0, 0.0], [0.75, 2.75, 0.0], [-0.5, 0.5, 2.5]])
    bonds = lambda r0, k: [[i, i + 1, r0, k] for i in range(0, 30, 2)]     # 原子 30–39 不参与  # noqa: E731
    x = rng.uniform(0, 1, (40, 3)) @ tri
    x[1:30:2] = x[0:30:2] + rng.normal(0, 0.1, (15, 3))
    far = x.copy()
    far[1:30:2] += rng.integers(-1, 2, (15, 3)) @ tri                       # 键的一端在别的周期映像里
    return [{"name": "no box", "positions": x, "box": None, "config": {"bonds": bonds(0.15, 1.0e4)}, "globals": {"demo_deriv_scale": 0.3}},
            {"name": "rectangular", "positions": x, "box": np.diag([3.0, 2.8, 2.6]), "config": {"bonds": bonds(0.2, 5.0e3)}, "globals": {"demo_deriv_scale": 2.0}},
            {"name": "triclinic, across images", "positions": far, "box": tri, "config": {"bonds": bonds(0.1, 2.0e4)}, "globals": {"demo_deriv_scale": -1.0}}]
