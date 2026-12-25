"""@NAME@ 的参照:只写能量(numpy,float64),力由 `molink sdk check` 对它差分得到。要独立于 module.cu 写,不要照抄。"""
import numpy as np

GLOBALS = {"@NAME@_scale": 1.0}   # 全局参数(Context 参数)与缺省值,顺序同模块里 b.globals 的下标


def energy(x, box, config, g):
    """x:N×3(nm,未折回);box:3×3(行是盒矢量)或 None;g:{全局参数: 值}。返回 kJ/mol。
    config 是体系的 config,体系写了 per_particle、tables 时也在里面(同名的键)。"""
    p, (table,) = np.asarray(config["per_particle"]["values"], float), config["tables"]
    d = x - p[:, 1:4]
    if box is not None:
        s = d @ np.linalg.inv(box)
        d = (s - np.round(s)) @ box
    c, u = np.asarray(table["values"], float), np.linalg.norm(d, axis=1) / config["spacing"]
    u = np.minimum(u, len(c) - 3)[:, None] - (np.arange(len(c)) - 1)      # 到第 m 个基函数中心的距离;三次 B 样条的闭式
    a = np.abs(u)
    basis = np.where(a < 1, 2 / 3 - a ** 2 + a ** 3 / 2, np.where(a < 2, (2 - a) ** 3 / 6, 0.0))
    return g["@NAME@_scale"] * float(p[:, 0] @ (basis @ c))


def cases():
    """验收用的体系:{"name", "positions": N×3, "box": 3×3 或 None, "config": 模块的 config, "globals": 另取的一组参数值,
    "per_particle": {"names", "values": N×P}, "tables": [{"name", "values"}]}。各体系的数值要不一样:几个实例误用同一份状态时才看得出来。"""
    rng = np.random.default_rng(1)
    tri = np.array([[3.0, 0.0, 0.0], [0.75, 2.75, 0.0], [-0.5, 0.5, 2.5]])
    x = rng.uniform(0, 1, (40, 3)) @ tri
    out = []
    for n, (name, box) in enumerate((("no box", None), ("rectangular", np.diag([3.0, 2.8, 2.6])), ("triclinic, across images", tri))):
        k = rng.uniform(100, 1000, 40)
        k[30:] = 0                                                        # 原子 30–39 不参与
        x0 = x + rng.normal(0, 0.1, x.shape)
        if n == 2:
            x0 = x0 + rng.integers(-1, 2, x.shape) @ tri                  # 参考点在别的周期映像里
        h = 0.05 * (n + 1)
        r = h * (np.arange(int(0.9 / h) + 3) - 1)
        out.append({"name": name, "positions": x, "box": box, "config": {"spacing": h}, "globals": {"@NAME@_scale": 0.5 - n},
                    "per_particle": {"names": ["k", "x0", "y0", "z0"], "values": np.column_stack([k, x0])},
                    "tables": [{"name": "c", "values": r ** 2 * (1 + n * r)}]})
    return out
