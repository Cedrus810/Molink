"""链接原子(P18):二肽侧链甲基 CB、HB1–3(System 下标 10–13)进 ML 区域,切 CA(8)–CB(10),补一个 H。写区域文件和 5 原子对照的坐标。"""
import json, os  # noqa: E401
import numpy as np
from molink.jaxmlp import region
H = os.path.dirname(os.path.abspath(__file__)); O = f"{H}/../2026-12-22_region/models"; x = np.load(f"{O}/pos.npy"); s = json.load(open(f"{O}/region.json"))
assert s["atoms"] == list(range(22)) and [s["symbols"][i] for i in (8, 10, 11, 12, 13)] == ["C", "C", "H", "H", "H"] and 0.14 < np.linalg.norm(x[8] - x[10]) < 0.17
r = region.check({"n_system": len(x), "atoms": [10, 11, 12, 13], "symbols": ["C", "H", "H", "H"], "links": [{"inside": 10, "outside": 8, "distance_nm": region.LINK_NM["C"]}]})
json.dump(r, open(f"{H}/models/region.json", "w")); u = x[8] - x[10]
np.save(f"{H}/models/pos5.npy", np.vstack([x[10:14], x[10] + 0.109 * u / np.linalg.norm(u)]))
