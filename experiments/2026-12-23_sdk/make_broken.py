"""故意写错的模块,验收必须抓住。每个在模板上改一处。"""
import shutil, sys
sys.path.insert(0, "<repo>")
from molink import sdk
BAD = {"sign": ("molink::add_fixed(forces, stride, q.j, k, -c * d[k]);", "molink::add_fixed(forces, stride, q.j, k, c * d[k]);"),
       "image": ("    box.image(d, s);\n", "    for (int k = 0; k < 3; ++k) s[k] = 0;\n"),
       "accumulates": ("        cudaMemsetAsync(b.energy, 0, 8, s);\n", ""),
       "virial": ("s[a] * c * d[k]", "0.5 * s[a] * c * d[k]"),
       "global": ("b.globals[0], b.box", "1.0, b.box"),
       "shared_state": ("    molink::DeviceArray<Bond> bonds;", "    static inline molink::DeviceArray<Bond> bonds;")}
for k, (a, b) in BAD.items():
    d = f"broken/{k}"; shutil.rmtree(d, ignore_errors=True); sdk.new("demo_bonds", d)
    s = open(f"{d}/module.cu").read(); assert s.count(a) == 1, (k, s.count(a)); open(f"{d}/module.cu", "w").write(s.replace(a, b))
