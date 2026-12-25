"""委员会端到端(GPU,`molink run`)。e2e.py <pair|heavy>:pair = 两个 pair_mlp;heavy = DPA4 + MACE(都是训练好的水模型,306 原子)。
1 连续跑与中断续跑的表、构型一致;2 选中的构型另建单模型 Context 重算,分歧一致;3 加委员会不改变平均力轨迹;4 改阈值续跑被拒绝。"""
import glob, json, os, shutil, sys, time
sys.path.insert(0, "<repo>/experiments/2026-12-22_reduction")
from common import *  # noqa: F401,F403
from molink import compose
from molink.cli import main
from molink.forces import committee
CASE = sys.argv[1]
V = f"{R}/experiments/2026-12-22_virial/models"
MODELS = {"a": list(DIRS["a"].values()), "b": list(DIRS["b"].values())} if CASE == "pair" else \
         {"dpa4": [f"{V}/dpa4_v_{ARCH}"], "mace": [f"{V}/mace_{'' if ARCH == 'sm_75' else 'cueq_'}v_{ARCH}"]}
N, EVERY = (200, 20) if CASE == "pair" else (60, 10)
W = f"{os.path.dirname(os.path.abspath(__file__))}/out/{CASE}_{ARCH}"
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
fails = 0


def check(ok, what):
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)


def driver(m, i):
    pos = config("cubic")[2]
    return {"system": water("cubic"), "positions": pos, "box": config("cubic")[1], "integrator": mm.VerletIntegrator(5e-4), "platform": "CUDA",
            "properties": {"Precision": "mixed", "DeterministicForces": "true"}, "temperature": 300.0, "seed": 7}


def spec(select=None, committee_=True):
    s = {"molink_compose": 1, "execution": {"edge_sharing": "vectors", "concurrency": True}, "schedule": {"report": EVERY, "save": 2 * EVERY},
         "components": [{"id": k, "manifest": "jax_mlp", "instance": {"periodic": True, "model_dirs": d, "force_group": 1},
                         **({} if committee_ else {"weight": 0.5})} for k, d in MODELS.items()]}
    if committee_:
        s["committee"] = {"every": EVERY, **({"select": select} if select else {})}
    return s


def run(out, sp, n):
    p = f"{W}/{out}.json"; json.dump(sp, open(p, "w"))
    t = time.time()
    rc = main(["run", "--manifest", f"{compose.MANIFESTS}/compose.yaml", "--instance", p, "--driver", "e2e:driver", "--total-steps", str(n), "--out", f"{W}/{out}"])
    print(f"   {out} to step {n}: rc {rc}, {time.time() - t:.0f} s", flush=True)
    return rc


def table(out):
    return [r.split(",") for r in open(f"{W}/{out}/deviation.csv").read().splitlines()[1:]]


def close(a, b, tol):
    num = lambda r: np.array([float(x) for k, x in enumerate(r) if k not in (4, 7, 8, 9)] + [float(x) for x in r[8].split(";")])  # noqa: E731
    return len(a) == len(b) and all(x[4] == y[4] and x[7] == y[7] and np.allclose(num(x), num(y), rtol=tol, atol=0) for x, y in zip(a, b))


if __name__ == "__main__":
    rcs = [run("plain", spec(committee_=False), N), run("watch", spec(), N)]
    t = table("watch"); mx = np.array([float(r[3]) for r in t])
    print("   largest deviation per look (kJ/mol/nm):", np.round(mx, 2).tolist(), "rms", np.round([float(r[2]) for r in t], 2).tolist())
    E = [[float(r.split(",")[k]) for k in (2, 3)] for f in ("plain", "watch") for r in open(f"{W}/{f}/energies.csv").read().splitlines()[1:]]
    E = np.array(E).reshape(2, -1, 2)
    d = np.abs(E[0] - E[1]).max()
    # 模型本身两次运行就差 float32 量级:看能量差相对力的数值噪声
    check(rcs == [0, 0] and [int(r[0]) for r in t] == list(range(EVERY, N + 1, EVERY)) and not os.path.isdir(f"{W}/watch/selected"), f"no select: table only; energies vs the same weights without a committee differ by at most {d:.1e} kJ/mol (kinetic energy {E[0][0][1]:.0f})")
    above = float(np.median(mx)); sel = {"metric": "max", "above": above}
    k = 5 * EVERY if CASE == "pair" else 3 * EVERY   # 停在保存网格之外 -> 额外恢复点
    rcs = [run("a", spec(sel), N), run("b", spec(sel), k)]
    os.makedirs(f"{W}/b/selected", exist_ok=True); np.savez(f"{W}/b/selected/frame_{N + 1}.npz", step=N + 1)   # 恢复点之后留下的
    rcs.append(run("b", spec(sel), N))
    a, b, fa, fb = table("a"), table("b"), committee.load_selected(f"{W}/a"), committee.load_selected(f"{W}/b")
    want = [int(r[0]) for r in a if float(r[3]) > above]
    check(rcs == [0, 0, 0] and close(a, b, 1e-4) and [int(f["step"]) for f in fa] == want == [int(f["step"]) for f in fb] and want, f"threshold {above:.2f}: frames {want}; interrupted run gives the same table and frames")
    ref = {}
    for m, dirs in MODELS.items():
        s = water("cubic")
        compose.attach({"molink_compose": 1, "execution": {"edge_sharing": "vectors", "concurrency": False}, "components": [{"id": m, "manifest": "jax_mlp", "instance": {"periodic": True, "model_dirs": dirs, "force_group": 1}}]}, s, log=lambda q: None)
        ref[m] = mm.Context(s, mm.VerletIntegrator(5e-4), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    worst = [0, 0, 0]
    for f in fa:
        r = []
        for c in ref.values():
            c.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in f["box"]]); c.setPositions(f["positions"]); r.append(energy_forces(c))
        F = np.array([x[1] for x in r]); mean = F.mean(0); dev = np.sqrt(((F - mean) ** 2).sum(-1).mean(0))
        worst = np.maximum(worst, [np.abs(dev - f["deviation"]).max() / dev.max(), np.abs(mean - f["mean_forces"]).max() / np.abs(mean).max(), max(abs(x[0] - e) / abs(e) for x, e in zip(r, f["energies"]))])
    check(worst[0] <= 1e-4 and worst[1] <= 1e-4 and worst[2] <= 1e-6, f"saved frames evaluated with each model alone: deviation {worst[0]:.0e}, mean force {worst[1]:.0e}, energies {worst[2]:.0e}")
    check(run("b", spec({"metric": "max", "above": above + 1}), N + 2 * EVERY) == 1, "resume with another threshold is refused")
    ms = {k: json.load(open(f"{W}/{k}/run.json"))["ms_per_step"] for k in ("plain", "watch")}
    print("   ms/step of the whole call:", ms)
    print(CASE, "ALL PASS" if not fails else f"{fails} FAIL"); sys.exit(bool(fails))
