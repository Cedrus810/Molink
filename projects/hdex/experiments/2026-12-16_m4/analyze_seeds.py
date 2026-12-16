"""Multi-seed physical-state comparison (CPU only, reads finished trajectories): plain MD vs rank-1 HREX vs Cross-PME
HREX on ala2. User 2026-12-16 plan: MD x 4 new seeds (40 ns), rank-1 HREX x 2, Cross-PME HREX x 2 (4 x 10 ns), plus the
earlier runs (run1: MD seed 12 + rank-1 HREX seed 11; run_cross: Cross-PME HREX seed 11).

Usage: PYTHONPATH=src $PY experiments/2026-12-16_m4/analyze_seeds.py [out_dir]   (default experiments/2026-12-16_m4/seeds_summary)
Writes out_dir/{per_run.csv, summary.json, fes_methods.npz, fes_methods.png}. Runs whose trajectory is missing or
short (unfinished job) are listed and skipped.

Per run: populations of alphaR / beta_PII / alphaL (regions as in analyze_fes.py), block-bootstrap 95% CI (50 blocks,
2000 resamples), basin free energies dG(alphaR - beta) = -kT ln(p_aR / p_beta), dG(alphaL - beta), ESS of cos(phi),
cos(psi). Per method: seed mean, between-seed SD, standard error. Method vs MD: Welch t-test on the per-seed values
(seeds are the independent units; within-run bootstrap is not used for this test). Calibration: MD between-seed SD
compared with the mean within-run bootstrap SD (if seeds scatter much more than the bootstrap says, the per-run CIs
are too narrow). 2D FES per method from the pooled histogram; dF = F_method - F_MD with a seed-bootstrap 95% CI
(resample whole runs within each method).
"""
import csv, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src"); sys.path.insert(0, "tests")
from hdex.analysis.ess import ess

T0 = time.time()
def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

E = Path("experiments/2026-12-16_m4")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else E / "seeds_summary"
OUT.mkdir(parents=True, exist_ok=True)
N_FRAMES = {"md": 40000, "hrex": 10000}  # expected frames (1 ps each); shorter = unfinished, skipped
N_BLOCKS, N_BOOT, NBIN = 50, 2000, 36
KT = 0.0083144626 * 300.0
rng = np.random.default_rng(20261216)

# (method, seed, kind, trajectory files)
RUNS = [("MD", 12, "md", [E / "run1/md/traj.dcd"]),
        ("rank1", 11, "hrex", sorted((E / "run1/hrex").glob("segment_*/physical.dcd"))),
        ("cross", 11, "hrex", sorted((E / "run_cross/hrex").glob("segment_*/physical.dcd")))]
for s in (21, 22, 23, 24):
    RUNS.append(("MD", s, "md", [E / f"run_seeds/md_s{s}/md/traj.dcd"]))
for m, seeds in (("rank1", (31, 32)), ("cross", (41, 42))):
    for s in seeds:
        RUNS.append((m, s, "hrex", sorted((E / f"run_seeds/{m}_s{s}/hrex").glob("segment_*/physical.dcd"))))

import mdtraj as md
from conftest import load_ala2

TOP = md.Topology.from_openmm(load_ala2().topology)
IDX = np.array([[4, 6, 8, 14], [6, 8, 14, 16]])
EDGES = np.linspace(-180, 180, NBIN + 1)
REG = ("alphaR", "beta_PII", "alphaL")


def regions(a):
    phi, psi = a[:, 0], a[:, 1]
    aL = phi > 0
    aR = (~aL) & (psi > -120) & (psi <= 50)
    return {"alphaR": aR, "beta_PII": (~aL) & ~aR, "alphaL": aL}


def counts(a):
    h, _, _ = np.histogram2d(a[:, 0], a[:, 1], bins=[EDGES, EDGES])
    return h


def dG(pa, pb):
    return float(-KT * np.log(pa / pb)) if pa > 0 and pb > 0 else float("nan")


rows, hists, skipped = [], {}, []
for method, seed, kind, files in RUNS:
    files = [f for f in files if f.exists()]
    if not files:
        skipped.append((method, seed, "missing"))
        continue
    try:
        t = md.join([md.load_dcd(str(f), top=TOP) for f in files])
    except Exception as e:  # file still being written
        skipped.append((method, seed, f"unreadable: {e}"))
        continue
    if t.n_frames < N_FRAMES[kind]:
        skipped.append((method, seed, f"{t.n_frames} frames < {N_FRAMES[kind]}"))
        continue
    a = np.degrees(md.compute_dihedrals(t, IDX))
    reg = regions(a)
    L = len(a) // N_BLOCKS
    bl = np.arange(N_BLOCKS * L).reshape(N_BLOCKS, L)
    bp = {k: np.empty(N_BOOT) for k in REG}
    for i in range(N_BOOT):
        sel = bl[rng.integers(0, N_BLOCKS, N_BLOCKS)].ravel()
        for k in REG:
            bp[k][i] = reg[k][sel].mean()
    p = {k: float(reg[k].mean()) for k in REG}
    row = {"method": method, "seed": seed, "frames": len(a)}
    for k in REG:
        row[f"p_{k}"] = p[k]
        row[f"p_{k}_boot_sd"] = float(np.std(bp[k], ddof=1))
        row[f"p_{k}_ci_lo"], row[f"p_{k}_ci_hi"] = (float(x) for x in np.percentile(bp[k], [2.5, 97.5]))
    row["dG_aR_beta"] = dG(p["alphaR"], p["beta_PII"])
    row["dG_aL_beta"] = dG(p["alphaL"], p["beta_PII"])
    row["n_frames_alphaL"] = int(reg["alphaL"].sum())
    row["ess_cos_phi"] = float(ess(np.cos(np.radians(a[:, 0]))))
    row["ess_cos_psi"] = float(ess(np.cos(np.radians(a[:, 1]))))
    rows.append(row)
    hists[(method, seed)] = counts(a)
    log(f"{method} seed {seed}: {len(a)} frames, p_aR {p['alphaR']:.4f}, p_beta {p['beta_PII']:.4f}, "
        f"aL frames {row['n_frames_alphaL']}")
for s in skipped:
    log(f"skipped {s}")

with open(OUT / "per_run.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

from scipy import stats

METHODS = [m for m in ("MD", "rank1", "cross") if any(r["method"] == m for r in rows)]
QUANT = ["p_alphaR", "p_beta_PII", "p_alphaL", "dG_aR_beta", "dG_aL_beta"]
summary = {"skipped": [list(map(str, s)) for s in skipped], "methods": {}, "vs_MD": {}, "calibration_MD": {}}
for m in METHODS:
    rs = [r for r in rows if r["method"] == m]
    d = {"seeds": [r["seed"] for r in rs]}
    for q in QUANT:
        v = np.array([r[q] for r in rs], float)
        v = v[np.isfinite(v)]
        d[q] = {"values": v.tolist(), "mean": float(v.mean()) if v.size else None,
                "sd_between_seeds": float(v.std(ddof=1)) if v.size > 1 else None,
                "se": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None}
    summary["methods"][m] = d
for m in METHODS:
    if m == "MD":
        continue
    summary["vs_MD"][m] = {}
    for q in QUANT:
        a = np.array(summary["methods"][m][q]["values"])
        b = np.array(summary["methods"]["MD"][q]["values"])
        if a.size >= 2 and b.size >= 2:
            t_, pv = stats.ttest_ind(a, b, equal_var=False)
            summary["vs_MD"][m][q] = {"diff": float(a.mean() - b.mean()), "welch_t": float(t_), "p": float(pv),
                                      "n": [int(a.size), int(b.size)]}
        else:
            summary["vs_MD"][m][q] = {"diff": float(a.mean() - b.mean()) if a.size and b.size else None,
                                      "note": "fewer than 2 seeds on one side: no test"}
md_rows = [r for r in rows if r["method"] == "MD"]
if len(md_rows) > 1:
    for k in REG:
        between = float(np.std([r[f"p_{k}"] for r in md_rows], ddof=1))
        within = float(np.mean([r[f"p_{k}_boot_sd"] for r in md_rows]))
        summary["calibration_MD"][k] = {"sd_between_seeds": between, "mean_block_bootstrap_sd": within,
                                        "ratio": between / within if within > 0 else None}

# FES per method (pooled counts); dF vs MD with a seed bootstrap
fes = {}
for m in METHODS:
    hs = [h for (mm, _), h in hists.items() if mm == m]
    fes[m] = np.stack(hs)
def F_of(stack):
    p = stack.sum(axis=0)
    p = p / p.sum()
    with np.errstate(divide="ignore"):
        return -KT * np.log(p)
F = {m: F_of(fes[m]) for m in METHODS}
fmin = min(np.nanmin(np.where(np.isfinite(F[m]), F[m], np.nan)) for m in METHODS)
npz = {"edges": EDGES}
for m in METHODS:
    npz[f"F_{m}"] = F[m]
    if m == "MD":
        continue
    bF = []
    for _ in range(N_BOOT):
        a = fes[m][rng.integers(0, len(fes[m]), len(fes[m]))]
        b = fes["MD"][rng.integers(0, len(fes["MD"]), len(fes["MD"]))]
        bF.append(F_of(a) - F_of(b))
    bF = np.array(bF)
    dF = F[m] - F["MD"]
    ok = np.isfinite(dF) & np.all(np.isfinite(bF), axis=0)
    lo = np.full(dF.shape, np.nan); hi = np.full(dF.shape, np.nan)
    lo[ok], hi[ok] = np.percentile(bF[:, ok], [2.5, 97.5], axis=0)
    npz[f"dF_{m}"], npz[f"dF_{m}_lo"], npz[f"dF_{m}_hi"] = dF, lo, hi
    summary["vs_MD"][m]["fes"] = {}
    for cut in (4.0, 8.0, 12.0):
        sel = ok & (F["MD"] - fmin < cut)
        summary["vs_MD"][m]["fes"][f"F_MD_below_{cut:g}kJ"] = {
            "n_bins": int(sel.sum()),
            "max_abs_dF_kJmol": float(np.max(np.abs(dF[sel]))) if sel.any() else None,
            "frac_bins_seed_ci95_excludes_0": float(np.mean((lo[sel] > 0) | (hi[sel] < 0))) if sel.any() else None,
            "seed_bootstrap_note": "seed bootstrap with few runs per method: CIs are coarse",
        }
np.savez(OUT / "fes_methods.npz", **npz)
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
others = [m for m in METHODS if m != "MD"]
fig, ax = plt.subplots(2, max(len(METHODS), 2), figsize=(4.4 * max(len(METHODS), 2), 8), constrained_layout=True,
                       squeeze=False)
for k, m in enumerate(METHODS):
    im = ax[0, k].imshow((F[m] - fmin).T, origin="lower", extent=[-180, 180, -180, 180], vmin=0, vmax=25)
    ax[0, k].set_title(f"{m} (n = {len(fes[m])} runs)")
fig.colorbar(im, ax=ax[0, :], label="F (kJ/mol)")
for k, m in enumerate(others):
    show = np.where(np.isfinite(npz[f"dF_{m}"]) & (F["MD"] - fmin < 12.0), npz[f"dF_{m}"], np.nan)
    im2 = ax[1, k].imshow(show.T, origin="lower", extent=[-180, 180, -180, 180], vmin=-2, vmax=2, cmap="RdBu_r")
    ax[1, k].set_title(f"F_{m} - F_MD (F_MD < 12 kJ/mol)")
if others:
    fig.colorbar(im2, ax=ax[1, :], label="dF (kJ/mol)")
# per-seed alphaR populations with block-bootstrap CIs
axp = ax[1, len(others)] if len(others) < ax.shape[1] else None
if axp is not None:
    for k, m in enumerate(METHODS):
        rs = [r for r in rows if r["method"] == m]
        x = k + np.linspace(-0.2, 0.2, len(rs)) if len(rs) > 1 else np.array([k])
        y = np.array([r["p_alphaR"] for r in rs])
        err = np.array([[r["p_alphaR"] - r["p_alphaR_ci_lo"] for r in rs], [r["p_alphaR_ci_hi"] - r["p_alphaR"] for r in rs]])
        axp.errorbar(x, y, yerr=err, fmt="o", capsize=3)
    axp.set_xticks(range(len(METHODS)), METHODS)
    axp.set_ylabel("p(alphaR), per run, block-bootstrap 95% CI")
for a_ in ax.ravel():
    if a_.images:
        a_.set_xlabel("phi (deg)"); a_.set_ylabel("psi (deg)")
fig.savefig(OUT / "fes_methods.png", dpi=150)
print(json.dumps(summary, indent=1))
log(f"END {time.time() - T0:.1f}s")
