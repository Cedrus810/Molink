"""Physical-state check, part 2 (existing trajectories of run1, CPU only): 2D (phi, psi) free-energy surfaces,
metastable-state populations and block-bootstrap confidence intervals, HREX physical state vs plain MD.

Usage: PYTHONPATH=src $PY experiments/2026-12-16_m4/analyze_fes.py <run_dir> [md.dcd]
(md.dcd default <run_dir>/md/traj.dcd)
Writes <run>/fes.npz, <run>/fes.json, <run>/fes.png.

Block bootstrap: non-overlapping blocks resampled with replacement (n_boot resamples). Block length is reported next
to the integrated autocorrelation time of every state indicator so that "block >> tau" can be read off the output.
Regions (degrees, standard ala2 basins): alphaL = phi > 0; alphaR = phi <= 0 and -120 < psi <= 50;
beta/PII = phi <= 0 and (psi > 50 or psi <= -120).
"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from hdex.analysis.ess import integrated_time

t_start = time.time()
def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

run = Path(sys.argv[1])
N_BLOCKS, N_BOOT, NBIN = 50, 2000, 36
KT = 0.0083144626 * 300.0  # kJ/mol, T = 300 K as in the run
rng = np.random.default_rng(2026_12_16)

import mdtraj as md
sys.path.insert(0, "tests")
from conftest import load_ala2

top = md.Topology.from_openmm(load_ala2().topology)
idx = np.array([[4, 6, 8, 14], [6, 8, 14, 16]])  # phi, psi
def angles(paths):
    t = md.join([md.load_dcd(str(p), top=top) for p in paths])
    return np.degrees(md.compute_dihedrals(t, idx))
seg = sorted((run / "hrex").glob("segment_*"))
md_path = Path(sys.argv[2]) if len(sys.argv) > 2 else run / "md" / "traj.dcd"
data = {"hrex": angles([s / "physical.dcd" for s in seg]), "md": angles([md_path])}
log(f"frames hrex {len(data['hrex'])}, md {len(data['md'])}")

edges = np.linspace(-180, 180, NBIN + 1)
def regions(a):
    phi, psi = a[:, 0], a[:, 1]
    aL = phi > 0
    aR = (~aL) & (psi > -120) & (psi <= 50)
    return {"alphaR": aR, "beta_PII": (~aL) & ~aR, "alphaL": aL}

def hist(a):
    h, _, _ = np.histogram2d(a[:, 0], a[:, 1], bins=[edges, edges])
    return h / h.sum()

def blocks(n):
    L = n // N_BLOCKS
    return L, [np.arange(b * L, (b + 1) * L) for b in range(N_BLOCKS)]

out = {"md_traj": str(md_path), "n_blocks": N_BLOCKS, "n_boot": N_BOOT, "bins": NBIN, "kT_kJmol": KT}
boot_p, boot_h, point_p, point_h = {}, {}, {}, {}
for name, a in data.items():
    L, bl = blocks(len(a))
    reg = regions(a)
    out[name] = {"frames": len(a), "block_len_frames": L,
                 "tau_int_frames": {k: integrated_time(v.astype(float)) for k, v in reg.items()}}
    point_p[name] = {k: float(v.mean()) for k, v in reg.items()}
    point_h[name] = hist(a)
    bp = {k: np.empty(N_BOOT) for k in reg}
    bh = np.empty((N_BOOT, NBIN, NBIN))
    for i in range(N_BOOT):
        sel = np.concatenate([bl[j] for j in rng.integers(0, N_BLOCKS, N_BLOCKS)])
        for k, v in reg.items():
            bp[k][i] = v[sel].mean()
        bh[i] = hist(a[sel])
    boot_p[name], boot_h[name] = bp, bh
    out[name]["populations"] = {k: {"p": point_p[name][k], "ci95": list(np.percentile(bp[k], [2.5, 97.5]))}
                                for k in reg}
    log(f"{name}: block {L} frames, tau {out[name]['tau_int_frames']}")

out["population_diff_hrex_minus_md"] = {}
for k in point_p["md"]:
    d = boot_p["hrex"][k] - boot_p["md"][k]  # independent runs: difference of independent resamples
    out["population_diff_hrex_minus_md"][k] = {"diff": point_p["hrex"][k] - point_p["md"][k],
                                               "ci95": list(np.percentile(d, [2.5, 97.5]))}

# FES: F = -kT ln p, compared on bins populated in both point estimates; Delta F with the free-energy zero fixed by
# normalisation (both p sum to 1), so Delta F_bin = -kT ln(p_hrex / p_md)
with np.errstate(divide="ignore"):
    F = {n: -KT * np.log(point_h[n]) for n in data}
    Fb = {n: -KT * np.log(boot_h[n]) for n in data}
fmin = min(np.min(F[n][np.isfinite(F[n])]) for n in data)
both = (point_h["hrex"] > 0) & (point_h["md"] > 0)
dF = F["hrex"] - F["md"]
dFb = Fb["hrex"] - Fb["md"]
ok = both & np.all(np.isfinite(dFb), axis=0)  # bins never empty in any resample
lo, hi = np.percentile(dFb[:, ok], [2.5, 97.5], axis=0)
for cut in (4.0, 8.0, 12.0):  # bins with F_md - min F below cut (kJ/mol)
    m = ok & (F["md"] - fmin < cut)
    sel = m[ok]
    out[f"fes_bins_Fmd_below_{cut:g}kJ"] = {
        "n_bins": int(m.sum()),
        "max_abs_dF_kJmol": float(np.max(np.abs(dF[m]))) if m.any() else None,
        "frac_bins_ci95_excludes_0": float(np.mean((lo[sel] > 0) | (hi[sel] < 0))) if m.any() else None,
        "pop_weight_md": float(point_h["md"][m].sum()),
    }
ci_lo = np.full(dF.shape, np.nan); ci_hi = np.full(dF.shape, np.nan)
ci_lo[ok], ci_hi[ok] = lo, hi
np.savez(run / "fes.npz", edges=edges, F_hrex=F["hrex"], F_md=F["md"], dF=dF, ok=ok, dF_ci_lo=ci_lo, dF_ci_hi=ci_hi,
         p_hrex=point_h["hrex"], p_md=point_h["md"])
(run / "fes.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
for k, (n, title) in enumerate((("hrex", "HREX physical state"), ("md", "plain MD"))):
    im = ax[k].imshow((F[n] - fmin).T, origin="lower", extent=[-180, 180, -180, 180], vmin=0, vmax=25, cmap="viridis")
    ax[k].set_title(title)
fig.colorbar(im, ax=ax[:2], label="F (kJ/mol)")
dshow = np.where(ok & (F["md"] - fmin < 12.0), dF, np.nan)
im2 = ax[2].imshow(dshow.T, origin="lower", extent=[-180, 180, -180, 180], vmin=-2, vmax=2, cmap="RdBu_r")
ax[2].set_title("F_HREX - F_MD (bins with F_MD < 12 kJ/mol)")
fig.colorbar(im2, ax=ax[2], label="dF (kJ/mol)")
for a_ in ax:
    a_.set_xlabel("phi (deg)"); a_.set_ylabel("psi (deg)")
fig.savefig(run / "fes.png", dpi=150)
log(f"END {time.time() - t_start:.1f}s")
