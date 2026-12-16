"""NumPy float64 mirror of the GPU Cross-PME module (plan Task 4b): same steps, same conventions.

X_ab = q_a^T K q_b for disjoint groups a, b on OpenMM's smooth PME (order 5, grid nx, ny, nz, alpha):

  reciprocal : rho_a, rho_b = B-spline charge grids;  psi = IFFT[ G * FFT(rho_a + i rho_b) ]  (unnormalized inverse)
               phi_a = Re psi, phi_b = Im psi;  X_rec = sum_n rho_b(n) phi_a(n)  (= sum_n rho_a(n) phi_b(n))
               F_i = -q_i sum_n grad theta_i(n) phi_b(n)  (i in a),  likewise with phi_a for i in b
  real space : sum_{i in a, j in b, not excluded, r < rc} C q_i q_j erfc(alpha r)/r      (minimum image)
  excluded   : - sum_{(i,j) excluded}                     C q_i q_j erf(alpha r)/r
               (minimum image only with exceptionsUsePeriodic; raw displacement otherwise, as OpenMM)
  background : - C pi Q_a Q_b / (V alpha^2)

G(m) = C exp(-pi^2 |m|^2 / alpha^2) / (pi V |m|^2 bx(mx) by(my) bz(mz)), G(0) = 0, m the reciprocal lattice vector,
b the squared moduli of the B-spline DFT with OpenMM's underflow fix (moduli < 1e-7 replaced by the mean of the two
neighbours). G already contains the Coulomb constant C; it is the table the GPU module receives.
"""

from __future__ import annotations

from math import pi

import numpy as np
from scipy.special import erf, erfc

ORDER = 5


def bspline_moduli(n: int, order: int = ORDER) -> np.ndarray:
    """|sum_j M_order(j+1) exp(2 pi i k j / n)|^2 with OpenMM's fix for exact zeros (k = n/2 for odd order)."""
    # B-spline values at integer points, written as OpenMM initializes its moduli
    data = np.zeros(order)
    data[0] = 1.0
    for i in range(3, order):
        div = 1.0 / (i - 1.0)
        data[i - 1] = 0.0
        for j in range(1, i - 1):
            data[i - j - 1] = div * (j * data[i - j - 2] + (i - j) * data[i - j - 1])
        data[0] = div * data[0]
    div = 1.0 / (order - 1)
    data[order - 1] = 0.0
    for i in range(1, order - 1):
        data[order - i - 1] = div * (i * data[order - i - 2] + (order - i) * data[order - i - 1])
    data[0] = div * data[0]
    bs = np.zeros(max(n, order + 1))
    bs[1 : order + 1] = data
    bs = bs[:n]
    k = np.arange(n)
    arg = 2 * pi * np.outer(k, np.arange(n)) / n
    sc = (bs[None, :] * np.cos(arg)).sum(1)
    ss = (bs[None, :] * np.sin(arg)).sum(1)
    mod = sc * sc + ss * ss
    for i in range(n):
        if mod[i] < 1e-7:
            mod[i] = 0.5 * (mod[(i - 1) % n] + mod[(i + 1) % n])
    return mod


def influence_function(box_nm, alpha: float, grid, coulomb: float) -> np.ndarray:
    """G on the full complex grid (nx, ny, nz), float64."""
    box = np.asarray(box_nm, float)
    recip = np.linalg.inv(box).T  # rows: reciprocal vectors a*, b*, c*
    nx, ny, nz = grid
    vol = abs(np.linalg.det(box))
    mx = np.fft.fftfreq(nx, 1.0 / nx)
    my = np.fft.fftfreq(ny, 1.0 / ny)
    mz = np.fft.fftfreq(nz, 1.0 / nz)
    MX, MY, MZ = np.meshgrid(mx, my, mz, indexing="ij")
    m = MX[..., None] * recip[0] + MY[..., None] * recip[1] + MZ[..., None] * recip[2]
    m2 = np.sum(m * m, axis=-1)
    bx, by, bz = bspline_moduli(nx), bspline_moduli(ny), bspline_moduli(nz)
    B = bx[:, None, None] * by[None, :, None] * bz[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        G = coulomb * np.exp(-(pi**2) * m2 / alpha**2) / (pi * vol * m2 * B)
    G[0, 0, 0] = 0.0
    return G


def _spline(dr: np.ndarray, order: int = ORDER):
    """B-spline weights and derivatives for fractional offsets dr (n,), OpenMM's recursion. Returns (n, order) x2."""
    n = dr.shape[0]
    data = np.zeros((n, order))
    data[:, order - 1] = 0.0
    data[:, 1] = dr
    data[:, 0] = 1.0 - dr
    for j in range(3, order):
        div = 1.0 / (j - 1)
        data[:, j - 1] = div * dr * data[:, j - 2]
        for k in range(1, j - 1):
            data[:, j - k - 1] = div * ((dr + k) * data[:, j - k - 2] + (j - k - dr) * data[:, j - k - 1])
        data[:, 0] = div * (1.0 - dr) * data[:, 0]
    ddata = np.empty_like(data)
    ddata[:, 0] = -data[:, 0]
    ddata[:, 1 : order] = data[:, 0 : order - 1] - data[:, 1 : order]
    scale = 1.0 / (order - 1)
    data[:, order - 1] = scale * dr * data[:, order - 2]
    for j in range(1, order - 1):
        data[:, order - j - 1] = scale * ((dr + j) * data[:, order - j - 2] + (order - j - dr) * data[:, order - j - 1])
    data[:, 0] = scale * (1.0 - dr) * data[:, 0]
    return data, ddata


def _grid_setup(x, box, grid):
    recip = np.linalg.inv(np.asarray(box, float)).T
    frac = x @ recip.T  # (n, 3) fractional coordinates
    t = (frac - np.floor(frac)) * np.asarray(grid, float)
    ti = t.astype(np.int64)
    dr = t - ti
    ti %= np.asarray(grid)
    return recip, ti, dr


def spread(x, q, idx, box, grid):
    """Charge grid of atoms ``idx``."""
    nx, ny, nz = grid
    rho = np.zeros(grid)
    if idx.size == 0:
        return rho
    _, ti, dr = _grid_setup(x[idx], box, grid)
    wx, _ = _spline(dr[:, 0])
    wy, _ = _spline(dr[:, 1])
    wz, _ = _spline(dr[:, 2])
    for a in range(ORDER):
        ix = (ti[:, 0] + a) % nx
        for b in range(ORDER):
            iy = (ti[:, 1] + b) % ny
            for c in range(ORDER):
                iz = (ti[:, 2] + c) % nz
                np.add.at(rho, (ix, iy, iz), q[idx] * wx[:, a] * wy[:, b] * wz[:, c])
    return rho


def interpolate_forces(x, q, idx, box, grid, phi):
    """F_i = -q_i sum_n grad theta_i(n) phi(n) for atoms idx."""
    nx, ny, nz = grid
    f = np.zeros((idx.size, 3))
    if idx.size == 0:
        return f
    recip, ti, dr = _grid_setup(x[idx], box, grid)
    wx, dx = _spline(dr[:, 0])
    wy, dy = _spline(dr[:, 1])
    wz, dz = _spline(dr[:, 2])
    g = np.zeros((idx.size, 3))  # gradient in grid units
    for a in range(ORDER):
        ix = (ti[:, 0] + a) % nx
        for b in range(ORDER):
            iy = (ti[:, 1] + b) % ny
            for c in range(ORDER):
                iz = (ti[:, 2] + c) % nz
                p = phi[ix, iy, iz]
                g[:, 0] += dx[:, a] * wy[:, b] * wz[:, c] * p
                g[:, 1] += wx[:, a] * dy[:, b] * wz[:, c] * p
                g[:, 2] += wx[:, a] * wy[:, b] * dz[:, c] * p
    # d u_d / d r = N_d * recip[d]
    N = np.asarray(grid, float)
    dgrid = (g * N) @ recip  # (n,3): sum_d g_d N_d recip[d]
    f = -q[idx, None] * dgrid
    return f


def _min_image(d, box):
    """OpenMM's minimum image for a reduced (lower-triangular) box: c, then b, then a, floor(x + 0.5) each."""
    box = np.asarray(box, float)
    d = np.array(d, float, copy=True)
    a, b, c = box
    s3 = np.floor(d[..., 2] / c[2] + 0.5)
    d -= s3[..., None] * c
    s2 = np.floor(d[..., 1] / b[1] + 0.5)
    d -= s2[..., None] * b
    s1 = np.floor(d[..., 0] / a[0] + 0.5)
    d -= s1[..., None] * a
    return d


def cross_pme(x, box, q, idx_a, idx_b, alpha, grid, cutoff, excluded_pairs, coulomb, G=None,
              excluded_minimum_image: bool = False):
    """X_ab and forces (n, 3), float64. ``excluded_pairs``: (i, j) with i in a, j in b (either order).
    ``excluded_minimum_image`` mirrors NonbondedForce exceptionsUsePeriodic (False: raw displacement, OpenMM default)."""
    x = np.asarray(x, float)
    n = x.shape[0]
    q = np.asarray(q, float)
    idx_a = np.asarray(idx_a)
    idx_b = np.asarray(idx_b)
    if G is None:
        G = influence_function(box, alpha, grid, coulomb)
    forces = np.zeros((n, 3))
    # reciprocal, packed
    rho_a = spread(x, q, idx_a, box, grid)
    rho_b = spread(x, q, idx_b, box, grid)
    psi = np.fft.ifftn(G * np.fft.fftn(rho_a + 1j * rho_b)) * np.prod(grid)  # unnormalized inverse
    phi_a, phi_b = psi.real, psi.imag
    e_rec = float(np.sum(rho_b * phi_a))
    forces[idx_a] += interpolate_forces(x, q, idx_a, box, grid, phi_b)
    forces[idx_b] += interpolate_forces(x, q, idx_b, box, grid, phi_a)
    # real space
    excl = {(min(i, j), max(i, j)) for i, j in excluded_pairs}
    e_dir = 0.0
    for i in idx_a:
        is_ex = np.array([(min(i, j), max(i, j)) in excl for j in idx_b], dtype=bool)
        d = _min_image(x[idx_b] - x[i], box)
        if not excluded_minimum_image:
            d[is_ex] = x[idx_b][is_ex] - x[i]
        r = np.linalg.norm(d, axis=1)
        qq = coulomb * q[i] * q[idx_b]
        inc = (~is_ex) & (r < cutoff)
        e = np.where(inc, qq * erfc(alpha * r) / r, 0.0) + np.where(is_ex, -qq * erf(alpha * r) / r, 0.0)
        de = np.where(inc, qq * (-erfc(alpha * r) / r**2 - 2 * alpha / np.sqrt(pi) * np.exp(-((alpha * r) ** 2)) / r), 0.0)
        de += np.where(is_ex, qq * (erf(alpha * r) / r**2 - 2 * alpha / np.sqrt(pi) * np.exp(-((alpha * r) ** 2)) / r), 0.0)
        e_dir += float(e.sum())
        fj = -(de / r)[:, None] * d
        forces[idx_b] += fj
        forces[i] -= fj.sum(0)
    vol = abs(np.linalg.det(np.asarray(box, float)))
    e_bg = -coulomb * pi * q[idx_a].sum() * q[idx_b].sum() / (vol * alpha**2)
    return e_rec + e_dir + e_bg, forces
