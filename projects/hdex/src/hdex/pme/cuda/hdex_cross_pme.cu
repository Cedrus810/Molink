/*
 * hdex_cross_pme.cu — H-DEX Cross-PME module for MOLINKForce("abi.module") (plan Task 4b, design §3.2).
 *
 * Energy U = s * X_ab,  X_ab = q_a^T K q_b  (disjoint groups a, b; K = OpenMM's smooth PME kernel, order 5)
 *   reciprocal : rho_a, rho_b (B-spline charge grids); psi = IFFT[G * FFT(rho_a + i rho_b)] (unnormalized inverse);
 *                X_rec = sum_n rho_b(n) Re psi(n);  F_i = -q_i grad_i theta * Im psi (i in a), Re psi (i in b)
 *   real space : sum over neighbor pairs (i in a, j in b), not excluded, r < cutoff: C q_i q_j erfc(alpha r)/r
 *   excluded   : - sum over excluded (i, j): C q_i q_j erf(alpha r)/r  (minimum image only if excluded_minimum_image,
 *                which mirrors NonbondedForce exceptionsUsePeriodic: OpenMM uses the raw displacement otherwise)
 *   background : constant from the config (NVT): -C pi Q_a Q_b / (V alpha^2)
 * The NumPy mirror hdex/pme/cross_pme_numpy.py does exactly these steps in float64.
 *
 * Globals (create JSON "globals", in this order): [theta, probe]
 *   probe == 0 : energy = theta * X, forces = -theta grad X     (theta == 0: zeros, nothing computed)
 *   probe != 0 : energy = X, forces = 0                         (Phi readout: getState(groups = module's group))
 * Per-particle parameters: ["q"] (charge of every particle; only a and b are read).
 * Table "G": influence function on the full complex grid, nx*ny*nz doubles, Coulomb constant included.
 * Neighbor list "ab": groups a x b with d_max = cutoff.
 * Config: {"grid": [nx, ny, nz], "alpha": .., "cutoff": .., "coulomb": .., "background": ..,
 *          "box_ref": [9 numbers], "a": [...], "b": [...], "excluded": [i0, j0, i1, j1, ...]  (i in a, j in b),
 *          "excluded_minimum_image": true | false}
 * The table and background are built for box_ref; any other box -> MOLINK_ERR_CONTRACT (NVT only, plan D4).
 * Optional "defect" (tests only, plan Task 4b defect injection): 1 = a/b atoms interpolate the wrong potential
 * (phi_a <-> phi_b, the packed-spectrum mix-up), 2 = no real-space term, 3 = no excluded-pair correction,
 * 4 = no background. 0 / absent = normal.
 * Sums use 64-bit fixed point (grid 2^32, forces and energies 2^32): results do not depend on thread order.
 */

#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kInterpThreads = 128;  // spread / interpolate: one block per atom, >= 125 grid points, 4 warps
constexpr int kOrder = 5;
constexpr double kFix = 4294967296.0;  // 2^32

struct Box {
    double a[3], b[3], c[3];
    double ia[3], ib[3], ic[3];  // reciprocal rows
};

Box makeBox(const double* v) {
    Box x;
    for (int d = 0; d < 3; ++d) {
        x.a[d] = v[d];
        x.b[d] = v[3 + d];
        x.c[d] = v[6 + d];
    }
    const double bxc[3] = {x.b[1] * x.c[2] - x.b[2] * x.c[1], x.b[2] * x.c[0] - x.b[0] * x.c[2], x.b[0] * x.c[1] - x.b[1] * x.c[0]};
    const double cxa[3] = {x.c[1] * x.a[2] - x.c[2] * x.a[1], x.c[2] * x.a[0] - x.c[0] * x.a[2], x.c[0] * x.a[1] - x.c[1] * x.a[0]};
    const double axb[3] = {x.a[1] * x.b[2] - x.a[2] * x.b[1], x.a[2] * x.b[0] - x.a[0] * x.b[2], x.a[0] * x.b[1] - x.a[1] * x.b[0]};
    const double inv = 1.0 / (x.a[0] * bxc[0] + x.a[1] * bxc[1] + x.a[2] * bxc[2]);
    for (int d = 0; d < 3; ++d) {
        x.ia[d] = bxc[d] * inv;
        x.ib[d] = cxa[d] * inv;
        x.ic[d] = axb[d] * inv;
    }
    return x;
}

__device__ __forceinline__ void add_fixed(long long* acc, double v) {
    atomicAdd(reinterpret_cast<unsigned long long*>(acc), (unsigned long long) (long long) llrint(v * kFix));
}

// OpenMM's APPLY_PERIODIC_TO_DELTA for a reduced (lower-triangular) box: subtract c, then b, then a, each by
// floor(x + 0.5) of the diagonal ratio. Rounding all fractional coordinates at once can pick a wrong image in a
// skewed triclinic box (review 2026-12-15).
__device__ __forceinline__ void minimum_image(float& dx, float& dy, float& dz, const Box& box) {  // single, as mixed
    const float s3 = floorf(dz / (float) box.c[2] + 0.5f);
    dx -= s3 * (float) box.c[0];
    dy -= s3 * (float) box.c[1];
    dz -= s3 * (float) box.c[2];
    const float s2 = floorf(dy / (float) box.b[1] + 0.5f);
    dx -= s2 * (float) box.b[0];
    dy -= s2 * (float) box.b[1];
    const float s1 = floorf(dx / (float) box.a[0] + 0.5f);
    dx -= s1 * (float) box.a[0];
}

// OpenMM's B-spline recursion (pme.cu) in single precision, as OpenMM's mixed mode; weights and derivatives w.r.t.
// the grid coordinate.
__device__ void spline(float dr, float* w, float* dw) {
    float data[kOrder];
    data[kOrder - 1] = 0.0f;
    data[1] = dr;
    data[0] = 1.0f - dr;
    for (int j = 3; j < kOrder; j++) {
        const float div = 1.0f / (j - 1);
        data[j - 1] = div * dr * data[j - 2];
        for (int k = 1; k < (j - 1); k++)
            data[j - k - 1] = div * ((dr + k) * data[j - k - 2] + (j - k - dr) * data[j - k - 1]);
        data[0] = div * (1.0f - dr) * data[0];
    }
    if (dw) {
        dw[0] = -data[0];
        for (int j = 1; j < kOrder; j++) dw[j] = data[j - 1] - data[j];
    }
    const float scale = 1.0f / (kOrder - 1);
    data[kOrder - 1] = scale * dr * data[kOrder - 2];
    for (int j = 1; j < (kOrder - 1); j++)
        data[kOrder - j - 1] = scale * ((dr + j) * data[kOrder - j - 2] + (kOrder - j - dr) * data[kOrder - j - 1]);
    data[0] = scale * (1.0f - dr) * data[0];
    for (int j = 0; j < kOrder; j++) w[j] = data[j];
}

struct GridPos {
    int i[3];
    float dr[3];
};

__device__ GridPos grid_pos(const float* pos, int atom, const Box& box, int nx, int ny, int nz) {
    const double x = pos[3 * atom], y = pos[3 * atom + 1], z = pos[3 * atom + 2];
    const double f[3] = {box.ia[0] * x + box.ia[1] * y + box.ia[2] * z,
                         box.ib[0] * x + box.ib[1] * y + box.ib[2] * z,
                         box.ic[0] * x + box.ic[1] * y + box.ic[2] * z};
    const int n[3] = {nx, ny, nz};
    GridPos g;
    for (int d = 0; d < 3; d++) {
        const double t = (f[d] - floor(f[d])) * n[d];
        const int ti = (int) t;
        g.dr[d] = (float) (t - ti);
        g.i[d] = ti % n[d];
    }
    return g;
}

// One block per atom of a (which = 0) or b (which = 1); thread t < 125 owns grid point (t/25, t/5 % 5, t % 5).
// (One thread per atom left the GPU latency bound: 19 us spread + 33 us interpolate for 137 atoms on a 5090,
// experiments/2026-12-16_cross_pme_nsys.)
__global__ void spread_kernel(const float* __restrict__ pos, const double* __restrict__ q, const int* __restrict__ atoms,
                              const int* __restrict__ which, int n_ab, Box box, int nx, int ny, int nz,
                              long long* __restrict__ grid_a, long long* __restrict__ grid_b) {
    const int t = blockIdx.x;
    const int k = threadIdx.x;
    if (t >= n_ab || k >= kOrder * kOrder * kOrder) return;
    const int atom = atoms[t];
    const double qi = q[atom];
    if (qi == 0.0) return;
    const GridPos g = grid_pos(pos, atom, box, nx, ny, nz);
    float wx[kOrder], wy[kOrder], wz[kOrder];
    spline(g.dr[0], wx, nullptr);
    spline(g.dr[1], wy, nullptr);
    spline(g.dr[2], wz, nullptr);
    const int a = k / (kOrder * kOrder), b = (k / kOrder) % kOrder, c = k % kOrder;
    int ix = g.i[0] + a, iy = g.i[1] + b, iz = g.i[2] + c;
    ix -= (ix >= nx ? nx : 0);
    iy -= (iy >= ny ? ny : 0);
    iz -= (iz >= nz ? nz : 0);
    long long* grid = which[t] == 0 ? grid_a : grid_b;
    add_fixed(&grid[((size_t) ix * ny + iy) * nz + iz], qi * (double) (wx[a] * wy[b] * wz[c]));
}

template <typename C>
__global__ void pack_kernel(const long long* __restrict__ grid_a, const long long* __restrict__ grid_b,
                            C* __restrict__ c, size_t n) {
    for (size_t k = blockIdx.x * (size_t) blockDim.x + threadIdx.x; k < n; k += (size_t) blockDim.x * gridDim.x) {
        c[k].x = (double) grid_a[k] / kFix;
        c[k].y = (double) grid_b[k] / kFix;
    }
}

template <typename C>
__global__ void convolve_kernel(C* __restrict__ c, const double* __restrict__ G, size_t n) {
    for (size_t k = blockIdx.x * (size_t) blockDim.x + threadIdx.x; k < n; k += (size_t) blockDim.x * gridDim.x) {
        c[k].x *= G[k];
        c[k].y *= G[k];
    }
}

// partial sums of rho_b * Re psi, one per block, fixed order inside the block
template <typename C>
__global__ void energy_partial_kernel(const long long* __restrict__ grid_b, const C* __restrict__ psi,
                                      size_t n, double* __restrict__ partial) {
    __shared__ double s[kThreads];
    double sum = 0.0;
    for (size_t k = blockIdx.x * (size_t) blockDim.x + threadIdx.x; k < n; k += (size_t) blockDim.x * gridDim.x)
        sum += (double) ((float) ((double) grid_b[k] / kFix) * (float) psi[k].x);
    s[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = s[0];
}

__global__ void energy_final_kernel(const double* __restrict__ partial, int n, long long* __restrict__ eacc) {
    __shared__ double s[kThreads];
    double sum = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += partial[i];
    s[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) add_fixed(eacc, s[0]);
}

// One block per atom; thread k < 125 adds its grid point's gradient term, block-reduced in a fixed order.
template <typename C>
__global__ void interpolate_kernel(const float* __restrict__ pos, const double* __restrict__ q, const int* __restrict__ atoms,
                                   const int* __restrict__ which, int n_ab, Box box, int nx, int ny, int nz,
                                   const C* __restrict__ psi, long long* __restrict__ facc, bool swap) {
    __shared__ double sg[3][kInterpThreads];
    const int t = blockIdx.x;
    const int k = threadIdx.x;
    if (t >= n_ab) return;
    const int atom = atoms[t];
    const double qi = q[atom];
    if (qi == 0.0) return;  // uniform over the block
    const bool use_im = (which[t] == 0) != swap;  // atoms of a feel phi_b = Im psi, atoms of b feel phi_a = Re psi
    double gx = 0.0, gy = 0.0, gz = 0.0;
    if (k < kOrder * kOrder * kOrder) {
        const GridPos g = grid_pos(pos, atom, box, nx, ny, nz);
        float wx[kOrder], wy[kOrder], wz[kOrder], dx[kOrder], dy[kOrder], dz[kOrder];
        spline(g.dr[0], wx, dx);
        spline(g.dr[1], wy, dy);
        spline(g.dr[2], wz, dz);
        const int a = k / (kOrder * kOrder), b = (k / kOrder) % kOrder, c = k % kOrder;
        int ix = g.i[0] + a, iy = g.i[1] + b, iz = g.i[2] + c;
        ix -= (ix >= nx ? nx : 0);
        iy -= (iy >= ny ? ny : 0);
        iz -= (iz >= nz ? nz : 0);
        const C v = psi[((size_t) ix * ny + iy) * nz + iz];
        const float p = use_im ? (float) v.y : (float) v.x;
        gx = dx[a] * wy[b] * wz[c] * p;
        gy = wx[a] * dy[b] * wz[c] * p;
        gz = wx[a] * wy[b] * dz[c] * p;
    }
    sg[0][k] = gx;
    sg[1][k] = gy;
    sg[2][k] = gz;
    __syncthreads();
    for (int stride = kInterpThreads / 2; stride > 0; stride /= 2) {
        if (k < stride) {
            sg[0][k] += sg[0][k + stride];
            sg[1][k] += sg[1][k + stride];
            sg[2][k] += sg[2][k + stride];
        }
        __syncthreads();
    }
    if (k != 0) return;
    gx = sg[0][0] * nx;
    gy = sg[1][0] * ny;
    gz = sg[2][0] * nz;
    // F = -q * sum_d g_d N_d recip_d
    const double fx = -qi * (gx * box.ia[0] + gy * box.ib[0] + gz * box.ic[0]);
    const double fy = -qi * (gx * box.ia[1] + gy * box.ib[1] + gz * box.ic[1]);
    const double fz = -qi * (gx * box.ia[2] + gy * box.ib[2] + gz * box.ic[2]);
    add_fixed(&facc[3 * atom], fx);
    add_fixed(&facc[3 * atom + 1], fy);
    add_fixed(&facc[3 * atom + 2], fz);
}

__device__ bool is_excluded(const long long* __restrict__ keys, int n, long long key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        const long long v = keys[mid];
        if (v == key) return true;
        if (v < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

// Returns the pair energy in fixed point (callers sum the integers per warp: exact, order independent).
__device__ long long pair_coulomb(int i, int j, const float* __restrict__ pos, const double* __restrict__ q, double alpha,
                             double coulomb, float cut2, bool excluded, bool periodic, const Box& box,
                             long long* __restrict__ facc) {
    float dx = pos[3 * j] - pos[3 * i];
    float dy = pos[3 * j + 1] - pos[3 * i + 1];
    float dz = pos[3 * j + 2] - pos[3 * i + 2];
    if (periodic) minimum_image(dx, dy, dz, box);  // excluded pairs: as NonbondedForce exceptionsUsePeriodic
    const float r2 = dx * dx + dy * dy + dz * dz;
    if (!excluded && !(r2 < cut2)) return 0;
    const float r = sqrtf(r2);
    const float qq = (float) (coulomb * q[i] * q[j]);
    const float ar = (float) alpha * r;
    const float gauss = 2.0f * (float) alpha * 0.5641895835f * expf(-ar * ar);  // 2 a / sqrt(pi) exp(-a^2 r^2)
    float e, de;
    if (excluded) {
        const float ef = erff(ar);
        e = -qq * ef / r;
        de = qq * (ef / r2 - gauss / r);
    }
    else {
        const float ec = erfcf(ar);
        e = qq * ec / r;
        de = qq * (-ec / r2 - gauss / r);
    }
    const float g = -de / r;  // force on j = g * d
    add_fixed(&facc[3 * j], g * dx);
    add_fixed(&facc[3 * j + 1], g * dy);
    add_fixed(&facc[3 * j + 2], g * dz);
    add_fixed(&facc[3 * i], -g * dx);
    add_fixed(&facc[3 * i + 1], -g * dy);
    add_fixed(&facc[3 * i + 2], -g * dz);
    return llrint(e * kFix);
}

// warp sum of fixed-point integers, then one atomic per warp (one per pair contended on a single address)
__device__ __forceinline__ void warp_add_energy(long long v, long long* __restrict__ eacc) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31) == 0 && v != 0) atomicAdd(reinterpret_cast<unsigned long long*>(eacc), (unsigned long long) v);
}

__global__ void real_space_kernel(const int* __restrict__ pairs, long long capacity, const int* __restrict__ counts,
                                  const float* __restrict__ pos, const double* __restrict__ q, double alpha, double coulomb,
                                  double cut2, const long long* __restrict__ excl, int n_excl, long long n_atoms, Box box,
                                  long long* __restrict__ facc, long long* __restrict__ eacc) {
    const long long offset = counts[0], n = counts[1];
    const long long limit = n < capacity ? n : capacity;
    const long long stride = (long long) blockDim.x * gridDim.x;
    // every lane runs the same number of iterations so the warp reduction is converged
    for (long long base = blockIdx.x * (long long) blockDim.x; base < limit; base += stride) {
        const long long p = base + threadIdx.x;
        long long e = 0;
        if (p < limit) {
            const int i = pairs[2 * (offset + p)], j = pairs[2 * (offset + p) + 1];
            if (!(n_excl > 0 && is_excluded(excl, n_excl, (long long) i * n_atoms + j)))
                e = pair_coulomb(i, j, pos, q, alpha, coulomb, cut2, false, true, box, facc);
        }
        warp_add_energy(e, eacc);
    }
}

__global__ void excluded_kernel(const int* __restrict__ excl_pairs, int n_excl, const float* __restrict__ pos,
                                const double* __restrict__ q, double alpha, double coulomb, bool periodic, Box box,
                                long long* __restrict__ facc, long long* __restrict__ eacc) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    long long e = 0;
    if (t < n_excl)
        e = pair_coulomb(excl_pairs[2 * t], excl_pairs[2 * t + 1], pos, q, alpha, coulomb, 0.0, true, periodic, box, facc);
    warp_add_energy(e, eacc);
}

__global__ void finish_kernel(const long long* __restrict__ facc, const long long* __restrict__ eacc, double background,
                              double force_scale, double energy_scale, float* __restrict__ forces,
                              double* __restrict__ energy, int n_atoms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3 * n_atoms) forces[i] = (float) (force_scale * ((double) facc[i] / kFix));
    if (i == 0) *energy = energy_scale * ((double) eacc[0] / kFix + background);
}

__global__ void zero_kernel(float* __restrict__ forces, double* __restrict__ energy, int n_atoms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3 * n_atoms) forces[i] = 0.0f;
    if (i == 0) *energy = 0.0;
}

thread_local std::string create_error;

molink_status create_fail(molink_status status, const std::string& reason) {
    create_error = reason;
    return status;
}

struct Slot {
    void* ptr = nullptr;
    size_t nbytes = 0;
    bool seen = false;
};

struct Module {
    std::mutex mu;
    int n_atoms = 0;
    int nx = 0, ny = 0, nz = 0;
    size_t n_grid = 0;
    double alpha = 0, cutoff = 0, coulomb = 0, background = 0;
    int defect = 0;
    bool excl_periodic = false;  // config "excluded_minimum_image" (= NonbondedForce exceptionsUsePeriodic)
    double box_ref[9] = {0};
    int n_ab = 0, n_excl = 0;
    int* atoms_d = nullptr;
    int* which_d = nullptr;
    long long* excl_keys_d = nullptr;  // sorted i * N + j
    int* excl_pairs_d = nullptr;       // (i, j) flattened
    long long* grids_d = nullptr;      // grid_a, grid_b (fixed point)
    void* c_d = nullptr;               // cufftDoubleComplex or cufftComplex [n_grid]
    bool fft_single = false;           // config "fft": "double" (default) | "single"
    double* partial_d = nullptr;
    int n_partial = 0;
    long long* acc_d = nullptr;        // 3N forces + 1 energy
    cufftHandle plan = 0;
    bool plan_ok = false;
    bool bound = false;
    Slot pos, forces, energy, params, globals, box, tables, npairs, ncounts;
    std::string last_error;
};

Module* as_state(const molink_module* m) {
    return reinterpret_cast<Module*>(const_cast<molink_module*>(m));
}

size_t find_key(const std::string& s, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return p;
    p = s.find(':', p + k.size());
    if (p == std::string::npos) return p;
    ++p;
    while (p < s.size() && std::isspace((unsigned char) s[p])) ++p;
    return p;
}

bool string_list(const std::string& s, size_t p, std::vector<std::string>& out) {
    if (p >= s.size() || s[p] != '[') return false;
    const size_t end = s.find(']', p);
    if (end == std::string::npos) return false;
    for (size_t i = p + 1; i < end; ++i) {
        if (s[i] != '"') continue;
        const size_t e = s.find('"', i + 1);
        if (e == std::string::npos || e > end) return false;
        out.push_back(s.substr(i + 1, e - i - 1));
        i = e;
    }
    return true;
}

template <typename T>
bool num_list(const std::string& s, size_t p, std::vector<T>& out) {
    if (p >= s.size() || s[p] != '[') return false;
    const size_t end = s.find(']', p);
    if (end == std::string::npos) return false;
    const char* c = s.c_str() + p + 1;
    const char* e = s.c_str() + end;
    while (c < e) {
        while (c < e && (std::isspace((unsigned char) *c) || *c == ',')) ++c;
        if (c >= e) break;
        char* next = nullptr;
        const double v = std::strtod(c, &next);
        if (next == c) return false;
        out.push_back((T) v);
        c = next;
    }
    return true;
}

std::string braced(const std::string& s, size_t p) {
    if (p >= s.size() || s[p] != '{') return "";
    int depth = 0;
    for (size_t q = p; q < s.size(); ++q) {
        if (s[q] == '{') ++depth;
        if (s[q] == '}' && --depth == 0) return s.substr(p, q - p + 1);
    }
    return "";
}

bool num_value(const std::string& s, const char* key, double& out) {
    const size_t p = find_key(s, key);
    if (p == std::string::npos) return false;
    char* next = nullptr;
    out = std::strtod(s.c_str() + p, &next);
    return next != s.c_str() + p;
}

void free_all(Module* s) {
    if (s->plan_ok) cufftDestroy(s->plan);
    cudaFree(s->atoms_d);
    cudaFree(s->which_d);
    cudaFree(s->excl_keys_d);
    cudaFree(s->excl_pairs_d);
    cudaFree(s->grids_d);
    cudaFree(s->c_d);
    cudaFree(s->partial_d);
    cudaFree(s->acc_d);
}

void clear_binding(Module* s) {
    s->bound = false;
    s->pos = s->forces = s->energy = s->params = s->globals = s->box = s->tables = s->npairs = s->ncounts = Slot{};
}

const char* slot_problem(const molink_buffer_slot& slot, molink_location loc, bool need_write) {
    if (slot.location != loc) return loc == MOLINK_LOC_HOST ? "must be host memory" : "must be device memory";
    if (slot.ptr == nullptr) return "has a null pointer";
    const bool ok = need_write ? (slot.access == MOLINK_ACCESS_WRITE || slot.access == MOLINK_ACCESS_READWRITE)
                               : (slot.access == MOLINK_ACCESS_READ || slot.access == MOLINK_ACCESS_READWRITE);
    return ok ? nullptr : "access mode does not match the module's use";
}

template <typename T>
bool upload(T** dst, const std::vector<T>& v) {
    if (v.empty()) return true;
    return cudaMalloc(dst, v.size() * sizeof(T)) == cudaSuccess &&
           cudaMemcpy(*dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

} // namespace

extern "C" {

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    create_error.clear();
    if (!desc || !out) return create_fail(MOLINK_ERR_INVALID_ARG, "null descriptor or output pointer");
    if (desc->abi_version != MOLINK_ABI_VERSION) return create_fail(MOLINK_ERR_INVALID_ARG, "abi_version mismatch");
    *out = nullptr;
    const std::string json = desc->manifest_json ? std::string(desc->manifest_json, desc->manifest_len) : std::string();
    std::vector<std::string> per_particle, globals;
    const size_t pp = find_key(json, "per_particle"), pg = find_key(json, "globals"), pn = find_key(json, "n_atoms"),
                 pperiodic = find_key(json, "periodic");
    if (pp == std::string::npos || pg == std::string::npos || pn == std::string::npos || pperiodic == std::string::npos ||
        !string_list(json, pp, per_particle) || !string_list(json, pg, globals))
        return create_fail(MOLINK_ERR_INVALID_ARG, "not a MOLINK create JSON (per_particle, globals, n_atoms, periodic)");
    if (per_particle != std::vector<std::string>{"q"})
        return create_fail(MOLINK_ERR_INVALID_ARG, "per_particle must be [q]");
    if (globals.size() != 2)
        return create_fail(MOLINK_ERR_INVALID_ARG, "globals must be [theta, probe]");
    if (json.compare(pperiodic, 4, "true") != 0)
        return create_fail(MOLINK_ERR_INVALID_ARG, "Cross-PME needs a periodic System");
    if (find_key(json, "tables") == std::string::npos || find_key(json, "neighbor_lists") == std::string::npos)
        return create_fail(MOLINK_ERR_INVALID_ARG, "needs the table G and the neighbor list ab");
    const size_t pc = find_key(json, "config");
    const std::string cfg = pc == std::string::npos ? std::string() : braced(json, pc);
    std::vector<int> grid, a, b, excl;
    std::vector<double> box_ref;
    auto* s = new Module();
    s->n_atoms = (int) std::strtol(json.c_str() + pn, nullptr, 10);
    const size_t pgrid = find_key(cfg, "grid"), pa = find_key(cfg, "a"), pb = find_key(cfg, "b"),
                 pe = find_key(cfg, "excluded"), pbox = find_key(cfg, "box_ref");
    if (cfg.empty() || pgrid == std::string::npos || pa == std::string::npos || pb == std::string::npos ||
        pe == std::string::npos || pbox == std::string::npos || !num_list(cfg, pgrid, grid) || grid.size() != 3 ||
        !num_list(cfg, pa, a) || !num_list(cfg, pb, b) || !num_list(cfg, pe, excl) || excl.size() % 2 != 0 ||
        !num_list(cfg, pbox, box_ref) || box_ref.size() != 9 || !num_value(cfg, "alpha", s->alpha) ||
        !num_value(cfg, "cutoff", s->cutoff) || !num_value(cfg, "coulomb", s->coulomb) ||
        !num_value(cfg, "background", s->background) || a.empty() || b.empty()) {
        delete s;
        return create_fail(MOLINK_ERR_INVALID_ARG, "config needs grid[3], alpha, cutoff, coulomb, background, box_ref[9],"
                                                   " a, b (non-empty), excluded (pairs)");
    }
    {
        double dv = 0.0;
        if (num_value(cfg, "defect", dv)) s->defect = (int) dv;
        const size_t pm = find_key(cfg, "excluded_minimum_image");
        if (pm == std::string::npos || !(cfg.compare(pm, 4, "true") == 0 || cfg.compare(pm, 5, "false") == 0)) {
            delete s;
            return create_fail(MOLINK_ERR_INVALID_ARG, "config needs excluded_minimum_image (true / false)");
        }
        s->excl_periodic = cfg.compare(pm, 4, "true") == 0;
        const size_t pf = find_key(cfg, "fft");
        if (pf != std::string::npos) {
            if (cfg.compare(pf, 8, "\"single\"") == 0) s->fft_single = true;
            else if (cfg.compare(pf, 8, "\"double\"") != 0) {
                delete s;
                return create_fail(MOLINK_ERR_INVALID_ARG, "config fft must be \"single\" or \"double\"");
            }
        }
    }
    s->nx = grid[0];
    s->ny = grid[1];
    s->nz = grid[2];
    s->n_grid = (size_t) s->nx * s->ny * s->nz;
    for (int d = 0; d < 9; d++) s->box_ref[d] = box_ref[d];
    // the table must be one table "G" of n_grid doubles
    if (json.find("\"G\"", find_key(json, "tables")) == std::string::npos) {
        delete s;
        return create_fail(MOLINK_ERR_INVALID_ARG, "table \"G\" missing");
    }
    std::vector<char> mark(s->n_atoms, 0);
    std::vector<int> atoms, which;
    for (int i : a) {
        if (i < 0 || i >= s->n_atoms || mark[i]) { delete s; return create_fail(MOLINK_ERR_INVALID_ARG, "bad atom in a"); }
        mark[i] = 1;
        atoms.push_back(i);
        which.push_back(0);
    }
    for (int i : b) {
        if (i < 0 || i >= s->n_atoms || mark[i]) { delete s; return create_fail(MOLINK_ERR_INVALID_ARG, "bad atom in b (or in a too)"); }
        mark[i] = 2;
        atoms.push_back(i);
        which.push_back(1);
    }
    std::vector<long long> keys;
    for (size_t k = 0; k < excl.size(); k += 2) {
        const int i = excl[k], j = excl[k + 1];
        if (i < 0 || j < 0 || i >= s->n_atoms || j >= s->n_atoms || mark[i] != 1 || mark[j] != 2) {
            delete s;
            return create_fail(MOLINK_ERR_INVALID_ARG, "excluded pairs must be (atom of a, atom of b)");
        }
        keys.push_back((long long) i * s->n_atoms + j);
    }
    std::sort(keys.begin(), keys.end());
    s->n_ab = (int) atoms.size();
    s->n_excl = (int) keys.size();
    s->n_partial = (int) std::min<size_t>((s->n_grid + kThreads - 1) / kThreads, 1024);
    bool ok = upload(&s->atoms_d, atoms) && upload(&s->which_d, which) && upload(&s->excl_keys_d, keys) &&
              upload(&s->excl_pairs_d, excl) &&
              cudaMalloc(&s->grids_d, 2 * s->n_grid * sizeof(long long)) == cudaSuccess &&
              cudaMalloc(&s->c_d, s->n_grid * (s->fft_single ? sizeof(cufftComplex) : sizeof(cufftDoubleComplex))) == cudaSuccess &&
              cudaMalloc(&s->partial_d, s->n_partial * sizeof(double)) == cudaSuccess &&
              cudaMalloc(&s->acc_d, (3 * (size_t) s->n_atoms + 1) * sizeof(long long)) == cudaSuccess;
    if (!ok) {
        free_all(s);
        delete s;
        return create_fail(MOLINK_ERR_OOM, "device allocation failed");
    }
    if (cufftPlan3d(&s->plan, s->nx, s->ny, s->nz, s->fft_single ? CUFFT_C2C : CUFFT_Z2Z) != CUFFT_SUCCESS) {
        free_all(s);
        delete s;
        return create_fail(MOLINK_ERR_DEVICE, "cufftPlan3d failed");
    }
    s->plan_ok = true;
    *out = reinterpret_cast<molink_module*>(s);
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    Module* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    free_all(s);
    delete s;
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module* m) {
    (void) m;
    return "{\"name\":\"hdex_cross_pme\",\"variant\":\"native_cuda\",\"abi\":\"0.1\"}";
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    Module* s = as_state(m);
    std::lock_guard<std::mutex> lk(s->mu);
    clear_binding(s);
    if (!map || (!map->slots && map->n_slots > 0)) {
        s->last_error = "buffer map is null";
        return MOLINK_ERR_INVALID_ARG;
    }
    const size_t n = (size_t) s->n_atoms;
    for (size_t i = 0; i < map->n_slots; ++i) {
        const molink_buffer_slot& slot = map->slots[i];
        if (!slot.name) {
            s->last_error = "buffer slot without a name";
            return MOLINK_ERR_INVALID_ARG;
        }
        const std::string name(slot.name);
        Slot* view = nullptr;
        molink_location loc = MOLINK_LOC_DEVICE;
        bool write = false;
        size_t want = 0;
        if (name == "positions") { view = &s->pos; want = 3 * n * sizeof(float); }
        else if (name == "forces") { view = &s->forces; write = true; want = 3 * n * sizeof(float); }
        else if (name == "energy") { view = &s->energy; write = true; want = sizeof(double); }
        else if (name == "particle_params") { view = &s->params; want = n * sizeof(double); }
        else if (name == "tables") { view = &s->tables; want = s->n_grid * sizeof(double); }
        else if (name == "globals") { view = &s->globals; loc = MOLINK_LOC_HOST; want = 2 * sizeof(double); }
        else if (name == "box") { view = &s->box; loc = MOLINK_LOC_HOST; want = 9 * sizeof(double); }
        else if (name == "neighbor_pairs") { view = &s->npairs; want = slot.nbytes; }
        else if (name == "neighbor_counts") { view = &s->ncounts; want = 2 * sizeof(int); }
        else continue;
        const char* problem = view->seen ? "bound more than once" : slot_problem(slot, loc, write);
        if (!problem && slot.nbytes != want) problem = "has the wrong size";
        if (problem) {
            s->last_error = "buffer slot '" + name + "' " + problem;
            clear_binding(s);
            return MOLINK_ERR_INVALID_ARG;
        }
        view->ptr = slot.ptr;
        view->nbytes = slot.nbytes;
        view->seen = true;
    }
    if (!s->pos.seen || !s->forces.seen || !s->energy.seen || !s->params.seen || !s->globals.seen || !s->box.seen ||
        !s->tables.seen || !s->npairs.seen || !s->ncounts.seen || s->npairs.nbytes % (2 * sizeof(int)) != 0) {
        s->last_error = "required buffer missing: positions, forces, energy, particle_params, globals, box, tables,"
                        " neighbor_pairs, neighbor_counts";
        clear_binding(s);
        return MOLINK_ERR_INVALID_ARG;
    }
    s->bound = true;
    s->last_error.clear();
    return MOLINK_OK;
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
    Module* s = as_state(m);
    if (!variant_id) return MOLINK_ERR_INVALID_ARG;
    if (std::strcmp(variant_id, "native_cuda") != 0) {
        s->last_error = "only variant 'native_cuda' is built";
        return MOLINK_ERR_UNSUPPORTED;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event* wait, size_t n_wait,
                                    molink_event* signal) {
    Module* s = as_state(m);
    (void) signal;
    std::lock_guard<std::mutex> lk(s->mu);
    if (!s->bound) {
        s->last_error = "no active binding: call bind_buffers before every enqueue (rule B1)";
        return MOLINK_ERR_CONTRACT;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    molink_status status = MOLINK_OK;
    for (size_t i = 0; i < n_wait; ++i)
        if (!wait || cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(wait[i]), 0) != cudaSuccess) {
            s->last_error = "cudaStreamWaitEvent failed";
            status = MOLINK_ERR_DEVICE;
            break;
        }
    const double* gl = static_cast<const double*>(s->globals.ptr);
    const double theta = gl[0], probe = gl[1];
    const double* bx = static_cast<const double*>(s->box.ptr);
    for (int d = 0; status == MOLINK_OK && d < 9; d++)
        if (std::fabs(bx[d] - s->box_ref[d]) > 1e-12 * (1.0 + std::fabs(s->box_ref[d]))) {
            s->last_error = "box differs from box_ref: the influence table and background are built for a fixed box"
                            " (NVT only, plan D4)";
            status = MOLINK_ERR_CONTRACT;
        }
    const int n = s->n_atoms;
    float* forces = static_cast<float*>(s->forces.ptr);
    double* energy = static_cast<double*>(s->energy.ptr);
    if (status == MOLINK_OK && probe == 0.0 && theta == 0.0) {
        zero_kernel<<<(3 * n + kThreads - 1) / kThreads, kThreads, 0, cs>>>(forces, energy, n);
    }
    else if (status == MOLINK_OK) {
        const Box box = makeBox(bx);
        const float* pos = static_cast<const float*>(s->pos.ptr);
        const double* q = static_cast<const double*>(s->params.ptr);
        const double* G = static_cast<const double*>(s->tables.ptr);
        long long* grid_a = s->grids_d;
        long long* grid_b = s->grids_d + s->n_grid;
        long long* facc = s->acc_d;
        long long* eacc = s->acc_d + 3 * (size_t) n;
        const int grid_blocks = (int) std::min<size_t>((s->n_grid + kThreads - 1) / kThreads, 65535);
        cudaMemsetAsync(s->grids_d, 0, 2 * s->n_grid * sizeof(long long), cs);
        cudaMemsetAsync(s->acc_d, 0, (3 * (size_t) n + 1) * sizeof(long long), cs);
        spread_kernel<<<s->n_ab, kInterpThreads, 0, cs>>>(pos, q, s->atoms_d, s->which_d, s->n_ab, box, s->nx, s->ny,
                                                          s->nz, grid_a, grid_b);
        cufftSetStream(s->plan, cs);
        cufftResult fr;
        if (s->fft_single) {
            cufftComplex* c = static_cast<cufftComplex*>(s->c_d);
            pack_kernel<<<grid_blocks, kThreads, 0, cs>>>(grid_a, grid_b, c, s->n_grid);
            fr = cufftExecC2C(s->plan, c, c, CUFFT_FORWARD);
            convolve_kernel<<<grid_blocks, kThreads, 0, cs>>>(c, G, s->n_grid);
            if (fr == CUFFT_SUCCESS) fr = cufftExecC2C(s->plan, c, c, CUFFT_INVERSE);
            energy_partial_kernel<<<s->n_partial, kThreads, 0, cs>>>(grid_b, c, s->n_grid, s->partial_d);
            interpolate_kernel<<<s->n_ab, kInterpThreads, 0, cs>>>(pos, q, s->atoms_d, s->which_d, s->n_ab, box, s->nx,
                                                                   s->ny, s->nz, c, facc, s->defect == 1);
        }
        else {
            cufftDoubleComplex* c = static_cast<cufftDoubleComplex*>(s->c_d);
            pack_kernel<<<grid_blocks, kThreads, 0, cs>>>(grid_a, grid_b, c, s->n_grid);
            fr = cufftExecZ2Z(s->plan, c, c, CUFFT_FORWARD);
            convolve_kernel<<<grid_blocks, kThreads, 0, cs>>>(c, G, s->n_grid);
            if (fr == CUFFT_SUCCESS) fr = cufftExecZ2Z(s->plan, c, c, CUFFT_INVERSE);
            energy_partial_kernel<<<s->n_partial, kThreads, 0, cs>>>(grid_b, c, s->n_grid, s->partial_d);
            interpolate_kernel<<<s->n_ab, kInterpThreads, 0, cs>>>(pos, q, s->atoms_d, s->which_d, s->n_ab, box, s->nx,
                                                                   s->ny, s->nz, c, facc, s->defect == 1);
        }
        if (fr != CUFFT_SUCCESS) {
            s->last_error = "cufft execution failed";
            status = MOLINK_ERR_DEVICE;
        }
        energy_final_kernel<<<1, kThreads, 0, cs>>>(s->partial_d, s->n_partial, eacc);
        const long long capacity = (long long) (s->npairs.nbytes / (2 * sizeof(int)));
        const int pair_grid = (int) std::max<long long>(1, std::min<long long>((capacity + kThreads - 1) / kThreads, 65535));
        if (s->defect != 2) real_space_kernel<<<pair_grid, kThreads, 0, cs>>>(static_cast<const int*>(s->npairs.ptr), capacity,
                                                          static_cast<const int*>(s->ncounts.ptr), pos, q, s->alpha,
                                                          s->coulomb, s->cutoff * s->cutoff, s->excl_keys_d, s->n_excl,
                                                          (long long) n, box, facc, eacc);
        if (s->n_excl > 0 && s->defect != 3)
            excluded_kernel<<<(s->n_excl + kThreads - 1) / kThreads, kThreads, 0, cs>>>(
                s->excl_pairs_d, s->n_excl, pos, q, s->alpha, s->coulomb, s->excl_periodic, box, facc, eacc);
        const bool readout = probe != 0.0;
        finish_kernel<<<(3 * n + kThreads - 1) / kThreads, kThreads, 0, cs>>>(
            facc, eacc, s->defect == 4 ? 0.0 : s->background, readout ? 0.0 : theta, readout ? 1.0 : theta, forces, energy, n);
    }
    if (status == MOLINK_OK) {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            s->last_error = cudaGetErrorString(err);
            status = MOLINK_ERR_DEVICE;
        }
    }
    clear_binding(s);
    return status;
}

molink_status molink_module_validate(molink_module* m, const molink_reference* ref, molink_report** out) {
    (void) m; (void) ref; (void) out;
    return MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_report_free(molink_report* r) { (void) r; return MOLINK_OK; }

const char* molink_module_last_error(const molink_module* m) {
    return as_state(m)->last_error.c_str();
}

const char* molink_module_create_error(void) {
    return create_error.empty() ? nullptr : create_error.c_str();
}

} // extern "C"
