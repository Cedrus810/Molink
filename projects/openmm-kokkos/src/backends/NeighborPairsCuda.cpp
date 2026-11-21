#include "backends/NeighborPairsCuda.h"
#include "backends/MolinkCudaBackend.h"
#include "openmm/NonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/cuda/CudaNonbondedUtilities.h"
#include <algorithm>
#include <cstdint>

using namespace OpenMM;

namespace {

const int kThreads = 256;
const int kTile = 32;  // CudaContext::TileSize = sizeof(tileflags)*8(36a30cb CudaContext.cpp:83)

void checkRt(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw OpenMMException(std::string("MOLINKForce neighbor list: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ void push(int a, int b, int2* __restrict__ pairs, unsigned int* __restrict__ raw, unsigned int cap) {
    const unsigned int k = atomicAdd(raw, 1u);
    if (k < cap)
        pairs[k] = make_int2(a, b);
}

// 2026-11-10 第二版(用户"优化一波"): 第一版按块筛选对"A 很少、B 很多"几乎无效, 2080 Ti DHFR 上每步转换约 0.077 ms
// (experiments/2026-11-10_neighbor_perf)。现在: 每步先把组标记按内部行序排好(rowFlags, 一次 N 长的 gather),
// 每个 warp 处理一个块: lane i 拿 x 侧第 i 个原子, lane j 拿 y 侧第 j 个原子, 各读一次自己的标记(合并读),
// 用 warp 投票得到"y 侧谁在 A / B";整块没有可配的对就整个 warp 跳过(A 很少时绝大多数块在这里跳过)。
// 有对的块: 每个 lane 数自己要写几对, warp 内前缀和, 一次原子加拿起点, 再逐个写。

const unsigned int kFull = 0xffffffffu;

// 内部行 -> 组标记(bit0 A, bit1 B); padding 行为 0。
__global__ void rowFlagsKernel(const int* __restrict__ atomIndex, const signed char* __restrict__ member,
                               unsigned char* __restrict__ rowFlags, int numAtoms, int paddedRows) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < paddedRows; row += blockDim.x * gridDim.x)
        rowFlags[row] = row < numAtoms ? (unsigned char) member[atomIndex[row]] : 0;
}

// 一个 warp 处理一个块: lane 的 x 侧行 r1, y 侧行 r2(>= numAtoms 表示空位)。diag: 对角块, 只取 j > i。
// hasB = 0(A 组内部): 对 (x, y) 两个都在 A; hasB = 1: (x∈A, y∈B) 写 (x, y), (y∈A, x∈B) 写 (y, x)。
__device__ __forceinline__ void warpTile(int lane, int r1, int r2, bool diag, const unsigned char* __restrict__ rowFlags,
                                         const int* __restrict__ atomIndex, int hasB, int2* __restrict__ pairs,
                                         unsigned int* __restrict__ raw, unsigned int cap, int numAtoms) {
    const int fx = r1 < numAtoms ? rowFlags[r1] : 0;
    const int fy = r2 < numAtoms ? rowFlags[r2] : 0;
    const unsigned int yA = __ballot_sync(kFull, fy & 1), yB = __ballot_sync(kFull, fy & 2);
    unsigned int fwd, rev;
    if (hasB) {
        fwd = (fx & 1) ? yB : 0u;
        rev = (fx & 2) ? yA : 0u;
    }
    else {
        fwd = (fx & 1) ? yA : 0u;
        rev = 0u;
    }
    if (diag) {
        const unsigned int keep = lane == 31 ? 0u : (kFull << (lane + 1));
        fwd &= keep;
        rev &= keep;
    }
    const int c = __popc(fwd) + __popc(rev);
    if (__ballot_sync(kFull, c != 0) == 0)
        return;  // warp 一致
    const int sy = fy != 0 ? atomIndex[r2] : 0;
    const int sx = c != 0 ? atomIndex[r1] : 0;
    int incl = c;
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(kFull, incl, o);
        if (lane >= o)
            incl += v;
    }
    const unsigned int total = (unsigned int) __shfl_sync(kFull, incl, 31);
    unsigned int base = 0;
    if (lane == 31)
        base = atomicAdd(raw, total);
    base = __shfl_sync(kFull, base, 31);
    unsigned int k = base + (unsigned int) (incl - c);
    for (int j = 0; j < 32; ++j) {
        const int s2 = __shfl_sync(kFull, sy, j);
        if ((fwd >> j) & 1u) {
            if (k < cap)
                pairs[k] = make_int2(sx, s2);
            ++k;
        }
        if ((rev >> j) & 1u) {
            if (k < cap)
                pairs[k] = make_int2(s2, sx);
            ++k;
        }
    }
}

// 含排除关系的块(静态, 含对角块; 存为 (max, min))。一个 warp 一个块。
__global__ void exclusionTilesKernel(const int2* __restrict__ tiles, int numTiles, const unsigned char* __restrict__ rowFlags,
                                     const int* __restrict__ atomIndex, int hasB, int2* __restrict__ pairs,
                                     unsigned int* __restrict__ raw, unsigned int cap, int numAtoms) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, warps = (gridDim.x * blockDim.x) >> 5;
    for (int t = warp; t < numTiles; t += warps) {
        const int2 tile = tiles[t];
        warpTile(lane, tile.x * kTile + lane, tile.y * kTile + lane, tile.x == tile.y, rowFlags, atomIndex, hasB, pairs, raw,
                 cap, numAtoms);
    }
}

// 主表: interactingTiles[t] = x 块, interactingAtoms[t*32 + j] = y 侧原子(不足填 NUM_ATOMS)。一个 warp 一个块。
__global__ void interactingTilesKernel(const int* __restrict__ tiles, const int* __restrict__ atoms,
                                       const unsigned int* __restrict__ interactionCount, unsigned int maxTiles,
                                       const unsigned char* __restrict__ rowFlags, const int* __restrict__ atomIndex, int hasB,
                                       int2* __restrict__ pairs, unsigned int* __restrict__ raw, unsigned int cap,
                                       int numAtoms) {
    const unsigned int numTiles = min(interactionCount[0], maxTiles);
    const int lane = threadIdx.x & 31;
    const unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, warps = (gridDim.x * blockDim.x) >> 5;
    for (unsigned int t = warp; t < numTiles; t += warps)
        warpTile(lane, tiles[t] * kTile + lane, atoms[(size_t) t * kTile + lane], false, rowFlags, atomIndex, hasB, pairs, raw,
                 cap, numAtoms);
}

// 单对表: 每线程一对; 内部行先查 rowFlags, 只有可能成对时才读 atomIndex。
__device__ __forceinline__ void emitSingle(int r1, int r2, const unsigned char* __restrict__ rowFlags,
                                           const int* __restrict__ atomIndex, int hasB, int2* __restrict__ pairs,
                                           unsigned int* __restrict__ raw, unsigned int cap) {
    const int f1 = rowFlags[r1], f2 = rowFlags[r2];
    const bool fwd = hasB ? ((f1 & 1) && (f2 & 2)) : ((f1 & 1) && (f2 & 1));
    const bool rev = hasB && (f2 & 1) && (f1 & 2);
    if (!fwd && !rev)
        return;
    const int s1 = atomIndex[r1], s2 = atomIndex[r2];
    if (fwd) {
        const unsigned int k = atomicAdd(raw, 1u);
        if (k < cap)
            pairs[k] = make_int2(s1, s2);
    }
    if (rev) {
        const unsigned int k = atomicAdd(raw, 1u);
        if (k < cap)
            pairs[k] = make_int2(s2, s1);
    }
}

__global__ void singlePairsKernel(const int2* __restrict__ single, const unsigned int* __restrict__ interactionCount,
                                  unsigned int maxPairs, const unsigned char* __restrict__ rowFlags,
                                  const int* __restrict__ atomIndex, int hasB, int2* __restrict__ pairs,
                                  unsigned int* __restrict__ raw, unsigned int cap, int numAtoms) {
    const unsigned int n = min(interactionCount[1], maxPairs);
    for (unsigned int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += blockDim.x * gridDim.x) {
        const int2 pr = single[p];
        if (pr.x < numAtoms && pr.y < numAtoms)
            emitSingle(pr.x, pr.y, rowFlags, atomIndex, hasB, pairs, raw, cap);
    }
}

// 每个视图 v(模块声明的一张表)写它对应的去重后的表 l = viewToList[v] 的 (起点, 对数)。只有一个模块且无重复时 v == l。
__global__ void finalizeKernel(const unsigned int* __restrict__ raw, const int* __restrict__ offset,
                               const int* __restrict__ capacity, const int* __restrict__ viewToList,
                               int* __restrict__ counts, int numViews) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < numViews) {
        const int l = viewToList[v];
        counts[2 * v] = offset[l];
        counts[2 * v + 1] = (int) min(raw[l], (unsigned int) capacity[l]);
    }
}

int gridFor(long long work) {
    const long long blocks = (work + kThreads - 1) / kThreads;
    return (int) std::max(1LL, std::min(blocks, 65535LL));
}

} // namespace

struct MolinkNeighborPairs::Shared {
    bool alive = true;
    bool pending = false;       // 本次评估排队了 build, 计数还没查
    unsigned int* pinned = nullptr;
    cudaEvent_t event = nullptr;
    std::vector<int> capacity;  // 与 build 用的一致
    std::vector<int> wanted;    // post computation 发现溢出后要的容量
    CudaContext* cu = nullptr;
};

namespace {

class NeighborPostCheck : public ComputeContext::ForcePostComputation {
public:
    explicit NeighborPostCheck(std::shared_ptr<MolinkNeighborPairs::Shared> state) : s(std::move(state)) {
    }
    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) override {
        if (!s->alive || !s->pending)
            return 0.0;
        s->pending = false;
        checkRt(cudaEventSynchronize(s->event), "cudaEventSynchronize");
        bool overflow = false;
        for (size_t l = 0; l < s->capacity.size(); ++l)
            if (s->pinned[l] > (unsigned int) s->capacity[l]) {
                s->wanted[l] = std::max(s->wanted[l], (int) (1.2 * s->pinned[l]) + 1);
                overflow = true;
            }
        if (overflow)
            s->cu->setForcesValid(false);  // OpenMM 整次重算; 下一次 build 先扩容
        return 0.0;
    }

private:
    std::shared_ptr<MolinkNeighborPairs::Shared> s;
};

} // namespace

MolinkNeighborPairs::~MolinkNeighborPairs() {
    // 调用方保证 OpenMM context 是当前 context。post computation 归 OpenMM context, 这里只标记失效。
    if (shared) {
        shared->alive = false;
        if (shared->event != nullptr)
            cudaEventDestroy(shared->event);
        if (shared->pinned != nullptr)
            cudaFreeHost(shared->pinned);
        shared->event = nullptr;
        shared->pinned = nullptr;
    }
}

void MolinkNeighborPairs::initialize(CudaContext& cu, const MOLINKForce& force, const System& system) {
    // 视图: 全部模块声明的表, 按模块、模块内下标排; 去重: 组 A、组 B 作为集合都相同(A×B 与 B×A 不算相同)。
    struct ListSpec {
        std::vector<int> a, b;  // 排序后的组(去重用)
        const std::vector<int>* rawA;
        const std::vector<int>* rawB;
        int capacity;            // 声明的初始容量最大值; 0 = 自动
    };
    std::vector<ListSpec> lists;
    viewOffset.clear();
    viewToList.clear();
    numViews = 0;
    numAtoms = system.getNumParticles();
    const NonbondedForce* nbf = nullptr;
    for (int m = 0; m < force.getNumModules(); ++m) {
        viewOffset.push_back(numViews);
        for (int l = 0; l < force.getNumNeighborLists(m); ++l, ++numViews) {
            if (nbf == nullptr) {
                for (int i = 0; i < system.getNumForces() && nbf == nullptr; ++i)
                    nbf = dynamic_cast<const NonbondedForce*>(&system.getForce(i));
                if (nbf == nullptr || nbf->getNonbondedMethod() == NonbondedForce::NoCutoff)
                    throw OpenMMException("MOLINKForce: neighbor lists use OpenMM's nonbonded neighbor list, which needs a "
                                          "NonbondedForce with a cutoff; this System has none (docs/NEIGHBOR_LIST_DESIGN.md §2.7)");
            }
            const std::string& name = force.getNeighborListName(l, m);
            const double cutoff = nbf->getCutoffDistance();
            if (force.getNeighborListCutoff(l, m) > cutoff)
                throw OpenMMException("MOLINKForce: neighbor list '" + name + "' has d_max " +
                                      std::to_string(force.getNeighborListCutoff(l, m)) + " nm > the nonbonded cutoff " +
                                      std::to_string(cutoff) + " nm (docs/NEIGHBOR_LIST_DESIGN.md §2.1)");
            const std::vector<int>& a = force.getNeighborListGroupA(l, m);
            const std::vector<int>& b = force.getNeighborListGroupB(l, m);
            for (const std::vector<int>* g : {&a, &b})
                for (int i : *g)
                    if (i >= numAtoms)
                        throw OpenMMException("MOLINKForce: neighbor list '" + name + "' has atom " + std::to_string(i) +
                                              " >= the number of particles");
            ListSpec spec{a, b, &a, &b, force.getNeighborListInitialCapacity(l, m)};
            std::sort(spec.a.begin(), spec.a.end());
            std::sort(spec.b.begin(), spec.b.end());
            int found = -1;
            for (size_t k = 0; k < lists.size() && found < 0; ++k)
                if (lists[k].a == spec.a && lists[k].b == spec.b)
                    found = (int) k;
            if (found < 0) {
                found = (int) lists.size();
                lists.push_back(spec);
            }
            else
                lists[found].capacity = std::max(lists[found].capacity, spec.capacity);
            viewToList.push_back(found);
        }
    }
    viewOffset.push_back(numViews);
    numLists = (int) lists.size();
    if (numLists == 0)
        return;
    const double cutoff = nbf->getCutoffDistance();
    std::vector<signed char> member((size_t) numLists * numAtoms, 0);
    for (int l = 0; l < numLists; ++l) {
        const std::vector<int>& a = *lists[l].rawA;
        const std::vector<int>& b = *lists[l].rawB;
        for (int i : a)
            member[(size_t) l * numAtoms + i] |= 1;
        for (int i : b)
            member[(size_t) l * numAtoms + i] |= 2;
        hasGroupB.push_back(b.empty() ? 0 : 1);
        long long all = b.empty() ? (long long) a.size() * ((long long) a.size() - 1) / 2 : (long long) a.size() * b.size();
        long long cap = lists[l].capacity;
        if (cap == 0)
            cap = std::min(all, 1024LL * (long long) a.size());
        capacity.push_back((int) std::max(1LL, std::min(cap, (long long) INT32_MAX / 4)));
    }
    // 让单独算 MOLINKForce 所在的组时 OpenMM 也准备邻居表(§2.4); cutoff 同 NonbondedForce, 不改变建表用的最大 cutoff,
    // 同组已有 NonbondedForce 时也满足"同组 cutoff 相同"。supportsPairList = true: 我们处理 singlePairs, 不关掉 OpenMM 的单对表。
    cu.getNonbondedUtilities().addInteraction(true, nbf->usesPeriodicBoundaryConditions(), false, cutoff,
                                              std::vector<std::vector<int>>(), "", force.getForceGroup(), true, true);
    memberFlags.initialize(cu, member.size(), 1, "molinkNeighborMember");
    memberFlags.upload(member.data());
    rowFlags.initialize(cu, (size_t) numLists * cu.getNumAtomBlocks() * kTile, 1, "molinkNeighborRowFlags");
    rawCounts.initialize<unsigned int>(cu, numLists, "molinkNeighborRawCounts");
    counts.initialize<int>(cu, 2 * numViews, "molinkNeighborCounts");
    shared = std::make_shared<Shared>();
    shared->cu = &cu;
    shared->capacity = capacity;
    shared->wanted = capacity;
    checkRt(cudaMallocHost(&shared->pinned, numLists * sizeof(unsigned int)), "cudaMallocHost");
    checkRt(cudaEventCreateWithFlags(&shared->event, cudaEventDisableTiming), "cudaEventCreate");
    cu.addPostComputation(new NeighborPostCheck(shared));
    allocatePairs(cu);
}

void MolinkNeighborPairs::allocatePairs(CudaContext& cu) {
    offset.assign(numLists, 0);
    size_t total = 0;
    for (int l = 0; l < numLists; ++l) {
        offset[l] = (int) total;
        total += (size_t) capacity[l];
    }
    if (pairs.isInitialized())
        pairs.resize(total);
    else
        pairs.initialize(cu, total, 2 * sizeof(int), "molinkNeighborPairs");
    std::vector<int> m(offset);
    m.insert(m.end(), capacity.begin(), capacity.end());
    m.insert(m.end(), viewToList.begin(), viewToList.end());
    if (!meta.isInitialized())
        meta.initialize<int>(cu, 2 * numLists + numViews, "molinkNeighborMeta");
    meta.upload(m);  // 同步上传, 只在初始化与扩容时
    shared->capacity = capacity;
}

void MolinkNeighborPairs::build(CudaContext& cu, cudaStream_t stream) {
    if (numLists == 0)
        return;
    bool grow = false;
    for (int l = 0; l < numLists; ++l)
        if (shared->wanted[l] > capacity[l]) {
            capacity[l] = shared->wanted[l];
            grow = true;
        }
    if (grow)
        allocatePairs(cu);
    CudaNonbondedUtilities& nb = cu.getNonbondedUtilities();
    const int* atomIndex = (const int*) molinkDevPtr(cu.getAtomIndexArray());
    const int numBlocks = cu.getNumAtomBlocks();
    CudaArray& exclTiles = nb.getExclusionTiles();
    CudaArray& tiles = nb.getInteractingTiles();
    CudaArray& tileAtoms = nb.getInteractingAtoms();
    CudaArray& count = nb.getInteractionCount();
    CudaArray& single = nb.getSinglePairs();
    checkRt(cudaMemsetAsync(molinkDevPtr(rawCounts), 0, numLists * sizeof(unsigned int), stream), "memset counts");
    const int paddedRows = numBlocks * kTile;
    const int warpGrid = 1024;  // 1024 块 × 8 warp, warp 跨步循环
    for (int l = 0; l < numLists; ++l) {
        const signed char* member = (const signed char*) molinkDevPtr(memberFlags) + (size_t) l * numAtoms;
        unsigned char* rf = (unsigned char*) molinkDevPtr(rowFlags) + (size_t) l * paddedRows;
        int2* out = (int2*) molinkDevPtr(pairs) + offset[l];
        unsigned int* raw = (unsigned int*) molinkDevPtr(rawCounts) + l;
        const unsigned int cap = (unsigned int) capacity[l];
        rowFlagsKernel<<<gridFor(paddedRows), kThreads, 0, stream>>>(atomIndex, member, rf, numAtoms, paddedRows);
        if (exclTiles.getSize() > 0)
            exclusionTilesKernel<<<warpGrid, kThreads, 0, stream>>>((const int2*) molinkDevPtr(exclTiles),
                                                                   (int) exclTiles.getSize(), rf, atomIndex, hasGroupB[l],
                                                                   out, raw, cap, numAtoms);
        if (tiles.isInitialized() && tiles.getSize() > 0)
            interactingTilesKernel<<<warpGrid, kThreads, 0, stream>>>(
                (const int*) molinkDevPtr(tiles), (const int*) molinkDevPtr(tileAtoms), (const unsigned int*) molinkDevPtr(count),
                (unsigned int) tiles.getSize(), rf, atomIndex, hasGroupB[l], out, raw, cap, numAtoms);
        if (single.isInitialized() && single.getSize() > 0)
            singlePairsKernel<<<gridFor((long long) single.getSize()), kThreads, 0, stream>>>(
                (const int2*) molinkDevPtr(single), (const unsigned int*) molinkDevPtr(count), (unsigned int) single.getSize(),
                rf, atomIndex, hasGroupB[l], out, raw, cap, numAtoms);
    }
    // neighbor_counts = (offset, min(raw, capacity)); 原始计数异步下载给 post computation 查溢出。
    finalizeKernel<<<gridFor(numViews), kThreads, 0, stream>>>(
        (const unsigned int*) molinkDevPtr(rawCounts), (const int*) molinkDevPtr(meta), (const int*) molinkDevPtr(meta) + numLists,
        (const int*) molinkDevPtr(meta) + 2 * numLists, (int*) molinkDevPtr(counts), numViews);
    checkRt(cudaGetLastError(), "launch");
    checkRt(cudaMemcpyAsync(shared->pinned, molinkDevPtr(rawCounts), numLists * sizeof(unsigned int), cudaMemcpyDeviceToHost,
                            stream), "download counts");
    checkRt(cudaEventRecord(shared->event, stream), "cudaEventRecord");
    shared->pending = true;
}

void* MolinkNeighborPairs::pairsPointer() {
    return molinkDevPtr(pairs);
}

size_t MolinkNeighborPairs::pairsBytes() const {
    return pairs.getSize() * 2 * sizeof(int);
}

void* MolinkNeighborPairs::countsPointer(int module) {
    return (int*) molinkDevPtr(counts) + 2 * (size_t) viewOffset[module];
}

size_t MolinkNeighborPairs::countsBytes(int module) const {
    return 2 * (size_t) (viewOffset[module + 1] - viewOffset[module]) * sizeof(int);
}
