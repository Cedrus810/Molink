#ifndef OPENMM_MOLINK_NEIGHBORPAIRSCUDA_H_
#define OPENMM_MOLINK_NEIGHBORPAIRSCUDA_H_

/* "abi.module" 的邻居表(docs/NEIGHBOR_LIST_DESIGN.md): 每次力评估从 OpenMM 自己的 nonbonded 邻居表里挑出声明的组之间的对,
 * 换成 system 序, 写进两个标准缓冲区交给 C ABI 模块:
 *   neighbor_pairs   device int32[2·C]   所有表的对首尾相接, 每对 (i, j), system 序, A 组在前
 *   neighbor_counts  device int32[2·L]   第 l 张表: (在 neighbor_pairs 里的起点(以对计), 本次的对数)
 * 对表是超集(OpenMM 表含 padding), 模块自己按 d_max 查距离。
 *
 * 读的是 OpenMM 36a30cb 的 CudaNonbondedUtilities 内部数组(设计稿 §1.2): exclusionTiles(静态, 含对角块)、
 * interactingTiles / interactingAtoms(主表, 只存一半)、singlePairs; 原子号是 context 内部行序, 用 atomIndex 换成 system 序。
 * 每次都转换, 不靠 OpenMM 的重建标志缓存(标志在每次 prepareInteractions 开头清 0, 单独算某些 force group 时会漏掉重建)。
 *
 * 保证表总是新的: initialize 时给 MOLINKForce 所在的 force group 注册一个源码为空的 nonbonded interaction(cutoff 同
 * NonbondedForce), 这样单独算这一组时 OpenMM 也会准备邻居表(必须在 NonbondedUtilities::initialize 之前, 即 force 的 kernel
 * 初始化里调用)。
 *
 * 溢出: 计数不越界写; 计数异步下载到 pinned 内存, 由注册的 ForcePostComputation 在 finishComputation 里检查(OpenMM 自己的
 * 邻居表也在同一处同步一次), 超了就记下新容量并 setForcesValid(false), OpenMM 整次重算, 下一次 build 先扩容。
 *
 * 多个模块(docs/MULTI_MODULE_FORCE_DESIGN.md §3.4): 收集全部模块声明的表, 组(作为集合)相同的只转换一次; neighbor_pairs 整个
 * Force 一块, neighbor_counts 每个模块一段视图(模块 m 的第 l 张表 -> 去重后的那张), 由 finalize kernel 一并写出。
 * 转换只按组标记挑对, 不用 d_max(d_max 只在初始化时与 cutoff 比较), 所以合并后的对与分开时完全相同。
 *
 * 全部在 OpenMM context 为当前 context 时调用(AbiToolSCuda 的 initialize / launch / 析构都是)。
 */

#include "MOLINKForce.h"
#include "openmm/System.h"
#include "openmm/cuda/CudaArray.h"
#include "openmm/cuda/CudaContext.h"
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>

namespace OpenMM {

class MolinkNeighborPairs {
public:
    MolinkNeighborPairs() = default;
    ~MolinkNeighborPairs();
    // 检查 System(有用 cutoff 的 NonbondedForce, d_max <= cutoff)、注册空 interaction、分配组标记与 pinned 计数。
    void initialize(CudaContext& cu, const MOLINKForce& force, const System& system);
    bool active() const {
        return numLists > 0;
    }
    // 在 stream 上排队一次转换(必要时先扩容)。
    void build(CudaContext& cu, cudaStream_t stream);
    void* pairsPointer();
    size_t pairsBytes() const;
    // 模块 module 的 neighbor_counts 视图: 2·(该模块的表数) 个 int。
    void* countsPointer(int module = 0);
    size_t countsBytes(int module = 0) const;

    struct Shared;  // 与 post computation 共享的状态(post computation 归 OpenMM context 所有、活得更久)

private:
    void allocatePairs(CudaContext& cu);

    int numLists = 0;            // 去重后的表数(实际转换的)
    int numViews = 0;            // 全部模块声明的表数
    std::vector<int> viewOffset; // 每个模块的第一张表在视图里的下标(以表计), 末尾多一个 = numViews
    int numAtoms = 0;
    std::vector<int> capacity;   // 每张表的容量(对数)
    std::vector<int> offset;     // 每张表在 pairs 里的起点(对数)
    std::vector<int> hasGroupB;  // 每张表: 1 = A×B, 0 = A 组内部
    CudaArray memberFlags;       // int8[L·N]: bit0 在 A 组, bit1 在 B 组(system 序)
    CudaArray rowFlags;          // uint8[L·numBlocks·32]: 按内部行序的组标记, 每次 build 重算(重排后自动正确)
    CudaArray pairs;             // int2[Σ capacity]
    CudaArray counts;            // int[2V]: 每个视图 (offset, min(raw, capacity)) of 它对应的表
    CudaArray rawCounts;         // unsigned int[L]: 原子加计数(可超过容量)
    CudaArray meta;              // int[2L + V]: offset[L]、capacity[L]、视图 -> 表[V], 只在初始化与扩容时上传
    std::vector<int> viewToList; // 视图 -> 去重后的表
    std::shared_ptr<Shared> shared;
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_NEIGHBORPAIRSCUDA_H_*/
