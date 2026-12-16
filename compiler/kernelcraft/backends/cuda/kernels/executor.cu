// V0 执行器(03 批次 4;06 §2.7):按计划层 topo 全序逐个发射预编译 kernel,
// 单 stream、每 step 末一次显式同步 + 设备守卫检查;多 step 循环在 C++ 内,
// Python 只在开始前下发计划、结束后取回结果(A-5:Python 不进每-step 关键路径)。
//
// 计划 = 槽表(slot → 设备指针,一个 buffer 实例 name@epoch 一个槽;静态数据
// 也各占一槽)+ boot 发射表(step 0 前的初始力块,06 §2.7)+ step 发射表(topo 序)
// + 跨 step 推进的槽对换表(x@t ↔ x@t+1 等:epoch 推进 t → t+1)。
// 槽号 -1 = NULL(如无 PBC 时的 box)。各 op 的槽/整数/浮点参数布局见 kc_api.h。
#include <algorithm>
#include <chrono>
#include <vector>

#include "common.cuh"

namespace {

void* S(void* const* slots, int s) { return s < 0 ? nullptr : slots[s]; }
#define D(s) static_cast<double*>(S(sl, L.slots[s]))
#define CD(s) static_cast<const double*>(S(sl, L.slots[s]))
#define CI(s) static_cast<const int*>(S(sl, L.slots[s]))

// energy_reduce:设备端单线程按算子表序求和(SS-5 写的是"宿主端按表序";
// 放在设备端同样是固定顺序、run_to_run 确定,省掉每步一次 D2H)。
// ABI 5:各算子的 energy partial 是同一块连续内存里按算子表序排列的 k 个 double
// (runtime/executor.py 把 partial 实例的槽设为该块的偏移视图),不再限 10 个。
__global__ void k_energy_reduce(double* out, const double* parts, int k) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += parts[i];  // 算子表序,固定(SS-5)
        out[0] = s;
    }
}

// 写出槽(trace 写次数探针用;与 kc_api.h 布局一致)
int out_slots(const kc_launch& L, int* o) {
    switch (L.op) {
        case KC_OP_FORCE_ZERO: o[0] = L.slots[0]; return 1;
        case KC_OP_HARMONIC_BOND: o[0] = L.slots[3]; o[1] = L.slots[4]; o[2] = L.slots[5]; return 3;
        case KC_OP_LJ_CUTOFF: o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; return 3;
        case KC_OP_CV_DISTANCE: o[0] = L.slots[2]; o[1] = L.slots[3]; o[2] = L.slots[4]; return 3;
        case KC_OP_CV_CONTACT:
            o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; o[3] = L.slots[7]; return 4;
        case KC_OP_RMSD: o[0] = L.slots[3]; return 1;
        case KC_OP_VV_V_HALF:
        case KC_OP_VV_V_HALF2: o[0] = L.slots[3]; return 1;
        case KC_OP_VV_X: o[0] = L.slots[2]; return 1;
        case KC_OP_ENERGY_REDUCE: o[0] = L.slots[0]; return 1;
        case KC_OP_KINETIC_ENERGY: o[0] = L.slots[2]; o[1] = L.slots[3]; return 2;
        // 融合组:这里只记发射级写槽(forces 一次、parts/cv 父块);按成员展开到 IR 实例的
        // 写次数由 runtime/executor.py 依 IR 成员输出补齐(trace 对账仍逐实例)
        case KC_OP_TPL_DIST_BATCH: o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; return 3;
        case KC_OP_TPL_CONTACT_BATCH:
            o[0] = L.slots[5]; o[1] = L.slots[6]; o[2] = L.slots[7]; o[3] = L.slots[8]; return 4;
        case KC_OP_TPL_KICK_DRIFT: o[0] = L.slots[4]; o[1] = L.slots[5]; return 2;
        case KC_OP_CV_TORSION: o[0] = L.slots[3]; o[1] = L.slots[4]; o[2] = L.slots[5]; return 3;
        case KC_OP_TPL_TORSION_BATCH: o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; return 3;
        case KC_OP_TPL_TORSION_SHARED: o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; return 3;
        case KC_OP_TPL_CONTACT_BLOCK: o[0] = L.slots[5]; o[1] = L.slots[6]; o[2] = L.slots[7]; return 3;
        case KC_OP_CV_TORSION_TABLE: o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; return 3;
        case KC_OP_CV_TABLE: o[0] = L.slots[5]; o[1] = L.slots[6]; o[2] = L.slots[7]; o[3] = L.slots[8]; return 4;
        case KC_OP_CV_RMSD: o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; o[3] = L.slots[7]; return 4;
        case KC_OP_CV_BIAS: o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; o[3] = L.slots[7]; return 4;
        case KC_OP_TPL_CV_GROUP: o[0] = L.slots[4]; o[1] = L.slots[5]; o[2] = L.slots[6]; o[3] = L.slots[7]; return 4;
    }
    return 0;
}

int launch(const kc_launch& L, void* const* sl) {
    switch (L.op) {
        case KC_OP_FORCE_ZERO:
            return kc_force_zero(D(0), L.ints[0]);
        case KC_OP_HARMONIC_BOND:
            return kc_harmonic_bond(CD(0), CD(1), CI(2), L.ints[0], L.ints[1], L.dbls[0],
                                    L.dbls[1], D(3), D(4), D(5));
        case KC_OP_LJ_CUTOFF:
            return kc_lj_cutoff(CD(0), CD(1), CI(2), CI(3), L.ints[0], L.dbls[0], L.dbls[1],
                                L.dbls[2], D(4), D(5), D(6));
        case KC_OP_CV_DISTANCE:
            return kc_cv_distance_bias(CD(0), CD(1), L.ints[0], L.ints[1], L.ints[2],
                                       L.dbls[0], L.dbls[1], D(2), D(3), D(4));
        case KC_OP_CV_CONTACT:
            return kc_cv_contact_bias(CD(0), CD(1), CI(2), L.ints[0], CI(3), L.ints[1],
                                      L.ints[2], L.dbls[0], L.ints[3], L.dbls[1], L.dbls[2],
                                      D(4), D(5), D(6), D(7));
        case KC_OP_RMSD:
            return kc_rmsd_observer(CD(0), CI(1), L.ints[0], L.ints[1], CD(2), D(3));
        case KC_OP_VV_V_HALF:
            return kc_vv_v_half(CD(0), CD(1), CD(2), L.ints[0], L.dbls[0], D(3));
        case KC_OP_VV_X:
            return kc_vv_x(CD(0), CD(1), L.ints[0], L.dbls[0], D(2));
        case KC_OP_VV_V_HALF2:
            return kc_vv_v_half2(CD(0), CD(1), CD(2), L.ints[0], L.dbls[0], D(3));
        case KC_OP_ENERGY_REDUCE: {
            int k = L.ints[0];
            if (k < 0 || (k > 0 && !CD(1))) return kc_set_error(KC_ERR_ARG, "energy_reduce: 参数非法");
            k_energy_reduce<<<1, 1, 0, kc_stream()>>>(D(0), CD(1), k);
            return kc_launch_check("energy_reduce");
        }
        case KC_OP_KINETIC_ENERGY:
            return kc_kinetic_energy(CD(0), CD(1), L.ints[0], D(2), D(3));
        case KC_OP_TPL_DIST_BATCH:
            return kc_tpl_distance_batch(CD(0), CD(1), L.ints[0], CI(2), CD(3), L.ints[1],
                                         D(4), D(5), D(6));
        case KC_OP_TPL_CONTACT_BATCH:
            return kc_tpl_contact_batch(CD(0), CD(1), L.ints[0], CI(2), CI(3), CD(4),
                                        L.ints[1], (long)L.ints[2], D(5), D(6), D(7), D(8));
        case KC_OP_TPL_KICK_DRIFT:
            return kc_tpl_kick_drift(CD(0), CD(1), CD(2), CD(3), L.ints[0], L.dbls[0], D(4), D(5));
        case KC_OP_CV_TORSION:
            return kc_cv_torsion_bias(CD(0), CD(1), L.ints[0], CI(2), L.ints[1], L.ints[2],
                                      L.dbls[0], L.dbls[1], L.dbls[2], L.dbls[3], D(3), D(4), D(5));
        case KC_OP_TPL_TORSION_BATCH:
            return kc_tpl_torsion_batch(CD(0), CD(1), L.ints[0], CI(2), CD(3), L.ints[1], D(4), D(5), D(6));
        case KC_OP_TPL_TORSION_SHARED:  // ABI 13
            return kc_tpl_torsion_shared(CD(0), CD(1), L.ints[0], CI(2), CD(3), L.ints[1], L.ints[2],
                                         D(4), D(5), D(6));
        case KC_OP_TPL_CONTACT_BLOCK:
            return kc_tpl_contact_block(CD(0), CD(1), L.ints[0], CI(2), CI(3), CD(4), L.ints[1],
                                        D(5), D(6), D(7));
        case KC_OP_CV_TORSION_TABLE:  // ABI 15
            return kc_cv_torsion_table(CD(0), CD(1), L.ints[0], CI(2), L.ints[1], L.ints[2], L.ints[3], CD(3),
                                       D(4), D(5), D(6));
        case KC_OP_CV_TABLE:  // ABI 15
            return kc_cv_table(CD(0), CD(1), L.ints[0], CI(2), CD(3), L.ints[1], L.ints[2], L.ints[3], CD(4), D(5), D(6),
                               D(7), D(8));
        case KC_OP_CV_RMSD:  // ABI 15
            return kc_cv_rmsd_bias(CD(0), CD(1), L.ints[0], CI(2), L.ints[1], CD(3), L.ints[2], L.dbls[0], L.dbls[1],
                                   D(4), D(5), D(6), D(7));
        case KC_OP_CV_BIAS:  // ABI 15
            return kc_cv_bias(CD(0), CD(1), L.ints[0], CI(2), CD(3), L.ints[1], L.ints[2], L.dbls[0], L.dbls[1],
                              L.dbls[2], L.dbls[3], D(4), D(5), D(6), D(7));
        case KC_OP_TPL_CV_GROUP:  // ABI 16
            return kc_cv_group(CD(0), CD(1), L.ints[0], CI(2), CD(3), L.ints[1], L.ints[2], D(4), D(5), D(6), D(7),
                               CD(8), CD(9), CD(10), CD(11));
    }
    return kc_set_error(KC_ERR_ARG, "未知 op 码");
}

}  // namespace

// ---------------------------------------------------------------- V1-4 CUDA Graph(ABI 8)
// 一个 step 的发射表在给定槽映射下被 stream capture 成一张 graph(kernel 节点的指针参数按值固化)。
// 每步末的槽对换(epoch t → t+1)会改变映射,所以按对换置换的周期 P(V0/V1 的对换是 3 对
// 不相交槽,P = 2)为每个相位 p 各捕获一张:graph[p] = 第 p 个映射下的整步发射。
//   mode 1(重建路径):每个相位各实例化一个 exec,第 s 步 launch exec[s % P];
//   mode 2(更新路径):只实例化一个 exec,相位变化时 cudaGraphExecUpdate 换成 graph[p] 的参数
//                    (拓扑相同、只有节点参数不同,属"节点参数更新",RFC §5.2;拓扑不同则报错)。
// D-4 不变:每步 graph launch 之后仍是 kc_sync()(同步 + 设备守卫检查)。host 侧的参数/别名
// 检查只在捕获时执行一次;每个相位的指针在捕获时都过了检查,replay 不再改变它们。
// graph_info[8](可 NULL):0 mode,1 相位数 P,2 每图 kernel 节点数(最小),3 同(最大),
// 4 捕获总 ms,5 实例化总 ms,6 update 次数,7 update 总 ms。
namespace {

struct GraphSet {
    cudaStream_t st = nullptr;
    std::vector<cudaGraph_t> g;
    std::vector<cudaGraphExec_t> x;
    ~GraphSet() {
        for (auto e : x) if (e) cudaGraphExecDestroy(e);
        for (auto h : g) if (h) cudaGraphDestroy(h);
        if (st) cudaStreamDestroy(st);
        kc_set_stream(0);
    }
};

int graph_err(cudaError_t e, const char* where) {
    kc_set_stream(0);
    return kc_set_cuda_error(e, where);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
}

// 捕获一个相位:在 map 槽映射下把 step 表整表发射进 gs.st
int capture_phase(GraphSet& gs, const kc_launch* step, int nstep, void* const* map,
                  cudaGraph_t* out) {
    kc_set_stream(gs.st);
    cudaError_t e = cudaStreamBeginCapture(gs.st, cudaStreamCaptureModeGlobal);
    if (e) return graph_err(e, "cudaStreamBeginCapture");
    for (int i = 0; i < nstep; ++i) {
        int rc = launch(step[i], map);
        if (rc) {  // 结束捕获、丢弃半成品,保留 launcher 的错误信息
            cudaGraph_t junk = nullptr;
            cudaStreamEndCapture(gs.st, &junk);
            if (junk) cudaGraphDestroy(junk);
            cudaGetLastError();
            kc_set_stream(0);
            return rc;
        }
    }
    e = cudaStreamEndCapture(gs.st, out);
    kc_set_stream(0);
    if (e) return kc_set_cuda_error(e, "cudaStreamEndCapture(发射表含不可捕获调用?)");
    return KC_OK;
}

}  // namespace

extern "C" int kc_exec_run(void** slots, int nslots, const kc_launch* boot, int nboot,
                           const kc_launch* step, int nstep, const int* swaps, int nswap,
                           int nsteps, int record_every, const int* rec_slots, int nrec,
                           double* rec_out, long* launch_counts, long* slot_writes,
                           int trace_steps, float* timeline_ms, long* sync_count,
                           double* step_wall_ms, int graph_mode, double* graph_info) {
    if (!slots || nslots <= 0 || !step || nstep <= 0 || nsteps < 0 || record_every <= 0 ||
        (nrec > 0 && (!rec_slots || !rec_out)) || !launch_counts || !slot_writes || !sync_count ||
        graph_mode < 0 || graph_mode > 2)
        return kc_set_error(KC_ERR_ARG, "exec_run: 参数非法");
    std::vector<void*> sl(slots, slots + nslots);
    int o[8];
    if (graph_info)
        for (int q = 0; q < 8; ++q) graph_info[q] = 0.0;

    auto count_writes = [&](const kc_launch& L) {
        int k = out_slots(L, o);
        for (int q = 0; q < k; ++q)
            if (o[q] >= 0 && o[q] < nslots) ++slot_writes[o[q]];
    };
    auto apply_swaps = [&](std::vector<void*>& m) {
        for (int w = 0; w < nswap; ++w) std::swap(m[swaps[2 * w]], m[swaps[2 * w + 1]]);
    };

    // boot:初始力块(zero + 力类算子落位到 @t),供 step 0 的 vv_v_half 读 forces@t
    for (int i = 0; i < nboot; ++i) {
        int rc = launch(boot[i], sl.data());
        if (rc) return rc;
        count_writes(boot[i]);
    }
    int rc = kc_sync();  // 同时保证守卫标志已分配(捕获期间不得 cudaMalloc/cudaMemset)
    if (rc) return rc;
    ++*sync_count;

    GraphSet gs;
    int P = 1, cur = 0;
    long n_update = 0;
    double t_update = 0.0;
    if (graph_mode && nsteps > 0) {
        // 对换置换的周期:映射回到起点所需步数(上限 8,超过即视为计划异常)
        std::vector<void*> m = sl;
        for (P = 1; P <= 8; ++P) {
            apply_swaps(m);
            if (m == sl) break;
        }
        if (P > 8) return kc_set_error(KC_ERR_ARG, "exec_run: 槽对换置换周期 > 8,不支持 graph");
        cudaError_t e = cudaStreamCreateWithFlags(&gs.st, cudaStreamNonBlocking);
        if (e) return graph_err(e, "cudaStreamCreate");
        gs.g.assign(P, nullptr);
        double t_cap = 0.0, t_inst = 0.0;
        size_t nmin = ~size_t(0), nmax = 0;
        m = sl;
        for (int p = 0; p < P; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            rc = capture_phase(gs, step, nstep, m.data(), &gs.g[p]);
            if (rc) return rc;
            t_cap += ms_since(t0);
            size_t nn = 0;
            e = cudaGraphGetNodes(gs.g[p], nullptr, &nn);
            if (e) return graph_err(e, "cudaGraphGetNodes");
            nmin = std::min(nmin, nn);
            nmax = std::max(nmax, nn);
            apply_swaps(m);
        }
        const int nexec = graph_mode == 1 ? P : 1;
        gs.x.assign(nexec, nullptr);
        for (int p = 0; p < nexec; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            e = cudaGraphInstantiate(&gs.x[p], gs.g[p], 0);
            if (e) return graph_err(e, "cudaGraphInstantiate");
            t_inst += ms_since(t0);
        }
        if (graph_info) {
            graph_info[0] = graph_mode;
            graph_info[1] = P;
            graph_info[2] = (double)nmin;
            graph_info[3] = (double)nmax;
            graph_info[4] = t_cap;
            graph_info[5] = t_inst;
        }
    }

    std::vector<cudaEvent_t> ev;
    if (!graph_mode && trace_steps > 0 && timeline_ms) {  // graph 模式无逐 kernel timeline
        ev.resize(2 * nstep + 1);
        for (auto& e : ev) cudaEventCreate(&e);
    }

    long rec_row = 0;
    for (int s = 0; s < nsteps; ++s) {
        const bool traced = !ev.empty() && s < trace_steps;
        const auto w0 = std::chrono::steady_clock::now();
        if (graph_mode) {
            const int p = s % P;
            cudaError_t e;
            if (graph_mode == 1) {
                e = cudaGraphLaunch(gs.x[p], gs.st);
            } else {
                if (p != cur) {
                    auto t0 = std::chrono::steady_clock::now();
                    cudaGraphExecUpdateResultInfo info;
                    e = cudaGraphExecUpdate(gs.x[0], gs.g[p], &info);
                    if (e || info.result != cudaGraphExecUpdateSuccess) {
                        cudaGetLastError();
                        return kc_set_error(KC_ERR_CUDA,
                                            "cudaGraphExecUpdate 失败(相位间拓扑不同?)");
                    }
                    t_update += ms_since(t0);
                    ++n_update;
                    cur = p;
                }
                e = cudaGraphLaunch(gs.x[0], gs.st);
            }
            if (e) return graph_err(e, "cudaGraphLaunch");
            for (int i = 0; i < nstep; ++i) {  // 一次 replay = 整表每条发射各一次
                ++launch_counts[i];
                count_writes(step[i]);
            }
        } else {
            if (traced) cudaEventRecord(ev[0]);
            for (int i = 0; i < nstep; ++i) {
                if (traced) cudaEventRecord(ev[1 + 2 * i]);
                rc = launch(step[i], sl.data());
                if (rc) return rc;
                if (traced) cudaEventRecord(ev[2 + 2 * i]);
                ++launch_counts[i];
                count_writes(step[i]);
            }
        }
        rc = kc_sync();  // 每 step 一条显式同步边界(01 §3;D-4),graph 模式同样
        if (rc) return rc;
        ++*sync_count;
        if (step_wall_ms)  // 墙钟:首个发射(或 graph launch)前 → 同步返回(含守卫检查)
            step_wall_ms[s] = ms_since(w0);
        if (traced) {
            for (int i = 0; i < nstep; ++i) {
                float a = 0.f, b = 0.f;
                cudaEventElapsedTime(&a, ev[0], ev[1 + 2 * i]);
                cudaEventElapsedTime(&b, ev[0], ev[2 + 2 * i]);
                timeline_ms[((long)s * nstep + i) * 2] = a;
                timeline_ms[((long)s * nstep + i) * 2 + 1] = b;
            }
        }
        if (nrec > 0 && (s + 1) % record_every == 0) {  // 观测批量拷回
            for (int r = 0; r < nrec; ++r) {
                rc = kc_d2h(&rec_out[rec_row * nrec + r], sl[rec_slots[r]], sizeof(double));
                if (rc) return rc;
            }
            ++rec_row;
        }
        apply_swaps(sl);  // epoch 推进 t → t+1(graph 模式下 host 映射同步推进,供 record/末态)
    }
    for (auto& e : ev) cudaEventDestroy(e);
    if (graph_info) {
        graph_info[6] = (double)n_update;
        graph_info[7] = t_update;
    }
    for (int i = 0; i < nslots; ++i) slots[i] = sl[i];  // 回写最终槽映射(取末态用)
    return KC_OK;
}

// ---------------------------------------------------------------- ABI 11:力区域计划(M-D)
// 发射表按序在给定 stream 上发射一遍;不循环、不对换槽、不同步(kc_api.h)。
extern "C" int kc_exec_forces(void* const* slots, int nslots, const kc_launch* launches, int nlaunch,
                              void* stream) {
    if (nslots < 0 || nlaunch < 0 || (nlaunch > 0 && !launches) || (nslots > 0 && !slots))
        return kc_set_error(KC_ERR_ARG, "kc_exec_forces: 参数非法");
    const cudaStream_t saved = kc_stream();
    kc_set_stream(static_cast<cudaStream_t>(stream));
    int rc = KC_OK;
    for (int i = 0; i < nlaunch && rc == KC_OK; ++i) {
        for (int k = 0; k < 12; ++k)
            if (launches[i].slots[k] >= nslots) {
                rc = kc_set_error(KC_ERR_ARG, "kc_exec_forces: 槽号越界");
                break;
            }
        if (rc == KC_OK)
            rc = launch(launches[i], slots);
    }
    kc_set_stream(saved);
    return rc;
}

// 2026-12-16:op 码在本构建的范围内(kc_api.h 的 enum 连续,最后一个是 KC_OP_CV_BIAS)。
extern "C" int kc_op_supported(int op) { return op >= KC_OP_FORCE_ZERO && op <= KC_OP_TPL_CV_GROUP ? 1 : 0; }  // ABI 16:到 cv_group
