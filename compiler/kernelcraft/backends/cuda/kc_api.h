/* KERNELCRAFT V0 CUDA 后端 C ABI(批次 3)。
 *
 * - 全部 double(V0 执行轨道 float64,02 §5.1);坐标/速度/力为 [N,3] 行主序。
 * - 单 stream(默认流),每个函数只发射 kernel、不同步(01 §3);同步与
 *   设备侧守卫检查统一在 kc_sync()。
 * - 返回码:KC_OK=0;其余见枚举。KC_ERR_ALIAS 由宿主包装器在发射前判定
 *   (输入/输出地址区间重叠,R-05 的运行时对应物);KC_ERR_INDEX 由 kernel
 *   在设备侧置位、kc_sync() 返回(越界守卫,04 §1 运行时守卫)。
 * - 力类算子:力 atomic_add 进 forces(调用方先 kc_force_zero),逐项能量写
 *   e_scratch,再以固定顺序归约到 e_partial[1](split_reduce,SS-5,能量
 *   run_to_run 确定)。
 * - box 为设备指针 double[6] = {ax, by, cz, bx, cx, cy}(nm;ABI 14 起,OpenMM 约化三斜盒,正交盒后三项为 0;
 *   Python 侧用 binding_table.pack_box 生成);传 NULL = 无 PBC。ABI 13 及以前是 double[3] 正交盒边长。
 */
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { KC_OK = 0, KC_ERR_CUDA = 1, KC_ERR_ARG = 2, KC_ERR_ALIAS = 3, KC_ERR_INDEX = 4 };

int kc_abi_version(void);
int kc_compiled_arch(void);                 /* 本 .so 编译目标架构,如 75 */
int kc_device_cc(int* major, int* minor);
const char* kc_last_error(void);

int kc_malloc(void** p, size_t bytes);
int kc_free(void* p);
int kc_mem_info(size_t* free_b, size_t* total_b);   /* cudaMemGetInfo(V1-5,ABI 9) */
int kc_memset0(void* p, size_t bytes);
int kc_h2d(void* dst, const void* src, size_t bytes);
int kc_d2h(void* dst, const void* src, size_t bytes);
int kc_sync(void);

/* 固定顺序单 block 归约:out[0] = Σ a[i](run_to_run 确定) */
int kc_reduce_sum(const double* a, long n, double* out);

int kc_force_zero(double* forces, int n);

int kc_harmonic_bond(const double* x, const double* box, const int* bonds, int nb,
                     int n, double k, double r0,
                     double* forces, double* e_scratch /*[nb]*/, double* e_partial);

/* excl_ptr[n+1] / excl_idx:1-2 排除的 CSR,每行升序 */
int kc_lj_cutoff(const double* x, const double* box, const int* excl_ptr,
                 const int* excl_idx, int n, double epsilon, double sigma,
                 double cutoff, double* forces, double* e_scratch /*[n]*/,
                 double* e_partial);

int kc_cv_distance_bias(const double* x, const double* box, int n, int i, int j,
                        double k, double d0, double* forces, double* e_partial,
                        double* cv_value);

/* M-D 第二段(ABI 12):atoms4 = 设备端 int[4];func 0 = φ 本身(周期偏置),1 = c·cos(n(φ−x0)),2 = c·sin(n(φ−x0));
 * U = ½·kappa·d²,d = wrap(φ − at)(func 0)或 s − at。A = c·cos(n·x0)、B = c·sin(n·x0) 由主机预算
 * (kernel 不调用双精度 cos / sin;func 0 时 A、B 不用)。 */
int kc_cv_torsion_bias(const double* x, const double* box, int n, const int* atoms4, int func,
                       int nper, double kappa, double at, double A, double B, double* forces,
                       double* e_partial, double* cv_value);

int kc_cv_contact_bias(const double* x, const double* box, const int* group_a,
                       int na, const int* group_b, int nb, int n, double r0, int p,
                       double k, double c0, double* forces,
                       double* s_scratch /*[na*nb]*/, double* cv_value,
                       double* e_partial);

int kc_rmsd_observer(const double* x, const int* group, int m, int n,
                     const double* ref /*[m,3]*/, double* rmsd);

/* Velocity Verlet 三段(05 §3;无独立 vv_f):inv_mass[N],dt ps */
int kc_vv_v_half(const double* v, const double* f, const double* inv_mass, int n,
                 double dt, double* v_half);
int kc_vv_x(const double* x, const double* v_half, int n, double dt, double* x_new);
int kc_vv_v_half2(const double* v_half, const double* f_new, const double* inv_mass,
                  int n, double dt, double* v_new);

/* 动能观测(2026-11-13 加进 IR):out[0] = ½ Σ m_i |v_i|²(kJ/mol),scratch[N] */
int kc_kinetic_energy(const double* v, const double* mass, int n, double* scratch,
                      double* out);

/* ---------------------------------------------------------------- V1-1 模板实例化(ABI 6)
 * 描述符布局见 kernels/templates.cuh。parts / cvs 是按算子序号索引的 double 数组
 * (描述符里给出各算子写到哪个下标)。未在 kc_tpl_instantiations() 清单内的组合由 Python
 * lowering 回退到上面的 unfused kernel。 */
const char* kc_tpl_instantiations(void);
int kc_tpl_distance_batch(const double* x, const double* box, int n, const int* ints,
                          const double* dbls, int nop, double* forces, double* parts,
                          double* cvs);
int kc_tpl_torsion_batch(const double* x, const double* box, int n, const int* ints,
                         const double* dbls, int nop, double* forces, double* parts, double* cvs);
/* ABI 13:torsion 共享(一个唯一二面角一个线程;ints 布局见 templates.cuh TSH_GI) */
int kc_tpl_torsion_shared(const double* x, const double* box, int n, const int* ints,
                          const double* dbls, int nop, int ng, double* forces, double* parts,
                          double* cvs);
int kc_tpl_contact_batch(const double* x, const double* box, int n, const int* gidx,
                         const int* ints, const double* dbls, int nop, long max_np,
                         double* forces, double* s, double* parts, double* cvs);
int kc_tpl_kick(const double* v, const double* f, const double* inv_m, int n, double dt,
                double* v_half);
int kc_tpl_drift(const double* x, const double* v_half, int n, double dt, double* x_new);
int kc_tpl_kick_drift(const double* v, const double* f, const double* inv_m, const double* x,
                      int n, double dt, double* v_half, double* x_new);
/* V1-6(ABI 10):contact 单 block 融合(每算子一个 block,s → block 归约 → 力,一个 kernel,无 s scratch) */
int kc_tpl_contact_block(const double* x, const double* box, int n, const int* gidx,
                         const int* ints, const double* dbls, int nop, double* forces,
                         double* parts, double* cvs);
/* cost model 输入:out[4] = 寄存器/线程、local(spill)字节/线程、静态 shared/block、每 SM 驻留 block 数
 * (block 256);out_sm[0] = SM 数。id 见 templates.cu。 */
int kc_kernel_info(int id, int* out, int* out_sm);
/* cost model 标定 microbenchmark:返回每次发射平均 GPU 墙钟 ms;kind / param 见 templates.cu */
int kc_microbench(int kind, long param, int reps, double* out_ms);

/* ---------------------------------------------------------------- 执行器(批次 4)
 * 一条发射记录;slots[] 为槽号(-1 = NULL),布局按 op:
 *   FORCE_ZERO     s0 forces                              i0 n
 *   HARMONIC_BOND  s0 x s1 box s2 bonds s3 forces s4 e_scratch s5 e_partial
 *                                                         i0 nb i1 n        d0 k d1 r0
 *   LJ_CUTOFF      s0 x s1 box s2 excl_ptr s3 excl_idx s4 forces s5 e_scratch s6 e_partial
 *                                                         i0 n              d0 eps d1 sig d2 rc
 *   CV_DISTANCE    s0 x s1 box s2 forces s3 e_partial s4 cv
 *                                                         i0 n i1 i i2 j    d0 k d1 d0
 *   CV_CONTACT     s0 x s1 box s2 ga s3 gb s4 forces s5 s_scratch s6 cv s7 e_partial
 *                                                         i0 na i1 nb i2 n i3 p  d0 r0 d1 k d2 c0
 *   RMSD           s0 x s1 group s2 ref s3 out            i0 m i1 n
 *   VV_V_HALF/2    s0 v s1 f s2 inv_mass s3 out           i0 n              d0 dt
 *   VV_X           s0 x s1 v_half s2 out                  i0 n              d0 dt
 *   ENERGY_REDUCE  s0 out s1 partials 连续块(k 个 double,算子表序)  i0 k(ABI 5 起不限个数)
 *   KINETIC_ENERGY s0 v s1 mass s2 scratch s3 out          i0 n
 *   --- V1-3 融合组(ABI 7;模板见 kernels/templates.cuh) ---
 *   TPL_DIST_BATCH    s0 x s1 box s2 ints s3 dbls s4 forces s5 parts 块 s6 cv 块   i0 n i1 nop
 *   TPL_CONTACT_BATCH s0 x s1 box s2 gidx s3 ints s4 dbls s5 forces s6 s_scratch
 *                     s7 parts 块 s8 cv 块                                        i0 n i1 nop i2 max_np
 *   TPL_KICK_DRIFT    s0 v s1 f s2 inv_mass s3 x s4 v_half s5 x_new              i0 n  d0 dt
 *   --- V1-6(ABI 10) ---
 *   TPL_CONTACT_BLOCK s0 x s1 box s2 gidx s3 ints s4 dbls s5 forces s6 parts 块 s7 cv 块   i0 n i1 nop
 *   --- M-D 第二段(ABI 12) ---
 *   CV_TORSION        s0 x s1 box s2 atoms[4] s3 forces s4 e_partial s5 cv        i0 n i1 func i2 nper
 *                                                                                 d0 kappa d1 at d2 A d3 B
 *   TPL_TORSION_BATCH s0 x s1 box s2 ints s3 dbls s4 forces s5 parts 块 s6 cv 块  i0 n i1 nop
 */
enum {
    KC_OP_FORCE_ZERO = 1, KC_OP_HARMONIC_BOND, KC_OP_LJ_CUTOFF, KC_OP_CV_DISTANCE,
    KC_OP_CV_CONTACT, KC_OP_RMSD, KC_OP_VV_V_HALF, KC_OP_VV_X, KC_OP_VV_V_HALF2,
    KC_OP_ENERGY_REDUCE, KC_OP_KINETIC_ENERGY,
    KC_OP_TPL_DIST_BATCH, KC_OP_TPL_CONTACT_BATCH, KC_OP_TPL_KICK_DRIFT,
    KC_OP_TPL_CONTACT_BLOCK,
    KC_OP_CV_TORSION, KC_OP_TPL_TORSION_BATCH,  /* 16、17:ABI 12 */
    KC_OP_TPL_TORSION_SHARED  /* 18:ABI 13(torsion CSE lowering) */
};

typedef struct {
    int op;
    int slots[12];
    int ints[4];
    double dbls[4];
} kc_launch;

/* 跑 nsteps 个 step:先 boot 表(初始力块)+ 同步;每 step 按 step 表全序发射、
 * 末尾 kc_sync();每 record_every 步把 rec_slots 各 1 个 double 拷进 rec_out 一行;
 * 然后按 swaps(槽号对)对换槽指针(epoch t → t+1)。结束时把最终槽映射写回 slots。
 * trace:launch_counts[nstep](每条发射次数)、slot_writes[nslots](每槽写事件数,
 * 含 boot)、sync_count;前 trace_steps 步记 timeline_ms[step][i][2](相对 step 起点
 * 的发射前/后事件时间,ms;执行层工件,06 §3.3)。step_wall_ms[nsteps](可 NULL):
 * 每步墙钟(首个发射前 → 同步返回,ms;批次 6 基准用)。
 * graph_mode(V1-4,ABI 8):0 = 普通发射(B1/B3);1 = CUDA Graph,每个槽对换相位各捕获并实例化
 * 一个 exec(重建路径);2 = CUDA Graph,单个 exec,相位切换时 cudaGraphExecUpdate(更新路径)。
 * graph 模式下每步仍 kc_sync()(D-4);不记逐 kernel timeline(timeline_ms 不写)。
 * graph_info[8](可 NULL):mode、相位数、每图节点数 min/max、捕获 ms、实例化 ms、update 次数、update ms。 */
int kc_exec_run(void** slots, int nslots, const kc_launch* boot, int nboot,
                const kc_launch* step, int nstep, const int* swaps, int nswap,
                int nsteps, int record_every, const int* rec_slots, int nrec,
                double* rec_out, long* launch_counts, long* slot_writes,
                int trace_steps, float* timeline_ms, long* sync_count,
                double* step_wall_ms, int graph_mode, double* graph_info);

/* ABI 11(M-D,docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §3.2):把发射表在 stream 上按序发射一遍——
 * 不循环、不对换槽、不同步 host(与单算子函数同一约定,本文件头)。供 abi.module 包装在 OpenMM 给的
 * stream 上执行"力区域计划"(lower() 的 boot 力块 + energy_reduce;runtime/force_region.py)。
 * stream 为 NULL = 默认流;返回后 kc_stream() 恢复调用前的值。槽号越界或某条发射出错即停,返回该错误码。 */
int kc_exec_forces(void* const* slots, int nslots, const kc_launch* launches, int nlaunch,
                   void* stream);

#ifdef __cplusplus
}
#endif
