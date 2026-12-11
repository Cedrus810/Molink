/*
 * kc_molink_module.cu — 把 KERNELCRAFT 的"力区域计划"包成 MOLINK C ABI 模块(abi.module)
 * (M-D 第一段第 2 步;docs/KERNELCRAFT_OPENMM_SEAM_DESIGN.md §3.2)。
 *
 * 实例配置(create JSON 的 "config"):{"plan_file": "<runtime/force_region.write_module_plan 写的文本计划>"}
 * create JSON 里核对:n_atoms、periodic 与计划一致;计划里每个全局参数名都在 "globals" 里(按名字找下标)。
 * 绑定(标准缓冲区表,docs/ABI_MODULE_LOADER_DESIGN.md §2.3):
 *   positions  读  device float[3N]   system 序,未折回
 *   forces     写  device float[3N]   写满全部 3N
 *   energy     写  device double[1]
 *   globals    读  host   double[G]   有全局参数绑定时必需
 *   box        读  host   double[9]   周期体系必需;OpenMM 约化三斜盒(2026-12-09 起;a_y、a_z、b_z 必须为 0)
 * enqueue(全程不同步 host):
 *   1. 全局参数变了:单算子的参数直接改宿主侧发射记录;融合组静态表里的参数用一个按值写入的小 kernel 改
 *   2. 坐标 float -> double,同一个 kernel 顺带把盒子(按值)写进设备 box[6] = {ax,by,cz,bx,cx,cy}(KERNELCRAFT ABI 14)
 *   3. kc_exec_forces(ABI 11):力块(自己清零 double 力)+ energy_reduce
 *   4. double 力 -> float(写满 3N);能量 D2D 拷进 energy
 *   5. 记一个 event(2026-12-09)。KERNELCRAFT 守卫标志(kernel 遇到越界索引等失败输入时置位)放在映射的 pinned
 *      主机内存里,kernel 直接写、host 直接读,正常路径没有拷贝。之后的 enqueue 开头看到非 0 就报 MOLINK_ERR_DEVICE,
 *      此后每次都报(标志不清零;不同步 host,所以出错那一步与之后一两步可能已被积分);
 *      runtime 在提交输出 / checkpoint 前调用导出函数 molink_kc_check_device_error(同步 event 再看),
 *      防止这些步被提交为有效结果(docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 3 条)。
 * 精度:输入 float 坐标,KERNELCRAFT 内部 fp64,输出 float 力。
 * create 失败的原因经可选符号 molink_module_create_error() 给出(§2.5)。
 */
#include "molink/abi.h"
#include "../backends/cuda/kc_api.h"

#include <cuda_runtime.h>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

void kc_set_stream(cudaStream_t s);  // kernels/common.cuh(C++ 链接,不在 extern "C" ABI 里)
cudaStream_t kc_stream();
int* kc_err_host_mapped();  // KERNELCRAFT 守卫标志放映射的 pinned 主机内存(kernels/kc_runtime.cu;kernel 源码直接编进本模块)

namespace {

thread_local std::string g_create_error;

struct SlotDesc {
    std::string role;
    size_t nbytes = 0;
    int parent = -1;
    size_t offset = 0;
    std::string dtype;
    std::vector<double> f64;
    std::vector<int> i32;
};

struct Param {
    bool launch = true;  // true: 改 launches[where].dbls[index];false: 改槽 where 的第 index 个 double
    int where = 0, index = 0, global = 0;
};

struct View {
    void* ptr = nullptr;
    size_t nbytes = 0;
    bool seen = false;
};

}  // namespace

struct molink_module {
    int n = 0;
    bool pbc = false;
    int rPos = -1, rForces = -1, rEnergy = -1, rBox = -1;
    std::vector<SlotDesc> slots;
    std::vector<void*> ptr;       // 设备指针(视图 = 父指针 + 偏移)
    std::vector<void*> owned;
    std::vector<kc_launch> launches;
    std::vector<std::string> planGlobals;
    std::vector<int> globalIndex;  // 计划的第 g 个全局参数 -> create JSON globals 里的下标
    std::vector<Param> params;
    std::vector<double> lastValue;  // 每个 Param 上次写进去的值
    std::string json;
    std::string lastError;
    std::vector<std::string> explain;  // 计划末尾可选的 explain 段(D5:后端选择与自跑 benchmark 的说明),create 时打印
    View pos, forces, energy, globals, box;
    void* boxBuf = nullptr;       // 计划里的 box 槽不足 48 字节(ABI 13 及以前写的计划)时另配的 double[6]
    int* hErr = nullptr;          // 守卫标志(映射的 pinned 主机内存,进程里一份,kernel 直接写)
    cudaEvent_t evErr = nullptr;  // 每次 enqueue 记在力块之后
    long enqueues = 0;
};

namespace {

// ---- create JSON 的最小解析(只取本模块需要的几个键;runtime 生成的 JSON 格式固定)
size_t findKey(const std::string& s, const std::string& key) {
    const std::string q = "\"" + key + "\"";
    size_t p = s.find(q);
    if (p == std::string::npos) return p;
    p = s.find(':', p + q.size());
    return p == std::string::npos ? p : p + 1;
}

bool readInt(const std::string& s, const std::string& key, long& out) {
    size_t p = findKey(s, key);
    if (p == std::string::npos) return false;
    out = std::strtol(s.c_str() + p, nullptr, 10);
    return true;
}

bool readBool(const std::string& s, const std::string& key, bool& out) {
    size_t p = findKey(s, key);
    if (p == std::string::npos) return false;
    while (p < s.size() && std::isspace((unsigned char) s[p])) ++p;
    out = s.compare(p, 4, "true") == 0;
    return true;
}

bool readString(const std::string& s, size_t p, std::string& out, size_t* end = nullptr) {
    while (p < s.size() && s[p] != '"') ++p;
    if (p >= s.size()) return false;
    std::string v;
    for (++p; p < s.size() && s[p] != '"'; ++p) {
        if (s[p] == '\\' && p + 1 < s.size()) ++p;
        v += s[p];
    }
    if (p >= s.size()) return false;
    out = v;
    if (end) *end = p + 1;
    return true;
}

bool readStringList(const std::string& s, const std::string& key, std::vector<std::string>& out) {
    size_t p = findKey(s, key);
    if (p == std::string::npos) return false;
    p = s.find('[', p);
    size_t close = s.find(']', p);
    if (p == std::string::npos || close == std::string::npos) return false;
    out.clear();
    size_t q = p + 1;
    while (true) {
        size_t next = s.find('"', q);
        if (next == std::string::npos || next > close) break;
        std::string v;
        size_t end;
        if (!readString(s, next, v, &end)) return false;
        out.push_back(v);
        q = end;
    }
    return true;
}

molink_status fail(molink_status code, const std::string& why) {
    g_create_error = why;
    return code;
}

// ---- 文本计划(runtime/force_region.write_module_plan)
bool readPlan(const std::string& path, molink_module& m, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot open plan_file " + path;
        return false;
    }
    std::string tag;
    int ver = 0;
    in >> tag >> ver;
    if (tag != "KCREGION" || ver != 1) {
        err = "plan_file is not a KCREGION 1 plan";
        return false;
    }
    int pbc = 0;
    in >> tag >> m.n >> tag >> pbc;
    m.pbc = pbc != 0;
    in >> tag >> m.rPos >> m.rForces >> m.rEnergy >> m.rBox;
    int ns = 0;
    in >> tag >> ns;
    if (!in || ns <= 0) {
        err = "plan_file: bad header";
        return false;
    }
    m.slots.resize(ns);
    for (SlotDesc& d : m.slots) {
        long count = 0;
        in >> d.role >> d.nbytes >> d.parent >> d.offset >> d.dtype >> count;
        if (d.dtype == "f64") {
            d.f64.resize(count);
            for (double& v : d.f64) in >> v;
        }
        else if (d.dtype == "i32") {
            d.i32.resize(count);
            for (int& v : d.i32) in >> v;
        }
    }
    int nl = 0;
    in >> tag >> nl;
    m.launches.resize(nl);
    for (kc_launch& L : m.launches) {
        in >> L.op;
        for (int& v : L.slots) in >> v;
        for (int& v : L.ints) in >> v;
        for (double& v : L.dbls) in >> v;
    }
    int ng = 0;
    in >> tag >> ng;
    m.planGlobals.resize(ng);
    for (std::string& g : m.planGlobals) in >> g;
    int np = 0;
    in >> tag >> np;
    m.params.resize(np);
    for (Param& p : m.params) {
        std::string kind;
        in >> kind >> p.where >> p.index >> p.global;
        p.launch = kind == "launch";
    }
    if (!in) {
        err = "plan_file: truncated or malformed";
        return false;
    }
    // 可选:explain <K> 后跟 K 行说明(M-D 第二段 D5)。旧计划没有这一段;旧模块读到 params 就停,不受影响。
    std::string etag;
    if (in >> etag && etag == "explain") {
        int ne = 0;
        in >> ne;
        std::string line;
        std::getline(in, line);
        for (int k = 0; k < ne && std::getline(in, line); ++k) m.explain.push_back(line);
    }
    for (const Param& p : m.params) {
        if (p.global < 0 || p.global >= ng || p.index < 0 ||
            (p.launch ? (p.where < 0 || p.where >= nl || p.index >= 4)
                      : (p.where < 0 || p.where >= ns || m.slots[p.where].dtype != "f64" ||
                         p.index >= (int) m.slots[p.where].f64.size()))) {
            err = "plan_file: parameter binding out of range";
            return false;
        }
    }
    return true;
}

// ---- 本模块自己的小 kernel
struct Box6 {
    double v[6];  // {ax, by, cz, bx, cx, cy}
};

__global__ void toDouble(const float* __restrict__ xf, double* __restrict__ xd, int n3, double* box, Box6 b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n3) xd[i] = (double) xf[i];
    if (box != nullptr && i < 6) box[i] = b.v[i];
}

__global__ void toFloat(const double* __restrict__ fd, float* __restrict__ ff, int n3) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n3) ff[i] = (float) fd[i];
}

__global__ void setDouble(double* p, double v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) p[0] = v;
}

bool cudaOk(cudaError_t e, molink_module* m, const char* where) {
    if (e == cudaSuccess) return true;
    m->lastError = std::string(where) + ": " + cudaGetErrorString(e);
    return false;
}

// 本进程里活着的模块实例(molink_kc_check_device_error 用;2026-12-09)
std::mutex g_live_mu;
std::set<molink_module*> g_live;

std::string deviceErrorText(int code, long enqueues) {
    return "KERNELCRAFT device guard flag set (code " + std::to_string(code) +
           (code == KC_ERR_INDEX ? ", an operator read an atom/group index outside the System" : "") +
           ") within the last " + std::to_string(enqueues) +
           " force evaluations; forces and energies since then are wrong";
}

}  // namespace

extern "C" {

const char* molink_module_create_error(void) {
    return g_create_error.empty() ? nullptr : g_create_error.c_str();
}

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    g_create_error.clear();
    if (desc == nullptr || out == nullptr || desc->manifest_json == nullptr)
        return fail(MOLINK_ERR_INVALID_ARG, "null argument");
    if (desc->abi_version != MOLINK_ABI_VERSION)
        return fail(MOLINK_ERR_INVALID_ARG, "abi_version mismatch");
    molink_module* m = new molink_module();
    m->json.assign(desc->manifest_json, desc->manifest_len);
    long natoms = 0;
    bool periodic = false;
    std::vector<std::string> globals;
    const size_t pc = findKey(m->json, "config");
    const size_t pp = pc == std::string::npos ? pc : m->json.find("\"plan_file\"", pc);
    std::string planFile, err;
    if (!readInt(m->json, "n_atoms", natoms) || !readBool(m->json, "periodic", periodic) ||
        !readStringList(m->json, "globals", globals) || pp == std::string::npos ||
        !readString(m->json, m->json.find(':', pp) + 1, planFile)) {
        delete m;
        return fail(MOLINK_ERR_INVALID_ARG, "create JSON needs n_atoms, periodic, globals and config.plan_file");
    }
    if (!readPlan(planFile, *m, err)) {
        delete m;
        return fail(MOLINK_ERR_INVALID_ARG, err);
    }
    if (m->n != natoms) {
        delete m;
        return fail(MOLINK_ERR_INVALID_ARG, "plan has " + std::to_string(m->n) + " atoms, System has " +
                                                std::to_string(natoms));
    }
    if (m->pbc != periodic) {
        delete m;
        return fail(MOLINK_ERR_INVALID_ARG, std::string("plan pbc = ") + (m->pbc ? "true" : "false") +
                                                " but the System is " + (periodic ? "periodic" : "not periodic"));
    }
    for (const std::string& g : m->planGlobals) {
        int idx = -1;
        for (size_t k = 0; k < globals.size(); ++k)
            if (globals[k] == g) idx = (int) k;
        if (idx < 0) {
            delete m;
            return fail(MOLINK_ERR_INVALID_ARG, "plan binds global parameter '" + g +
                                                    "', which this Force does not declare (addGlobalParameter)");
        }
        m->globalIndex.push_back(idx);
    }
    // 设备内存(在当前 context 里:runtime 在 OpenMM context 为当前时调 create)
    m->ptr.assign(m->slots.size(), nullptr);
    for (size_t k = 0; k < m->slots.size(); ++k) {
        SlotDesc& d = m->slots[k];
        if (d.role == "view") continue;
        void* p = nullptr;
        if (cudaMalloc(&p, d.nbytes > 8 ? d.nbytes : 8) != cudaSuccess) {
            for (void* q : m->owned) cudaFree(q);
            delete m;
            return fail(MOLINK_ERR_OOM, "cudaMalloc failed for plan slot " + std::to_string(k));
        }
        m->owned.push_back(p);
        m->ptr[k] = p;
        cudaError_t e = cudaSuccess;
        if (d.dtype == "f64")
            e = cudaMemcpy(p, d.f64.data(), d.f64.size() * sizeof(double), cudaMemcpyHostToDevice);
        else if (d.dtype == "i32")
            e = cudaMemcpy(p, d.i32.data(), d.i32.size() * sizeof(int), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            for (void* q : m->owned) cudaFree(q);
            delete m;
            return fail(MOLINK_ERR_DEVICE, std::string("upload of plan slot failed: ") + cudaGetErrorString(e));
        }
    }
    for (size_t k = 0; k < m->slots.size(); ++k) {
        const SlotDesc& d = m->slots[k];
        if (d.role == "view") {
            if (d.parent < 0 || d.parent >= (int) m->slots.size() || m->ptr[d.parent] == nullptr) {
                for (void* q : m->owned) cudaFree(q);
                delete m;
                return fail(MOLINK_ERR_INVALID_ARG, "plan_file: bad view parent");
            }
            m->ptr[k] = static_cast<char*>(m->ptr[d.parent]) + d.offset;
        }
    }
    // 设备 box 是 double[6](KERNELCRAFT ABI 14)。ABI 13 及以前写的计划里 box 槽只有 24 字节(或是视图):
    // 另配一块 48 字节并让 box 槽指向它(box 槽只由本模块每步写、由 kernel 读),旧计划照常可用。
    if (m->pbc) {
        if (m->rBox < 0 || m->rBox >= (int) m->slots.size()) {
            for (void* q : m->owned) cudaFree(q);
            delete m;
            return fail(MOLINK_ERR_INVALID_ARG, "plan_file: periodic plan without a box slot");
        }
        const SlotDesc& d = m->slots[m->rBox];
        if (d.role == "view" || d.nbytes < 6 * sizeof(double)) {
            if (cudaMalloc(&m->boxBuf, 6 * sizeof(double)) != cudaSuccess ||
                cudaMemset(m->boxBuf, 0, 6 * sizeof(double)) != cudaSuccess) {
                for (void* q : m->owned) cudaFree(q);
                delete m;
                return fail(MOLINK_ERR_OOM, "cudaMalloc failed for the box buffer");
            }
            m->owned.push_back(m->boxBuf);
            m->ptr[m->rBox] = m->boxBuf;
        }
    }
    // 参数的"上次写入值" = 计划里的默认值(launch dbls 或静态表里的值)
    for (const Param& p : m->params)
        m->lastValue.push_back(p.launch ? m->launches[p.where].dbls[p.index] : m->slots[p.where].f64[p.index]);
    // 守卫标志放映射的 pinned 主机内存(2026-12-09):必须在任何 KERNELCRAFT 发射之前(第一次发射会按设备内存懒分配)
    m->hErr = kc_err_host_mapped();
    if (m->hErr == nullptr || cudaEventCreateWithFlags(&m->evErr, cudaEventDisableTiming) != cudaSuccess) {
        for (void* q : m->owned) cudaFree(q);
        delete m;
        return fail(MOLINK_ERR_DEVICE, "cannot allocate the KERNELCRAFT guard flag (mapped pinned int) or its event");
    }
    // 先跑一次清零(之后 enqueue 不再有分配)
    if (kc_force_zero(static_cast<double*>(m->ptr[m->rForces]), m->n) != 0 || cudaDeviceSynchronize() != cudaSuccess) {
        cudaEventDestroy(m->evErr);
        for (void* q : m->owned) cudaFree(q);
        delete m;
        return fail(MOLINK_ERR_DEVICE, std::string("first KERNELCRAFT launch failed: ") + kc_last_error());
    }
    {
        // 守卫标志是进程级的(本 .so 一份):没有别的活实例时清零,免得已销毁的、出过错的实例留下的标志让新实例报错。
        // 有别的活实例时不清(可能是它们还没报出的错);这时任何一个实例出错,所有实例都会报错(标志分不出是谁)。
        std::lock_guard<std::mutex> lk(g_live_mu);
        if (g_live.empty()) *static_cast<volatile int*>(m->hErr) = 0;
        g_live.insert(m);
    }
    for (const std::string& line : m->explain) std::fprintf(stderr, "[kernelcraft module] %s\n", line.c_str());
    if (!m->explain.empty()) std::fflush(stderr);
    *out = m;
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    if (m == nullptr) return MOLINK_ERR_INVALID_ARG;
    {
        std::lock_guard<std::mutex> lk(g_live_mu);
        g_live.erase(m);
    }
    if (m->evErr) cudaEventSynchronize(m->evErr), cudaEventDestroy(m->evErr);
    for (void* p : m->owned) cudaFree(p);  // 守卫标志是进程级的,不释放
    delete m;
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module* m) {
    return m ? m->json.c_str() : nullptr;
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
    if (m == nullptr || variant_id == nullptr) return MOLINK_ERR_INVALID_ARG;
    if (std::strcmp(variant_id, "native_cuda") != 0) {
        m->lastError = "only variant native_cuda";
        return MOLINK_ERR_UNSUPPORTED;
    }
    return MOLINK_OK;
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    if (m == nullptr || map == nullptr) return MOLINK_ERR_INVALID_ARG;
    m->pos = m->forces = m->energy = m->globals = m->box = View{};
    for (size_t k = 0; k < map->n_slots; ++k) {
        const molink_buffer_slot& s = map->slots[k];
        View* v = nullptr;
        if (std::strcmp(s.name, "positions") == 0) v = &m->pos;
        else if (std::strcmp(s.name, "forces") == 0) v = &m->forces;
        else if (std::strcmp(s.name, "energy") == 0) v = &m->energy;
        else if (std::strcmp(s.name, "globals") == 0) v = &m->globals;
        else if (std::strcmp(s.name, "box") == 0) v = &m->box;
        if (v) *v = View{s.ptr, s.nbytes, true};
    }
    const size_t n3f = 3 * (size_t) m->n * sizeof(float);
    if (!m->pos.seen || m->pos.nbytes < n3f || !m->forces.seen || m->forces.nbytes < n3f || !m->energy.seen) {
        m->lastError = "required buffer missing or too small: positions, forces, energy";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (!m->planGlobals.empty() && !m->globals.seen) {
        m->lastError = "globals buffer missing (the plan binds global parameters)";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (m->pbc && (!m->box.seen || m->box.nbytes < 9 * sizeof(double))) {
        m->lastError = "box buffer missing (periodic plan)";
        return MOLINK_ERR_INVALID_ARG;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event* wait, size_t n_wait,
                                    molink_event* signal) {
    if (m == nullptr) return MOLINK_ERR_INVALID_ARG;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    // 0. 上一次(或更早)异步拷回的设备守卫标志;不同步 host。标志一直保持(不清零):出过错之后每次评估都报错,
    //    提交前检查也一直不通过(否则报错后的下一次评估会悄悄返回错的结果)。
    if (const int code = *static_cast<volatile int*>(m->hErr)) {
        m->lastError = deviceErrorText(code, m->enqueues);
        return MOLINK_ERR_DEVICE;
    }
    // 1. 全局参数
    const double* g = static_cast<const double*>(m->globals.ptr);
    for (size_t k = 0; k < m->params.size(); ++k) {
        const Param& p = m->params[k];
        const double v = g[m->globalIndex[p.global]];
        if (v == m->lastValue[k]) continue;
        if (p.launch)
            m->launches[p.where].dbls[p.index] = v;
        else {
            setDouble<<<1, 1, 0, st>>>(static_cast<double*>(m->ptr[p.where]) + p.index, v);
            if (!cudaOk(cudaGetLastError(), m, "parameter update")) return MOLINK_ERR_DEVICE;
        }
        m->lastValue[k] = v;
    }
    // 2. 坐标与盒子
    Box6 bv{};
    if (m->pbc) {
        const double* b = static_cast<const double*>(m->box.ptr);  // a = b[0..2]、b = b[3..5]、c = b[6..8]
        if (b[1] != 0 || b[2] != 0 || b[5] != 0) {
            m->lastError = "box vectors are not in OpenMM reduced form (a_y, a_z, b_z must be 0)";
            return MOLINK_ERR_UNSUPPORTED;
        }
        bv = Box6{{b[0], b[4], b[8], b[3], b[6], b[7]}};
    }
    const int n3 = 3 * m->n;
    const int blocks = (n3 + 255) / 256;
    toDouble<<<blocks, 256, 0, st>>>(static_cast<const float*>(m->pos.ptr), static_cast<double*>(m->ptr[m->rPos]), n3,
                                     m->pbc ? static_cast<double*>(m->ptr[m->rBox]) : nullptr, bv);
    if (!cudaOk(cudaGetLastError(), m, "toDouble")) return MOLINK_ERR_DEVICE;
    // 3. 力块 + energy_reduce
    if (kc_exec_forces(m->ptr.data(), (int) m->ptr.size(), m->launches.data(), (int) m->launches.size(), st) != 0) {
        m->lastError = std::string("kc_exec_forces: ") + kc_last_error();
        return MOLINK_ERR_DEVICE;
    }
    // 4. 输出
    toFloat<<<blocks, 256, 0, st>>>(static_cast<const double*>(m->ptr[m->rForces]), static_cast<float*>(m->forces.ptr),
                                    n3);
    if (!cudaOk(cudaGetLastError(), m, "toFloat")) return MOLINK_ERR_DEVICE;
    if (!cudaOk(cudaMemcpyAsync(m->energy.ptr, m->ptr[m->rEnergy], sizeof(double), cudaMemcpyDeviceToDevice, st), m,
                "energy copy"))
        return MOLINK_ERR_DEVICE;
    // 5. 记 event(提交前检查同步它再看守卫标志;标志本身由 kernel 直接写进主机内存,没有拷贝)
    if (!cudaOk(cudaEventRecord(m->evErr, st), m, "guard event")) return MOLINK_ERR_DEVICE;
    m->enqueues++;
    return MOLINK_OK;
}

molink_status molink_module_validate(molink_module*, const molink_reference*, molink_report**) {
    return MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_report_free(molink_report*) {
    return MOLINK_OK;
}

const char* molink_module_last_error(const molink_module* m) {
    return m ? m->lastError.c_str() : "null module";
}

// 提交前检查(2026-12-09;同 jax_mlp 的 molink_jax_mlp_check_overflow):同步每个实例最近一次守卫标志拷贝的 event,
// 返回标志置位的实例数(出错返回 -1),说明写进 msg。不清零标志(调用方据此停止,不提交)。
// 不与 enqueue 并发调用(runtime 在两段之间、同一线程里调)。
int molink_kc_check_device_error(char* msg, size_t n) {
    std::lock_guard<std::mutex> lk(g_live_mu);
    int bad = 0;
    std::string text;
    for (molink_module* m : g_live) {
        if (m->enqueues == 0) continue;
        if (cudaEventSynchronize(m->evErr) != cudaSuccess) {
            if (msg && n) std::snprintf(msg, n, "cudaEventSynchronize failed on the guard-flag event");
            return -1;
        }
        if (const int code = *static_cast<volatile int*>(m->hErr)) {
            bad++;
            if (text.empty()) text = deviceErrorText(code, m->enqueues);
        }
    }
    if (msg && n) std::snprintf(msg, n, "%s", text.c_str());
    return bad;
}

}  // extern "C"
