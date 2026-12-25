// 通用 JAX MLP 模块(abi.module;docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md 任务 1)。
// 由 sdk/examples/jax_dpa4/jax_dpa4_module.cpp 复制(那份没有 DPA4 专有逻辑),加上:基本形式(不要邻居表)、全局参数、
// meta 的 signature / arch 核对、没开 primary-context shim 时的提示。meta 由 molink.jaxmlp.export 产出。
//
// 实例配置: {"plugin": "<xla_cuda_plugin.so>", "executable": "<model.pjrt>", "meta": "<meta.json>"}
// meta.format = "molink.jaxmlp/2"（export --custom-call-lib cueq）:create 在 DeserializeAndLoad 前装 cuEquivariance 库、
//                        在宿主设备的 primary context 下按序回放 meta.cueq_plans（相对 meta 目录）、注册 uniform_1d_cuda;
//                        handle_mode 只支持 "stable"（回放 handle 必须等于导出时的值，否则报错）。
//                        docs/DESIGN_2026-12-03_CUEQ_ROUTE_B.md §5.5;PJRT 插件须与导出环境同一套（openmm_dev_cueq 的 xla_cuda_plugin.so）。
//                        运行脚本必设 CUEQUIVARIANCE_OPS_U1D_ALGOS=4（用户 2026-12-04;否则 5090 首次 create 慢 5–7 倍;
//                        experiments/2026-12-04_cueq_cache/RESULTS.md）。本模块不替用户设这个变量。
// meta.form = "edges":   MOLINKForce 侧 addNeighborList(<name>, 全部原子, [], d_max >= meta.rcut_nm),只能有这一张表;
//                        System 需要一个带 cutoff 的 NonbondedForce(OpenMM 才建邻居表;参数可全为 0)。
// meta.form = "positions": 不要邻居表。
// meta.form = "shared_edges"(2026-12-16,docs/MODULE_DATAFLOW_DESIGN.md §8):边表由同一 MOLINKForce 里的生产者模块
//                        (sdk/modules/edge_builder)经共享缓冲给出;create JSON 的 shared_buffers.inputs 恰好两块 int32:
//                        边表 count = 2·E(E = meta.pair_capacity)与边数 count = 2((边数, 溢出标记));不要邻居表。
//                        每次 enqueue 把两块拷进模块自己的输入缓冲(同按边形式的 pairs / counts),溢出标记经 flag 读回报错。
//                        契约(molink_module_buffer_contract,docs/MODULE_DATAFLOW_DESIGN.md §9):边表要求 kind molink.edges/1、
//                        rcut_nm = meta.rcut_nm、periodic、n_atoms、atoms all、direction unordered_ij、capacity E;边数要求
//                        kind molink.edges.count/1、capacity E。生产者(edge_builder)给的不一致时建 Context 就报错。
//                        meta.accepts_superset(export --superset-capacity,§12,2026-12-22):模型自己按 cutoff 挑边,边表要求里多
//                        accepts_superset_rcut,生产者的 rcut_nm 可以更大。
//                        meta.region_atoms(export --region,§13,2026-12-23):atoms 报区域的原子,另带 accepts_superset_atoms,
//                        生产者的原子集合可以更大。
//                        各契约都带 edge_set = 本模块所读边表的缓冲名(§11,2026-12-22):边数、边向量必须与边表出自同一套,
//                        否则拒绝;gvec 也报这个 edge_set,反向实例必须读同一套边表。
// meta.form = "shared_vec"(2026-12-16,docs/MODULE_DATAFLOW_DESIGN.md §10):共享输入 = 边表(int32 2E)、边数(int32 2)、边向量
//                        (float64 3E,edge_builder 的 "vectors");共享输出 = gvec(float64 3E,∂E/∂vec,交给 edge_builder 的反向
//                        实例汇总成力)。forces 写 0,能量照常。契约:vec 要求 kind molink.edge_vectors/1(units nm、x_j-x_i、
//                        minimum_image、n_atoms、capacity);gvec 给出 kind molink.edge_vectors.grad/1、units kJ/mol/nm、
//                        definition dE/d(x_j-x_i)、reduce once(恰好一个模块把它汇总成力,插件核对)、capacity。
// meta.quantities(2026-12-22,export --quantities,ABI v1):模型另给 "virial"(float64[9],∂E/∂h)、"atom_energies"(float64[N])。
//                        Force 要求了(setReportVirial / setReportAtomEnergies)就写进 runtime 绑定的缓冲,没要求就写进模块自己的
//                        暂存;要求了而导出物没有时 create 报错。shared_vec 形式有 virial 时另收 box。
//                        "parameter_derivatives"(float64[G],2026-12-23,ABI minor 2):∂E/∂g,只在 meta.globals 非空时有。
// meta.globals 非空:MOLINKForce 按同样的名字、顺序 addGlobalParameter(create 时核对)。
// 缓冲区: positions / forces / energy(标准);按边另要 neighbor_pairs / neighbor_counts;周期时 box(host);
//         有全局参数时 globals(host double[G])。
//
// 每次 enqueue(全部排在 runtime 给的 stream 上,不同步 host):
//   1. 若上次读回的溢出标记已置位 -> 报错(候选对数超过 C,或截断内对数超过 C2;需按更大容量重新导出)。
//      用户 2026-11-19 同意这道检查(防边被悄悄丢掉、力算错;误拦代价 = 重新导出再重跑)。标记读回滞后 1–2 步。
//   2. 按边:neighbor_pairs 从本模块这张表的起点(counts[0])开始的 min(起点之后的容量, C) 对 -> 模块的 pairs 缓冲;
//      (起点, 对数) + 起点之后的容量 -> counts 缓冲。2026-12-24 前总从缓冲开头拷:几个模块的原子组不同时读到别的模块的边。
//      周期时 box(host f64[9])-> 模块的 box 缓冲;有全局参数时 globals(host f64[G])-> 模块的 globals 缓冲。
//   3. event -> PJRT 外部就绪 stream -> positions 的 view;其余输入 view;forces / energy / flag 三个输出 donate 到宿主 / 模块缓冲。
//   4. 输出就绪 -> relay stream -> event -> runtime 的 stream;flag 异步拷回 pinned host。
#include <cuda.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "cueq_loader.h"
#include "molink/abi.h"
#include "pjrt_util.h"

namespace {

thread_local std::string g_create_error;

const char* kTail = "forces f32[N,3]->0, energy f64[1]->1, flag i32[1]->2";

// 与 molink/jaxmlp/export.py 的 signature() 同一个字符串
std::string expected_signature(bool edges, bool globals, bool shared, bool vec, const std::vector<std::string>& quantities) {
    std::string extra;
    bool virial = false;
    int k = vec ? 4 : 3;
    for (const std::string& q : quantities) {
        virial = virial || q == "virial";
        extra += ", " + q + (q == "virial" ? " f64[9]->" : q == "parameter_derivatives" ? " f64[G]->" : " f64[N]->") + std::to_string(k++);
    }
    if (vec)
        return std::string("edges i32[E,2], ecount i32[2], vec f64[E,3], ") + (virial ? "box f64[3,3], " : "") + (globals ? "globals f64[G], " : "") + kTail +
               ", gvec f64[E,3]->3" + extra;
    std::string s = shared ? "pos f32[N,3], edges i32[E,2], ecount i32[2], box f64[3,3], "
                           : edges ? "pos f32[N,3], pairs i32[C,2], counts i32[3], box f64[3,3], " : "pos f32[N,3], box f64[3,3], ";
    if (globals) s += "globals f64[G], ";
    return s + kTail + extra;
}

std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool has_key(const std::string& json, const std::string& key, size_t from = 0) {
    return json.find("\"" + key + "\"", from) != std::string::npos;
}

size_t key_pos(const std::string& json, const std::string& key, size_t from = 0) {
    const size_t p = json.find("\"" + key + "\"", from);
    if (p == std::string::npos) throw std::runtime_error("JSON has no \"" + key + "\"");
    return json.find(':', p) + 1;
}

size_t skip_ws(const std::string& json, size_t p) {
    while (p < json.size() && (json[p] == ' ' || json[p] == '\n' || json[p] == '\t' || json[p] == '\r')) p++;
    return p;
}

std::string str_value(const std::string& json, const std::string& key, size_t from = 0) {
    size_t p = json.find('"', key_pos(json, key, from));
    const size_t e = json.find('"', p + 1);
    return json.substr(p + 1, e - p - 1);
}

bool is_null(const std::string& json, const std::string& key, size_t from = 0) {
    return json.compare(skip_ws(json, key_pos(json, key, from)), 4, "null") == 0;
}

double num_value(const std::string& json, const std::string& key, size_t from = 0) {
    return std::strtod(json.c_str() + key_pos(json, key, from), nullptr);
}

bool bool_value(const std::string& json, const std::string& key, size_t from = 0) {
    return json.compare(skip_ws(json, key_pos(json, key, from)), 4, "true") == 0;
}

// "key": ["a", "b"] -> {a, b}(名字里不含引号与转义,够用于参数名)
std::vector<std::string> string_list(const std::string& json, const std::string& key, size_t from = 0) {
    const size_t lb = json.find('[', key_pos(json, key, from)), rb = json.find(']', lb);
    std::vector<std::string> out;
    for (size_t p = json.find('"', lb); p != std::string::npos && p < rb; p = json.find('"', p + 1)) {
        const size_t e = json.find('"', p + 1);
        out.push_back(json.substr(p + 1, e - p - 1));
        p = e;
    }
    return out;
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) s += (s.empty() ? "" : ", ") + x;
    return "[" + s + "]";
}

bool debug_counts() {
    static bool v = std::getenv("MOLINK_JAX_MLP_COUNTS") != nullptr;
    return v;
}

// 测试用（2026-12-08）：第 K 次 enqueue（从 1 数）执行后把溢出标志置 1，模拟边容量溢出，用于负对照（正常运行不设）
long test_overflow_at() {
    static long v = std::getenv("MOLINK_JAX_MLP_TEST_OVERFLOW_AT") ? std::atol(std::getenv("MOLINK_JAX_MLP_TEST_OVERFLOW_AT")) : 0;
    return v;
}

bool verbose() {
    static bool v = std::getenv("MOLINK_JAX_PROBE_VERBOSE") != nullptr;
    return v;
}

struct CtxGuard {
    CUcontext saved = nullptr;
    CtxGuard() { cuCtxGetCurrent(&saved); }
    ~CtxGuard() { cuCtxSetCurrent(saved); }
};

void cu(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(r, &s);
        throw std::runtime_error(std::string(what) + ": " + (s ? s : "?"));
    }
}

}  // namespace

struct molink_module {
    pjrtu::Api A;
    PJRT_Client* client = nullptr;
    PJRT_Device* dev = nullptr;
    PJRT_LoadedExecutable* exe = nullptr;
    bool edges = true;
    bool shared = false;                      // form shared_edges(edges 也为 true:同一套 pairs / counts 输入缓冲)
    std::string edges_buf, count_buf;         // 共享缓冲名(shared_edges)
    std::string edges_contract, count_contract;  // 对它们的要求(molink_module_buffer_contract)
    bool vec = false;                            // form shared_vec(shared 也为 true)
    std::string vec_buf, gvec_buf, vec_contract, gvec_contract;
    CUdeviceptr d_vec = 0;
    std::vector<std::string> quantities;         // meta.quantities,顺序 = 输出顺序
    std::vector<CUdeviceptr> d_quant;            // Force 没要求时写到这里
    std::vector<void*> q_out;                    // 本次绑定的缓冲(空 = 用 d_quant)
    bool virial = false;
    void* vec_in = nullptr;                      // 本次绑定:共享的边向量(读)、梯度输出(写)
    void* gvec = nullptr;
    int n_atoms = 0, cap = 0, pair_cap = 0, n_glob = 0;
    bool periodic = false;
    CUcontext create_ctx = nullptr, primary = nullptr;
    CUdevice cudev = 0;
    CUstream ext = nullptr;
    // 模块自己的设备缓冲(create 时在宿主 context 里分配)
    CUdeviceptr d_pairs = 0, d_counts = 0, d_box = 0, d_flag = 0, d_glob = 0;
    int32_t* h_flag = nullptr;  // pinned
    CUevent ev = nullptr, ev_out = nullptr;
    CUevent ev_flag = nullptr;  // 记在标志读回之后（2026-12-08）：molink_jax_mlp_check_overflow 同步它再看 h_flag
    CUstream relay = nullptr;
    // 本次绑定
    void* pos = nullptr;
    void* forces = nullptr;
    void* energy = nullptr;
    void* nb_pairs = nullptr;
    void* nb_counts = nullptr;
    const double* box = nullptr;
    const double* globals = nullptr;
    int bind_cap = 0;
    // 本模块的边表在 neighbor_pairs 里的起点(几个模块的表不同时首尾相接,起点 = counts[0])。只在宿主重新分配时变,
    // 那时 neighbor_pairs 的地址或大小也变:变了才同步读一次。
    int nb_offset = 0, offset_cap = -1;
    void* offset_pairs = nullptr;
    long enqueues = 0;
    int max_count = -1;  // 只在 MOLINK_JAX_MLP_COUNTS 时记录(每步同步读回,测容量用)
    std::string last_error;
    std::string tag;  // config.tag(2026-12-16,可选):molink_jax_mlp_check_overflow_tag 只查某个 Context 的实例
};

// 本进程里活着的模块实例（2026-12-08，docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §4 边容量溢出）
std::mutex g_live_mu;
std::set<molink_module*> g_live;

// 附加量的 float64 个数
static size_t quantity_count(const molink_module* m, const std::string& q) {
    return q == "virial" ? 9 : q == "parameter_derivatives" ? (size_t) m->n_glob : (size_t) m->n_atoms;
}

static std::string overflow_text(const molink_module* m) {
    return "neighbor pairs exceeded the exported capacity (candidate pairs " + std::to_string(m->cap) +
           " or pairs within the cutoff " + std::to_string(m->pair_cap) + ") within the last " + std::to_string(m->enqueues) +
           " force evaluations; results since the overflow used truncated edges; re-export with larger --capacity / "
           "--pair-capacity";
}

extern "C" {

const char* molink_module_create_error(void) { return g_create_error.empty() ? nullptr : g_create_error.c_str(); }

// 对共享缓冲的要求(docs/MODULE_DATAFLOW_DESIGN.md §9);不是 shared_edges 形式或不认识的缓冲返回 NULL
const char* molink_module_buffer_contract(const molink_module* m, const char* buffer) {
    if (!m || !buffer || !m->shared) return nullptr;
    if (m->edges_buf == buffer) return m->edges_contract.c_str();
    if (m->count_buf == buffer) return m->count_contract.c_str();
    if (m->vec && m->vec_buf == buffer) return m->vec_contract.c_str();
    if (m->vec && m->gvec_buf == buffer) return m->gvec_contract.c_str();
    return nullptr;
}

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    g_create_error.clear();
    if (!desc || !out || desc->abi_version != MOLINK_ABI_VERSION) {
        g_create_error = "bad descriptor or ABI version";
        return MOLINK_ERR_INVALID_ARG;
    }
    CtxGuard guard;
    auto* m = new molink_module();
    try {
        const std::string json(desc->manifest_json, desc->manifest_len);
        const size_t pc = json.find("\"config\"");
        if (pc == std::string::npos) throw std::runtime_error("create JSON has no \"config\"");
        if (json.find("\"tag\"", pc) != std::string::npos) m->tag = str_value(json, "tag", pc);
        const std::string plugin = str_value(json, "plugin", pc);
        const std::string exe_path = str_value(json, "executable", pc);
        const std::string meta_path = str_value(json, "meta", pc);
        const std::string meta = slurp(meta_path);
        const std::string format = has_key(meta, "format") ? str_value(meta, "format") : "";
        if (format != "molink.jaxmlp/1" && format != "molink.jaxmlp/2")
            throw std::runtime_error("meta.json is not from molink.jaxmlp.export (format molink.jaxmlp/1 or /2); re-export");
        std::string cueq_plans;  // 非空 = 含 cuEquivariance custom_call
        if (format == "molink.jaxmlp/2") {
            const std::string mode = has_key(meta, "handle_mode") && !is_null(meta, "handle_mode")
                                         ? str_value(meta, "handle_mode") : "null";
            if (mode != "stable")
                throw std::runtime_error("meta handle_mode '" + mode + "' not supported (only \"stable\")");
            const std::string rel = str_value(meta, "cueq_plans");
            const size_t slash = meta_path.rfind('/');
            cueq_plans = (rel.empty() || rel[0] == '/' || slash == std::string::npos) ? rel
                                                                                       : meta_path.substr(0, slash + 1) + rel;
        }
        const std::string form = str_value(meta, "form");
        if (form != "edges" && form != "positions" && form != "shared_edges" && form != "shared_vec")
            throw std::runtime_error("meta form must be edges, shared_edges, shared_vec or positions");
        m->vec = form == "shared_vec";
        m->shared = form == "shared_edges" || m->vec;
        m->edges = form == "edges" || m->shared;
        const std::vector<std::string> gmeta = string_list(meta, "globals");
        m->n_glob = (int) gmeta.size();
        const std::string sig = str_value(meta, "signature");
        m->quantities = has_key(meta, "quantities") ? string_list(meta, "quantities") : std::vector<std::string>();
        for (const std::string& q : m->quantities) {
            if (q != "virial" && q != "atom_energies" && q != "parameter_derivatives") throw std::runtime_error("meta.quantities: unknown \"" + q + "\"");
            m->virial = m->virial || q == "virial";
        }
        if (has_key(json, "quantities"))
            for (const std::string& q : string_list(json, "quantities"))
                if (q != "energy" && std::find(m->quantities.begin(), m->quantities.end(), q) == m->quantities.end())
                    throw std::runtime_error("the Force asks for " + q + ", but this model was exported without it "
                                             "(molink.jaxmlp.export --quantities " + q + ")");
        if (sig != expected_signature(m->edges, m->n_glob > 0, m->shared, m->vec, m->quantities))
            throw std::runtime_error("executable exported with a different signature (" + sig +
                                     "); re-export with molink.jaxmlp.export");
        m->n_atoms = (int) num_value(meta, "n_atoms");
        m->periodic = bool_value(meta, "periodic");
        if ((int) num_value(json, "n_atoms") != m->n_atoms)
            throw std::runtime_error("executable exported for " + std::to_string(m->n_atoms) + " atoms, System has " +
                                     std::to_string((long) num_value(json, "n_atoms")) + " (re-export)");
        if (bool_value(json, "periodic") != m->periodic)
            throw std::runtime_error(std::string("executable exported as ") + (m->periodic ? "periodic" : "non-periodic") +
                                     ", System differs (re-export)");
        // 全局参数:create JSON 的 globals(本模块 addGlobalParameter 的名字、顺序)必须与 meta 相同
        const std::vector<std::string> gforce = string_list(json, "globals");
        if (gforce != gmeta)
            throw std::runtime_error("global parameters " + join(gforce) + " on the MOLINKForce module differ from the export " +
                                     join(gmeta) + " (same names, same order)");
        double rcut = 0, dmax = 0;
        if (m->shared) {  // 两块共享输入:按 count 认(2·E 是边表,2 是边数)
            m->pair_cap = m->cap = (int) num_value(meta, "pair_capacity");
            const bool superset = has_key(meta, "accepts_superset") && bool_value(meta, "accepts_superset");  // §12
            if (superset) m->pair_cap = (int) num_value(meta, "model_pair_capacity");
            rcut = num_value(meta, "rcut_nm");
            const size_t ps = json.find("\"shared_buffers\"");
            if (ps == std::string::npos || m->cap < 2)
                throw std::runtime_error("shared_edges model needs two shared int32 inputs (edge list 2*E, edge count 2) "
                                         "from an edge_builder module (addModuleInput)");
            const size_t pi = json.find("\"inputs\"", ps), lb = json.find('[', pi), rb = json.find(']', lb);
            const std::string ins = json.substr(lb, rb - lb + 1);
            size_t q = 0;
            int found = 0;
            while ((q = ins.find('{', q)) != std::string::npos) {
                const std::string e = ins.substr(q, ins.find('}', q) - q + 1);
                ++found;
                const long long cnt = (long long) num_value(e, "count");
                const std::string dt = str_value(e, "dtype");
                if (m->vec && dt == "float64" && cnt == 3LL * m->cap) m->vec_buf = str_value(e, "name");
                else if (dt != "int32") throw std::runtime_error("shared inputs must be int32 (and the float64 vectors for shared_vec)");
                else if (cnt == 2LL * m->cap) m->edges_buf = str_value(e, "name");
                else if (cnt == 2) m->count_buf = str_value(e, "name");
                ++q;
            }
            if (m->vec) {  // 三块输入 + 一块输出(gvec)
                if (found != 3 || m->vec_buf.empty())
                    throw std::runtime_error("shared_vec model needs three shared inputs: the edge list (int32 " +
                                             std::to_string(2LL * m->cap) + "), the edge count (int32 2) and the edge vectors (float64 " +
                                             std::to_string(3LL * m->cap) + ")");
                const size_t po = json.find("\"outputs\"", ps), ob = json.find('[', po), oe = json.find(']', ob);
                const std::string outs = json.substr(ob, oe - ob + 1);
                if (std::count(outs.begin(), outs.end(), '{') != 1 || str_value(outs, "dtype") != "float64" ||
                    (long long) num_value(outs, "count") != 3LL * m->cap)
                    throw std::runtime_error("shared_vec model needs exactly one shared output: the gradient (float64 " +
                                             std::to_string(3LL * m->cap) + ")");
                m->gvec_buf = str_value(outs, "name");
                --found;
            }
            if (found != 2 || m->edges_buf.empty() || m->count_buf.empty())
                throw std::runtime_error("shared_edges model needs exactly two shared int32 inputs: the edge list (count " +
                                         std::to_string(2LL * m->cap) + ") and the edge count (count 2)");
            char rc[40];
            std::snprintf(rc, sizeof(rc), "%.17g", rcut);
            const bool per = bool_value(meta, "periodic");
            const std::string set = ", \"edge_set\": \"" + m->edges_buf + "\"}";  // 与哪张边表逐行对应(§11)
            const bool part = has_key(meta, "region_atoms");
            if (part && !superset) throw std::runtime_error("a region model with shared edges must be exported with --superset-capacity");
            const std::string atoms = part ? str_value(meta, "region_atoms") : "all";
            m->edges_contract = std::string("{\"kind\": \"molink.edges/1\", \"rcut_nm\": ") + rc + ", \"periodic\": " +
                                (per ? "true" : "false") + ", \"n_atoms\": " + std::to_string((long) num_value(meta, "n_atoms")) +
                                ", \"atoms\": \"" + atoms + "\", \"direction\": \"unordered_ij\", \"capacity\": " + std::to_string(m->cap) +
                                (superset ? ", \"accepts_superset_rcut\": true" : "") +
                                (part ? ", \"accepts_superset_atoms\": true" : "") + set;
            m->count_contract = "{\"kind\": \"molink.edges.count/1\", \"capacity\": " + std::to_string(m->cap) + set;
            m->vec_contract = "{\"kind\": \"molink.edge_vectors/1\", \"units\": \"nm\", \"definition\": \"x_j-x_i\", "
                              "\"pbc\": \"minimum_image\", \"n_atoms\": " + std::to_string((long) num_value(meta, "n_atoms")) +
                              ", \"capacity\": " + std::to_string(m->cap) + set;
            m->gvec_contract = "{\"kind\": \"molink.edge_vectors.grad/1\", \"units\": \"kJ/mol/nm\", \"definition\": "
                               "\"dE/d(x_j-x_i)\", \"reduce\": \"once\", \"capacity\": " + std::to_string(m->cap) + set;
        } else if (m->edges) {
            m->cap = (int) num_value(meta, "capacity");
            m->pair_cap = has_key(meta, "pair_capacity") ? (int) num_value(meta, "pair_capacity") : m->cap;
            rcut = num_value(meta, "rcut_nm");
            // 恰好一张邻居表,d_max >= rcut
            const size_t pl = json.find("\"neighbor_lists\"");
            if (pl == std::string::npos) throw std::runtime_error("MOLINKForce needs addNeighborList(...) for an edges model");
            const size_t lb = json.find('[', pl), rb = json.find(']', lb);
            const std::string lists = json.substr(lb, rb - lb + 1);
            if (std::count(lists.begin(), lists.end(), '{') != 1) throw std::runtime_error("exactly one neighbor list expected");
            dmax = num_value(lists, "d_max");
            if (dmax + 1e-12 < rcut)
                throw std::runtime_error("neighbor list d_max " + std::to_string(dmax) + " nm < model cutoff " +
                                         std::to_string(rcut) + " nm");
        }

        cu(cuCtxGetCurrent(&m->create_ctx), "cuCtxGetCurrent");
        if (!m->create_ctx) throw std::runtime_error("no current CUDA context at create");
        cu(cuCtxGetDevice(&m->cudev), "cuCtxGetDevice");
        // .pjrt 与 GPU 架构绑定:meta 记了架构(jaxc 编完后补写)就和本卡比
        if (!is_null(meta, "arch")) {
            int maj = 0, min = 0;
            cu(cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, m->cudev), "compute capability");
            cu(cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, m->cudev), "compute capability");
            const std::string here = "sm_" + std::to_string(maj) + std::to_string(min), arch = str_value(meta, "arch");
            if (arch != here)
                throw std::runtime_error("executable compiled for " + arch + ", this GPU is " + here +
                                         " (recompile with jaxc on this GPU)");
        }
        cu(cuDevicePrimaryCtxRetain(&m->primary, m->cudev), "cuDevicePrimaryCtxRetain");
        if (m->edges) {  // shared_edges:pairs = 边表 E×2,counts 只用前 2 个
            cu(cuMemAlloc(&m->d_pairs, (size_t) m->cap * 8), "cuMemAlloc pairs");
            cu(cuMemsetD32(m->d_pairs, 0, (size_t) m->cap * 2), "memset pairs");
            cu(cuMemAlloc(&m->d_counts, 12), "cuMemAlloc counts");
            cu(cuMemsetD32(m->d_counts, 0, 3), "memset counts");
        }
        if (m->vec) {
            cu(cuMemAlloc(&m->d_vec, (size_t) m->cap * 24), "cuMemAlloc vec");
            cu(cuMemsetD32(m->d_vec, 0, (size_t) m->cap * 6), "memset vec");
        }
        cu(cuMemAlloc(&m->d_box, 72), "cuMemAlloc box");
        const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        cu(cuMemcpyHtoD(m->d_box, eye, 72), "box init");
        if (m->n_glob > 0) cu(cuMemAlloc(&m->d_glob, (size_t) m->n_glob * 8), "cuMemAlloc globals");
        for (const std::string& q : m->quantities) {
            CUdeviceptr p = 0;
            cu(cuMemAlloc(&p, quantity_count(m, q) * 8), "cuMemAlloc quantity");
            m->d_quant.push_back(p);
        }
        cu(cuMemAlloc(&m->d_flag, 4), "cuMemAlloc flag");
        cu(cuMemsetD32(m->d_flag, 0, 1), "memset flag");
        cu(cuMemAllocHost((void**) &m->h_flag, 4), "cuMemAllocHost");
        *m->h_flag = 0;

        m->A = pjrtu::load(plugin);
        const PJRT_Api* api = m->A.api;
        m->client = pjrtu::client_create(api);
        m->dev = pjrtu::device_for_ordinal(api, m->client, (int) m->cudev);
        if (!cueq_plans.empty()) {  // XLA 装载时按名字找 handler:必须在 DeserializeAndLoad 之前
            cueq::Loaded L = cueq::load_and_replay(cueq_plans, m->cudev, verbose());
            const bool fresh = cueq::register_uniform_1d(m->A, L.ops_jax, L.record.ops_jax);
            if (verbose()) {
                double total = 0;
                for (double t : L.replay_seconds) total += t;
                std::fprintf(stderr, "[jax_mlp] cueq: %zu plan(s) replayed on device %d in %.3f s, %s %s\n",
                             L.handles.size(), (int) m->cudev, total, cueq::kTarget,
                             fresh ? "registered" : "already registered");
            }
        }
        const std::string blob = slurp(exe_path);
        PJRT_Executable_DeserializeAndLoad_Args d{};
        d.struct_size = PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE;
        d.client = m->client;
        d.serialized_executable = blob.data();
        d.serialized_executable_size = blob.size();
        pjrtu::ok(api, api->PJRT_Executable_DeserializeAndLoad(&d), "PJRT_Executable_DeserializeAndLoad");
        m->exe = d.loaded_executable;
        PJRT_Get_Stream_For_External_Ready_Events_Args s{};
        s.struct_size = PJRT_Get_Stream_For_External_Ready_Events_Args_STRUCT_SIZE;
        s.device = m->dev;
        pjrtu::ok(api, m->A.stream->get_stream(&s), "get_stream");
        m->ext = reinterpret_cast<CUstream>(s.stream);
        cuCtxSetCurrent(guard.saved);
        cu(cuEventCreate(&m->ev, CU_EVENT_DISABLE_TIMING), "cuEventCreate");
        cu(cuEventCreate(&m->ev_out, CU_EVENT_DISABLE_TIMING), "cuEventCreate");
        cu(cuStreamCreate(&m->relay, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        cu(cuEventCreate(&m->ev_flag, CU_EVENT_DISABLE_TIMING), "cuEventCreate flag");
        // 只提示、不拦(用户 2026-11-19:生产用 shim;没开时结果对但每步多一次 context 切换,实测 4.3–4.5 ms/步)
        if (m->create_ctx != m->primary)
            std::fprintf(stderr, "[jax_mlp] primary-context shim not active: results are correct but each step pays a "
                                 "context switch (~4 ms measured); LD_PRELOAD libprimary_ctx_shim.so\n");
        if (verbose())
            std::fprintf(stderr, "[jax_mlp] create: %s, host ctx %s primary; N %d capacity %d periodic %d globals %d rcut %.3f d_max %.3f\n",
                         form.c_str(), m->create_ctx == m->primary ? "==" : "!=", m->n_atoms, m->cap, (int) m->periodic,
                         m->n_glob, rcut, dmax);
    } catch (const std::exception& e) {
        g_create_error = e.what();
        delete m;
        return MOLINK_ERR_INVALID_ARG;
    }
    {
        std::lock_guard<std::mutex> lk(g_live_mu);
        g_live.insert(m);
    }
    *out = m;
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    if (!m) return MOLINK_OK;
    {
        std::lock_guard<std::mutex> lk(g_live_mu);
        g_live.erase(m);
    }
    CtxGuard guard;
    if (m->A.api) {
        const PJRT_Api* api = m->A.api;
        if (m->exe) {
            PJRT_LoadedExecutable_Destroy_Args a{};
            a.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
            a.executable = m->exe;
            PJRT_Error* e = api->PJRT_LoadedExecutable_Destroy(&a);
            if (e) pjrtu::take_error(api, e);
        }
        if (m->client) {
            PJRT_Client_Destroy_Args a{};
            a.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
            a.client = m->client;
            PJRT_Error* e = api->PJRT_Client_Destroy(&a);
            if (e) pjrtu::take_error(api, e);
        }
    }
    cuCtxSetCurrent(m->create_ctx);
    if (m->relay) cuStreamSynchronize(m->relay);
    if (m->ev) cuEventDestroy(m->ev);
    if (m->ev_out) cuEventDestroy(m->ev_out);
    if (m->ev_flag) cuEventDestroy(m->ev_flag);
    if (m->relay) cuStreamDestroy(m->relay);
    for (CUdeviceptr p : {m->d_pairs, m->d_counts, m->d_box, m->d_flag, m->d_glob, m->d_vec})
        if (p) cuMemFree(p);
    for (CUdeviceptr p : m->d_quant) cuMemFree(p);
    if (m->h_flag) cuMemFreeHost(m->h_flag);
    if (m->primary) cuDevicePrimaryCtxRelease(m->cudev);
    if (verbose())
        std::fprintf(stderr, "[jax_mlp] destroy after %ld enqueues; max neighbor pairs seen %d (capacity %d)\n", m->enqueues,
                     m->max_count, m->cap);
    delete m;
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module*) {
    return "{\"name\": \"jax_mlp\", \"kind\": \"force_provider\", \"buffers\": [\"positions\", \"forces\", \"energy\", "
           "\"neighbor_pairs\", \"neighbor_counts\", \"box\", \"globals\"]}";
}

molink_status molink_module_select_variant(molink_module* m, const char* v) {
    return (m && v && !std::strcmp(v, "native_cuda")) ? MOLINK_OK : MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    if (!m || !map) return MOLINK_ERR_INVALID_ARG;
    m->pos = m->forces = m->energy = m->nb_pairs = m->nb_counts = nullptr;
    m->box = m->globals = nullptr;
    m->vec_in = m->gvec = nullptr;
    m->q_out.assign(m->quantities.size(), nullptr);
    const size_t fb = (size_t) m->n_atoms * 3 * sizeof(float);
    for (size_t i = 0; i < map->n_slots; i++) {
        const molink_buffer_slot& s = map->slots[i];
        if (!s.name) continue;
        const bool dev = s.location == MOLINK_LOC_DEVICE;
        bool taken = false;
        for (size_t q = 0; q < m->quantities.size(); ++q)
            if (dev && m->quantities[q] == s.name && s.nbytes == quantity_count(m, m->quantities[q]) * 8) {
                m->q_out[q] = s.ptr;
                taken = true;
            }
        if (taken) continue;
        if (dev && !std::strcmp(s.name, "positions") && s.nbytes == fb) m->pos = s.ptr;
        else if (dev && !std::strcmp(s.name, "forces") && s.nbytes == fb) m->forces = s.ptr;
        else if (dev && !std::strcmp(s.name, "energy") && s.nbytes == sizeof(double)) m->energy = s.ptr;
        else if (dev && m->vec && m->vec_buf == s.name && s.nbytes == (size_t) m->cap * 24) m->vec_in = s.ptr;
        else if (dev && m->vec && m->gvec_buf == s.name && s.nbytes == (size_t) m->cap * 24 &&
                 (s.access == MOLINK_ACCESS_WRITE || s.access == MOLINK_ACCESS_READWRITE)) m->gvec = s.ptr;
        else if (dev && m->shared && m->edges_buf == s.name && s.nbytes == (size_t) m->cap * 8) m->nb_pairs = s.ptr;
        else if (dev && m->shared && m->count_buf == s.name && s.nbytes == 8) m->nb_counts = s.ptr;
        else if (dev && !m->shared && !std::strcmp(s.name, "neighbor_pairs")) {
            m->nb_pairs = s.ptr;
            m->bind_cap = (int) (s.nbytes / 8);
        } else if (dev && !m->shared && !std::strcmp(s.name, "neighbor_counts") && s.nbytes >= 8) m->nb_counts = s.ptr;
        else if (!dev && !std::strcmp(s.name, "box") && s.nbytes == 72) m->box = static_cast<const double*>(s.ptr);
        else if (!dev && !std::strcmp(s.name, "globals") && s.nbytes == (size_t) m->n_glob * sizeof(double))
            m->globals = static_cast<const double*>(s.ptr);
    }
    if (!m->pos || !m->forces || !m->energy || (m->edges && (!m->nb_pairs || !m->nb_counts)) ||
        (m->periodic && !m->box && (!m->vec || m->virial)) || (m->n_glob > 0 && !m->globals) || (m->vec && (!m->vec_in || !m->gvec))) {
        m->last_error = m->shared ? "need positions/forces/energy, the shared buffers " + m->edges_buf + " / " + m->count_buf +
                                        " (shared_edges), box (periodic), globals (G > 0)"
                                  : "need positions/forces/energy, neighbor_pairs/neighbor_counts (edges), box (periodic), globals (G > 0)";
        return MOLINK_ERR_INVALID_ARG;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event*, size_t, molink_event*) {
    if (!m || !m->pos) return MOLINK_ERR_INVALID_ARG;
    CtxGuard guard;  // runtime 的 context
    const PJRT_Api* api = m->A.api;
    CUstream s = reinterpret_cast<CUstream>(stream);
    std::vector<PJRT_Buffer*> v;
    PJRT_Buffer* out[7] = {};  // forces、energy、flag、[gvec]、附加量(最多 3 个)
    try {
        if (*m->h_flag != 0)
            throw std::runtime_error("neighbor pairs exceeded the exported capacity (candidate pairs " + std::to_string(m->cap) +
                                     " or pairs within the cutoff " + std::to_string(m->pair_cap) +
                                     "); the last 1-2 steps used truncated edges; re-export with larger --capacity / "
                                     "--pair-capacity");
        if (m->shared) {  // 生产者在同一条 stream 上先写完(依赖图拓扑序 / 并发时的 event)
            cu(cuMemcpyDtoDAsync(m->d_pairs, (CUdeviceptr) m->nb_pairs, (size_t) m->cap * 8, s), "copy edges");
            cu(cuMemcpyDtoDAsync(m->d_counts, (CUdeviceptr) m->nb_counts, 8, s), "copy edge count");
            if (m->vec) cu(cuMemcpyDtoDAsync(m->d_vec, (CUdeviceptr) m->vec_in, (size_t) m->cap * 24, s), "copy edge vectors");
        } else if (m->edges) {
            if (m->offset_pairs != m->nb_pairs || m->offset_cap != m->bind_cap) {
                cu(cuStreamSynchronize(s), "wait for the neighbor counts");
                cu(cuMemcpyDtoH(&m->nb_offset, (CUdeviceptr) m->nb_counts, sizeof(int)), "read the neighbor list offset");
                if (m->nb_offset < 0 || m->nb_offset > m->bind_cap)
                    throw std::runtime_error("neighbor list offset " + std::to_string(m->nb_offset) + " is outside neighbor_pairs (" +
                                             std::to_string(m->bind_cap) + " pairs)");
                m->offset_pairs = m->nb_pairs;
                m->offset_cap = m->bind_cap;
            }
            const int room = m->bind_cap - m->nb_offset;  // 从起点到缓冲末尾
            const size_t ncopy = (size_t) std::min(room, m->cap);
            if (ncopy > 0) cu(cuMemcpyDtoDAsync(m->d_pairs, (CUdeviceptr) m->nb_pairs + (size_t) m->nb_offset * 8, ncopy * 8, s), "copy pairs");
            cu(cuMemcpyDtoDAsync(m->d_counts, (CUdeviceptr) m->nb_counts, 8, s), "copy counts");
            cu(cuMemsetD32Async(m->d_counts + 8, (unsigned) room, 1, s), "set bind cap");
        }
        if (m->periodic && (!m->vec || m->virial)) cu(cuMemcpyHtoDAsync(m->d_box, m->box, 72, s), "copy box");  // 可分页源:立即拷入暂存
        if (m->n_glob > 0) cu(cuMemcpyHtoDAsync(m->d_glob, m->globals, (size_t) m->n_glob * 8, s), "copy globals");
        cu(cuEventRecord(m->ev, s), "cuEventRecord");
        cu(cuStreamWaitEvent(m->ext, m->ev, 0), "cuStreamWaitEvent");
        const int64_t n = m->n_atoms, c = m->cap, g = m->n_glob;
        if (m->vec) {  // shared_vec:(edges, ecount, vec, [globals], forces, energy, flag, gvec);首个输入挂外部就绪 stream
            v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_pairs, PJRT_Buffer_Type_S32, {c, 2}, (intptr_t) m->ext));
            v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_counts, PJRT_Buffer_Type_S32, {2}, 0));
            v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_vec, PJRT_Buffer_Type_F64, {c, 3}, 0));
            if (m->virial) v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_box, PJRT_Buffer_Type_F64, {3, 3}, 0));
        } else {
            v.push_back(pjrtu::view(api, m->client, m->dev, m->pos, PJRT_Buffer_Type_F32, {n, 3}, (intptr_t) m->ext));
            if (m->edges) {
                v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_pairs, PJRT_Buffer_Type_S32, {c, 2}, 0));
                v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_counts, PJRT_Buffer_Type_S32, {m->shared ? 2 : 3}, 0));
            }
            v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_box, PJRT_Buffer_Type_F64, {3, 3}, 0));
        }
        if (g > 0) v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_glob, PJRT_Buffer_Type_F64, {g}, 0));
        v.push_back(pjrtu::view(api, m->client, m->dev, m->forces, PJRT_Buffer_Type_F32, {n, 3}, 0));
        v.push_back(pjrtu::view(api, m->client, m->dev, m->energy, PJRT_Buffer_Type_F64, {1}, 0));
        v.push_back(pjrtu::view(api, m->client, m->dev, (void*) m->d_flag, PJRT_Buffer_Type_S32, {1}, 0));
        if (m->vec) v.push_back(pjrtu::view(api, m->client, m->dev, m->gvec, PJRT_Buffer_Type_F64, {c, 3}, 0));
        const size_t q0 = m->vec ? 4 : 3;
        std::vector<void*> qp(m->quantities.size());
        for (size_t q = 0; q < qp.size(); ++q) {
            qp[q] = m->q_out[q] ? m->q_out[q] : (void*) m->d_quant[q];
            v.push_back(pjrtu::view(api, m->client, m->dev, qp[q], PJRT_Buffer_Type_F64, {(int64_t) quantity_count(m, m->quantities[q])}, 0));
        }
        pjrtu::ok(api, pjrtu::execute(api, m->exe, v.data(), v.size(), out), "execute");
        if (pjrtu::buffer_ptr(api, out[0]) != m->forces || pjrtu::buffer_ptr(api, out[1]) != m->energy ||
            pjrtu::buffer_ptr(api, out[2]) != (void*) m->d_flag || (m->vec && pjrtu::buffer_ptr(api, out[3]) != m->gvec))
            throw std::runtime_error("PJRT outputs are not aliased to forces/energy/flag(/gvec)");
        for (size_t q = 0; q < qp.size(); ++q)
            if (pjrtu::buffer_ptr(api, out[q0 + q]) != qp[q]) throw std::runtime_error("PJRT output " + m->quantities[q] + " is not aliased");
        PJRT_Wait_Until_Buffer_Ready_On_Stream_Args w{};
        w.struct_size = PJRT_Wait_Until_Buffer_Ready_On_Stream_Args_STRUCT_SIZE;
        w.stream = reinterpret_cast<intptr_t>(m->relay);
        for (PJRT_Buffer* b : out) {
            if (!b) continue;
            w.buffer = b;
            pjrtu::ok(api, m->A.stream->wait_stream(&w), "wait_stream");
        }
        cuCtxSetCurrent(guard.saved);
        cu(cuEventRecord(m->ev_out, m->relay), "relay event");
        cu(cuStreamWaitEvent(s, m->ev_out, 0), "runtime stream wait");
        if (test_overflow_at() > 0 && m->enqueues + 1 == test_overflow_at())
            cu(cuMemsetD32Async(m->d_flag, 1, 1, s), "test overflow");
        cu(cuMemcpyDtoHAsync(m->h_flag, m->d_flag, 4, s), "flag readback");
        cu(cuEventRecord(m->ev_flag, s), "flag event");
        m->enqueues++;
        if (m->edges && debug_counts()) {  // 调试:同步读回本次对数(会同步 host,只在测容量时开)
            int32_t c2[2];
            cu(cuStreamSynchronize(s), "debug sync");
            cu(cuMemcpyDtoH(c2, (CUdeviceptr) m->nb_counts, 8), "debug counts");
            m->max_count = std::max(m->max_count, (int) c2[1]);
        }
    } catch (const std::exception& e) {
        m->last_error = e.what();
        for (PJRT_Buffer* b : v) pjrtu::buffer_destroy(api, b);
        for (PJRT_Buffer* b : out) pjrtu::buffer_destroy(api, b);
        return MOLINK_ERR_CONTRACT;
    }
    for (PJRT_Buffer* b : v) pjrtu::buffer_destroy(api, b);
    for (PJRT_Buffer* b : out) pjrtu::buffer_destroy(api, b);
    return MOLINK_OK;
}

molink_status molink_module_validate(molink_module*, const molink_reference*, molink_report**) { return MOLINK_ERR_UNSUPPORTED; }
molink_status molink_report_free(molink_report*) { return MOLINK_OK; }
const char* molink_module_last_error(const molink_module* m) { return m ? m->last_error.c_str() : ""; }

// 提交前检查（2026-12-08）：等每个实例最近一次的标志读回完成，返回溢出的实例数（0 = 都没溢出，-1 = CUDA 出错），
// 说明写进 msg。enqueue 只在下一次调用时看上一次的标志（异步，不同步主机），所以溢出那一步与之后一两步的结果
// 可能已经被积分、写出；runtime 在写输出行 / checkpoint 前调用本函数（molink.runtime.commit_checks），
// 防止它们被提交为有效结果。不与 enqueue 并发调用（runtime 在两段之间、同一线程里调）。
int molink_jax_mlp_check_overflow_tag(const char* tag, char* msg, size_t n);

int molink_jax_mlp_check_overflow(char* msg, size_t n) { return molink_jax_mlp_check_overflow_tag(nullptr, msg, n); }

// ABI v1(abi.h):能力自报;提交前检查的统一符号,只查这个实例(runtime 经 MOLINKForce.checkModuleStatuses 调)。
const char* molink_module_capabilities(const molink_module*) {
    return "{\"abi_minor\": 2, \"force_formats\": [\"float32\"], \"outputs\": [\"energy\", \"virial\", \"atom_energies\", \"parameter_derivatives\"], \"triclinic\": true, "
           "\"cuda_graph_safe\": false, \"multi_context_safe\": true}";
}

molink_status molink_module_check_status(molink_module* m, char* msg, size_t n) {
    if (!m) return MOLINK_ERR_INVALID_ARG;
    if (msg && n) msg[0] = 0;
    if (m->enqueues == 0) return MOLINK_OK;
    CtxGuard guard;
    cuCtxSetCurrent(m->create_ctx);
    if (cuEventSynchronize(m->ev_flag) != CUDA_SUCCESS) {
        if (msg && n) std::snprintf(msg, n, "cuEventSynchronize failed on the overflow-flag event");
        return MOLINK_ERR_DEVICE;
    }
    if (*m->h_flag == 0) return MOLINK_OK;
    if (msg && n) std::snprintf(msg, n, "%s", overflow_text(m).c_str());
    return MOLINK_ERR_CONTRACT;
}

// 2026-12-16(MOLINK PLAN 底座 TODO P1.1 补):只查 config.tag == tag 的实例(tag 为空指针 = 全部)。
int molink_jax_mlp_check_overflow_tag(const char* tag, char* msg, size_t n) {
    std::lock_guard<std::mutex> lk(g_live_mu);
    int bad = 0;
    std::string text;
    CtxGuard guard;
    for (molink_module* m : g_live) {
        if (m->enqueues == 0) continue;
        if (tag != nullptr && m->tag != tag) continue;
        cuCtxSetCurrent(m->create_ctx);
        if (cuEventSynchronize(m->ev_flag) != CUDA_SUCCESS) {
            if (msg && n) std::snprintf(msg, n, "cuEventSynchronize failed on the overflow-flag event");
            return -1;
        }
        if (*m->h_flag != 0) {
            bad++;
            if (text.empty()) text = overflow_text(m);
        }
    }
    if (msg && n) std::snprintf(msg, n, "%s", text.c_str());
    return bad;
}

}  // extern "C"
