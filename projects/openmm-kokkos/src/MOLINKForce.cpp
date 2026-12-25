#include "MOLINKForce.h"
#include "MOLINKForceImpl.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <cmath>
#include <map>

using namespace OpenMM;

namespace {

struct BackendInfo {
    std::vector<std::string> parameters;
    std::vector<MOLINKTask> tasks;  // 顺序即后端手写的执行顺序
    std::vector<MOLINKGlobalSlot> globals;
    bool instanceParameters;  // true("abi.module"): 每粒子参数与全局槽由实例声明、由模块核对; 表里两者为空
};

// 后端名 -> 每粒子参数名 + 任务声明 + 全局参数槽。将来改由契约 manifest 提供(docs/MERGE_KOKKOS_PLAN.md §3.1)。
// 任务的读写集须与 backends/ 里对应 launchTask 的实现一致(M4, §3.3); 读集按最宽情形写(含 mixed 的 posqCorrection)。
const std::map<std::string, BackendInfo>& backendTable() {
    static const std::map<std::string, BackendInfo> table = {
        {"kokkos.restraint",
         {{"k", "x0", "y0", "z0"},
          {{"kokkos.restraint/restraint", "compute",
            {"openmm/posq", "openmm/posqCorrection", "openmm/atomIndex", "molink/params"},
            {"openmm/forces", "openmm/energy"}}},
          {{"scale", 1.0}},
          false}},
        {"abi.tool_s",
         {{"x0", "y0", "z0"},
          {{"abi.tool_s/gather", "compute",
            {"openmm/posq", "openmm/posqCorrection", "openmm/atomIndex"},
            {"abi.tool_s/pos"}},
           {"abi.tool_s/module", "external",
            {"abi.tool_s/pos", "molink/params"},
            {"abi.tool_s/forces", "abi.tool_s/energy"}},
           {"abi.tool_s/scatter", "compute",
            {"abi.tool_s/forces", "abi.tool_s/energy", "openmm/atomIndex"},
            {"openmm/forces", "openmm/energy"}}},
          {},
          false}},
        {"abi.module",
         {{},
          {{"abi.module/gather", "compute",
            {"openmm/posq", "openmm/posqCorrection", "openmm/atomIndex"},
            {"abi.module/pos"}},
           {"abi.module/module", "external",
            {"abi.module/pos", "molink/params", "molink/globals"},
            {"abi.module/forces", "abi.module/energy"}},
           {"abi.module/scatter", "compute",
            {"abi.module/forces", "abi.module/energy", "openmm/atomIndex"},
            {"openmm/forces", "openmm/energy"}}},
          {},
          true}},
    };
    return table;
}

const BackendInfo& backendInfo(const std::string& backend) {
    auto it = backendTable().find(backend);
    if (it == backendTable().end())
        throw OpenMMException("MOLINKForce: unknown backend '" + backend + "'");
    return it->second;
}

} // namespace

std::vector<std::string> MOLINKForce::getBackendParameterNames(const std::string& backend) {
    return backendInfo(backend).parameters;
}

std::vector<MOLINKTask> MOLINKForce::getBackendTasks(const std::string& backend) {
    return backendInfo(backend).tasks;
}

std::vector<MOLINKGlobalSlot> MOLINKForce::getBackendGlobalSlots(const std::string& backend) {
    return backendInfo(backend).globals;
}

const MOLINKForce::ModuleData& MOLINKForce::mod(int module) const {
    if (module < 0 || module >= (int) modules.size())
        throw OpenMMException("MOLINKForce: module index " + std::to_string(module) + " out of range (" +
                              std::to_string(modules.size()) + " module(s))");
    return modules[module];
}

MOLINKForce::ModuleData& MOLINKForce::modw(int module) {
    return const_cast<ModuleData&>(mod(module));
}

int MOLINKForce::addModule(const std::string& library, const std::string& config) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: addModule is only for 'abi.module'");
    if (library.empty())
        throw OpenMMException("MOLINKForce: addModule needs the path of the module .so");
    ModuleData m;
    m.library = library;
    m.config = config;
    modules.push_back(m);
    return (int) modules.size() - 1;
}

int MOLINKForce::addGlobalParameter(const std::string& name, double defaultValue, int module) {
    const BackendInfo& info = backendInfo(backend);
    const std::vector<MOLINKGlobalSlot>& slots = info.globals;
    ModuleData& m = modw(module);
    if (!info.instanceParameters && m.globalNames.size() >= slots.size())
        throw OpenMMException("MOLINKForce: backend '" + backend + "' has " + std::to_string(slots.size()) +
                              " global parameter slot(s), all already bound");
    m.globalNames.push_back(name);
    m.globalDefaults.push_back(defaultValue);
    return (int) m.globalNames.size() - 1;
}

void MOLINKForce::checkGlobalIndex(int index, const ModuleData& m) const {
    if (index < 0 || index >= (int) m.globalNames.size())
        throw OpenMMException("MOLINKForce: global parameter index out of range");
}

const std::string& MOLINKForce::getGlobalParameterName(int index, int module) const {
    const ModuleData& m = mod(module);
    checkGlobalIndex(index, m);
    return m.globalNames[index];
}

double MOLINKForce::getGlobalParameterDefaultValue(int index, int module) const {
    const ModuleData& m = mod(module);
    checkGlobalIndex(index, m);
    return m.globalDefaults[index];
}

void MOLINKForce::setGlobalParameterDefaultValue(int index, double defaultValue, int module) {
    ModuleData& m = modw(module);
    checkGlobalIndex(index, m);
    m.globalDefaults[index] = defaultValue;
}

std::vector<int> MOLINKForce::resolveExecutionOrder() const {
    std::vector<int> order;
    if (executionOrder.empty())
        return order;
    const std::vector<MOLINKTask>& tasks = backendInfo(backend).tasks;
    std::vector<bool> used(tasks.size(), false);
    for (const std::string& id : executionOrder) {
        auto it = std::find_if(tasks.begin(), tasks.end(), [&](const MOLINKTask& t) { return t.id == id; });
        if (it == tasks.end())
            throw OpenMMException("MOLINKForce: execution order names unknown task '" + id + "' for backend '" + backend + "'");
        int index = (int) (it - tasks.begin());
        if (used[index])
            throw OpenMMException("MOLINKForce: execution order lists task '" + id + "' twice");
        used[index] = true;
        order.push_back(index);
    }
    for (size_t i = 0; i < tasks.size(); ++i)
        if (!used[i])
            throw OpenMMException("MOLINKForce: execution order misses task '" + tasks[i].id + "'");
    // 同一步内的 RAW: 任务读的 buffer 若有别的任务写, 写者必须排在前面。
    for (size_t pos = 0; pos < order.size(); ++pos) {
        const MOLINKTask& reader = tasks[order[pos]];
        for (size_t later = pos + 1; later < order.size(); ++later) {
            const MOLINKTask& writer = tasks[order[later]];
            for (const std::string& b : reader.reads)
                if (std::find(writer.writes.begin(), writer.writes.end(), b) != writer.writes.end())
                    throw OpenMMException("MOLINKForce: execution order runs '" + reader.id + "' before '" + writer.id +
                                          "', which writes '" + b + "' that it reads");
        }
    }
    return order;
}

MOLINKForce::MOLINKForce(const std::string& backendName) : backend(backendName), periodic(false), modules(1) {
    modules[0].perParticleNames = getBackendParameterNames(backendName);
    modules[0].numParams = (int) modules[0].perParticleNames.size();
}

const std::string& MOLINKForce::getPerParticleParameterName(int index, int module) const {
    const ModuleData& m = mod(module);
    if (index < 0 || index >= m.numParams)
        throw OpenMMException("MOLINKForce: per-particle parameter index out of range");
    return m.perParticleNames[index];
}

int MOLINKForce::addPerParticleParameter(const std::string& name, int module) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: backend '" + backend + "' has fixed per-particle parameters; "
                              "addPerParticleParameter is only for 'abi.module'");
    ModuleData& m = modw(module);
    if (!m.values.empty())
        throw OpenMMException("MOLINKForce: addPerParticleParameter must be called before addParticle");
    m.perParticleNames.push_back(name);
    return m.numParams++;
}

int MOLINKForce::addTable(const std::string& name, const std::vector<int>& shape, int module) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: addTable is only for 'abi.module'");
    ModuleData& m = modw(module);
    size_t size = shape.empty() ? 0 : 1;
    for (int n : shape) {
        if (n <= 0)
            throw OpenMMException("MOLINKForce: table '" + name + "' has a non-positive dimension");
        size *= (size_t) n;
    }
    if (size == 0)
        throw OpenMMException("MOLINKForce: table '" + name + "' needs at least one dimension");
    m.tableNames.push_back(name);
    m.tableShapes.push_back(shape);
    m.tableValues.push_back(std::vector<double>(size, 0.0));
    return (int) m.tableNames.size() - 1;
}

static void checkTableIndex(int index, int numTables) {
    if (index < 0 || index >= numTables)
        throw OpenMMException("MOLINKForce: table index out of range");
}

const std::string& MOLINKForce::getTableName(int index, int module) const {
    const ModuleData& m = mod(module);
    checkTableIndex(index, (int) m.tableNames.size());
    return m.tableNames[index];
}

const std::vector<int>& MOLINKForce::getTableShape(int index, int module) const {
    const ModuleData& m = mod(module);
    checkTableIndex(index, (int) m.tableNames.size());
    return m.tableShapes[index];
}

void MOLINKForce::setTableValues(int index, const std::vector<double>& values, int module) {
    ModuleData& m = modw(module);
    checkTableIndex(index, (int) m.tableNames.size());
    if (values.size() != m.tableValues[index].size())
        throw OpenMMException("MOLINKForce: table '" + m.tableNames[index] + "' expects " +
                              std::to_string(m.tableValues[index].size()) + " values, got " + std::to_string(values.size()));
    m.tableValues[index] = values;
}

void MOLINKForce::setTableValuesRange(int index, int offset, const std::vector<double>& values, int module) {
    ModuleData& m = modw(module);
    checkTableIndex(index, (int) m.tableNames.size());
    std::vector<double>& t = m.tableValues[index];
    if (offset < 0 || (size_t) offset > t.size() || values.size() > t.size() - (size_t) offset)
        throw OpenMMException("MOLINKForce: table '" + m.tableNames[index] + "' has " + std::to_string(t.size()) +
                              " values; cannot write " + std::to_string(values.size()) + " at offset " + std::to_string(offset));
    std::copy(values.begin(), values.end(), t.begin() + offset);
}

const std::vector<double>& MOLINKForce::getTableValuesRef(int index, int module) const {
    const ModuleData& m = mod(module);
    checkTableIndex(index, (int) m.tableNames.size());
    return m.tableValues[index];
}

void MOLINKForce::getTableValues(int index, std::vector<double>& values, int module) const {
    const ModuleData& m = mod(module);
    checkTableIndex(index, (int) m.tableNames.size());
    values = m.tableValues[index];
}

int MOLINKForce::addNeighborList(const std::string& name, const std::vector<int>& groupA, const std::vector<int>& groupB,
                                 double dMax, int module) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: addNeighborList is only for 'abi.module'");
    ModuleData& m = modw(module);
    if (!(dMax > 0.0) || !std::isfinite(dMax))
        throw OpenMMException("MOLINKForce: neighbor list '" + name + "' needs a positive finite d_max");
    if (groupA.empty())
        throw OpenMMException("MOLINKForce: neighbor list '" + name + "' has an empty group A");
    for (const std::vector<int>* g : {&groupA, &groupB}) {
        std::vector<int> sorted(*g);
        std::sort(sorted.begin(), sorted.end());
        if (!sorted.empty() && sorted.front() < 0)
            throw OpenMMException("MOLINKForce: neighbor list '" + name + "' has a negative atom index");
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw OpenMMException("MOLINKForce: neighbor list '" + name + "' repeats an atom within a group");
    }
    m.neighborNames.push_back(name);
    m.neighborGroupA.push_back(groupA);
    m.neighborGroupB.push_back(groupB);
    m.neighborCutoffs.push_back(dMax);
    m.neighborCapacities.push_back(0);
    return (int) m.neighborNames.size() - 1;
}

static void checkNeighborIndex(int index, int numLists) {
    if (index < 0 || index >= numLists)
        throw OpenMMException("MOLINKForce: neighbor list index out of range");
}

const std::string& MOLINKForce::getNeighborListName(int index, int module) const {
    const ModuleData& m = mod(module);
    checkNeighborIndex(index, (int) m.neighborNames.size());
    return m.neighborNames[index];
}

const std::vector<int>& MOLINKForce::getNeighborListGroupA(int index, int module) const {
    const ModuleData& m = mod(module);
    checkNeighborIndex(index, (int) m.neighborNames.size());
    return m.neighborGroupA[index];
}

const std::vector<int>& MOLINKForce::getNeighborListGroupB(int index, int module) const {
    const ModuleData& m = mod(module);
    checkNeighborIndex(index, (int) m.neighborNames.size());
    return m.neighborGroupB[index];
}

double MOLINKForce::getNeighborListCutoff(int index, int module) const {
    const ModuleData& m = mod(module);
    checkNeighborIndex(index, (int) m.neighborNames.size());
    return m.neighborCutoffs[index];
}

void MOLINKForce::setNeighborListInitialCapacity(int index, int pairs, int module) {
    ModuleData& m = modw(module);
    checkNeighborIndex(index, (int) m.neighborNames.size());
    if (pairs < 0)
        throw OpenMMException("MOLINKForce: neighbor list capacity must be >= 0 (0 = automatic)");
    m.neighborCapacities[index] = pairs;
}

int MOLINKForce::getNeighborListInitialCapacity(int index, int module) const {
    const ModuleData& m = mod(module);
    checkNeighborIndex(index, (int) m.neighborNames.size());
    return m.neighborCapacities[index];
}

// ---- 模块间共享缓冲与依赖图(2026-12-16, docs/MODULE_DATAFLOW_DESIGN.md, P3.1 / P3.2)

static long long sharedElementBytes(const std::string& dtype) {
    if (dtype == "float32" || dtype == "int32")
        return 4;
    if (dtype == "float64")
        return 8;
    if (dtype == "uint8")
        return 1;
    return 0;
}

int MOLINKForce::findSharedBuffer(const std::string& name) const {
    for (size_t i = 0; i < sharedBuffers.size(); ++i)
        if (sharedBuffers[i].name == name)
            return (int) i;
    return -1;
}

int MOLINKForce::addSharedBuffer(const std::string& name, const std::string& dtype, long long count) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: addSharedBuffer is only for 'abi.module'");
    static const char* standard[] = {"positions", "forces", "energy", "globals", "particle_params", "box", "tables",
                                     "neighbor_pairs", "neighbor_counts"};
    if (name.empty())
        throw OpenMMException("MOLINKForce: a shared buffer needs a name");
    for (const char* s : standard)
        if (name == s)
            throw OpenMMException("MOLINKForce: shared buffer '" + name + "' has the name of a standard buffer");
    if (findSharedBuffer(name) >= 0)
        throw OpenMMException("MOLINKForce: shared buffer '" + name + "' is declared twice");
    if (sharedElementBytes(dtype) == 0)
        throw OpenMMException("MOLINKForce: shared buffer '" + name + "': dtype '" + dtype +
                              "' is not one of float32, float64, int32, uint8");
    if (count < 1)
        throw OpenMMException("MOLINKForce: shared buffer '" + name + "' needs count >= 1");
    sharedBuffers.push_back({name, dtype, count});
    return (int) sharedBuffers.size() - 1;
}

static void checkSharedIndex(int index, int n) {
    if (index < 0 || index >= n)
        throw OpenMMException("MOLINKForce: shared buffer index out of range");
}

const std::string& MOLINKForce::getSharedBufferName(int index) const {
    checkSharedIndex(index, (int) sharedBuffers.size());
    return sharedBuffers[index].name;
}

const std::string& MOLINKForce::getSharedBufferType(int index) const {
    checkSharedIndex(index, (int) sharedBuffers.size());
    return sharedBuffers[index].dtype;
}

long long MOLINKForce::getSharedBufferCount(int index) const {
    checkSharedIndex(index, (int) sharedBuffers.size());
    return sharedBuffers[index].count;
}

long long MOLINKForce::getSharedBufferBytes(int index) const {
    checkSharedIndex(index, (int) sharedBuffers.size());
    return sharedElementBytes(sharedBuffers[index].dtype) * sharedBuffers[index].count;
}

void MOLINKForce::addModuleOutput(const std::string& name, int module) {
    ModuleData& m = modw(module);
    if (findSharedBuffer(name) < 0)
        throw OpenMMException("MOLINKForce: module " + std::to_string(module) + " output '" + name +
                              "' is not a declared shared buffer (addSharedBuffer first)");
    for (const std::vector<std::string>* v : {&m.outputs, &m.inputs})
        if (std::find(v->begin(), v->end(), name) != v->end())
            throw OpenMMException("MOLINKForce: module " + std::to_string(module) + " already " +
                                  (v == &m.outputs ? "writes" : "reads") + " shared buffer '" + name + "'");
    m.outputs.push_back(name);
}

void MOLINKForce::addModuleInput(const std::string& name, int module) {
    ModuleData& m = modw(module);
    if (findSharedBuffer(name) < 0)
        throw OpenMMException("MOLINKForce: module " + std::to_string(module) + " input '" + name +
                              "' is not a declared shared buffer (addSharedBuffer first)");
    for (const std::vector<std::string>* v : {&m.outputs, &m.inputs})
        if (std::find(v->begin(), v->end(), name) != v->end())
            throw OpenMMException("MOLINKForce: module " + std::to_string(module) + " already " +
                                  (v == &m.outputs ? "writes" : "reads") + " shared buffer '" + name + "'");
    m.inputs.push_back(name);
}

void MOLINKForce::setModuleProducesForces(int module, bool produces) {
    if (!backendInfo(backend).instanceParameters && !produces)
        throw OpenMMException("MOLINKForce: setModuleProducesForces is only for 'abi.module'");
    modw(module).producesForces = produces;
}

void MOLINKForce::setModuleWeight(int module, double weight) {
    if (!backendInfo(backend).instanceParameters && weight != 1.0)
        throw OpenMMException("MOLINKForce: setModuleWeight is only for 'abi.module'");
    if (!std::isfinite(weight))
        throw OpenMMException("MOLINKForce: the weight of module " + std::to_string(module) + " must be finite");
    modw(module).weight = weight;
}

void MOLINKForce::setModuleWeightParameter(int module, const std::string& name, double defaultValue) {
    if (!backendInfo(backend).instanceParameters && !name.empty())
        throw OpenMMException("MOLINKForce: setModuleWeightParameter is only for 'abi.module'");
    if (!std::isfinite(defaultValue))
        throw OpenMMException("MOLINKForce: the default of weight parameter '" + name + "' must be finite");
    ModuleData& m = modw(module);
    m.weightParameter = name;
    m.weightParameterDefault = name.empty() ? 1.0 : defaultValue;
}

bool MOLINKForce::hasModuleWeights() const {
    for (const ModuleData& m : modules)
        if (m.weight != 1.0 || !m.weightParameter.empty())
            return true;
    return false;
}

void MOLINKForce::setModuleObserveOnly(int module, bool observeOnly) {
    if (!backendInfo(backend).instanceParameters && observeOnly)
        throw OpenMMException("MOLINKForce: setModuleObserveOnly is only for 'abi.module'");
    modw(module).observeOnly = observeOnly;
}

int MOLINKForce::addStatistics(const std::string& name) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: addStatistics is only for 'abi.module'");
    for (const Statistics& s : statistics)
        if (s.name == name)
            throw OpenMMException("MOLINKForce: statistics '" + name + "' is declared twice");
    statistics.push_back({name, {}});
    return (int) statistics.size() - 1;
}

const MOLINKForce::Statistics& MOLINKForce::stat(int index) const {
    if (index < 0 || index >= (int) statistics.size())
        throw OpenMMException("MOLINKForce: statistics index " + std::to_string(index) + " out of range (" +
                              std::to_string(statistics.size()) + ")");
    return statistics[index];
}

const std::string& MOLINKForce::getStatisticsName(int index) const {
    return stat(index).name;
}

void MOLINKForce::addStatisticsTerm(int index, const std::vector<int>& members) {
    stat(index);
    if (members.empty())
        throw OpenMMException("MOLINKForce: a statistics term needs at least one module");
    for (size_t i = 0; i < members.size(); ++i) {
        mod(members[i]);
        if (std::find(members.begin(), members.begin() + i, members[i]) != members.begin() + i)
            throw OpenMMException("MOLINKForce: module " + std::to_string(members[i]) + " is listed twice in a statistics term");
    }
    statistics[index].terms.push_back(members);
}

int MOLINKForce::getNumStatisticsTerms(int index) const {
    return (int) stat(index).terms.size();
}

const std::vector<int>& MOLINKForce::getStatisticsTerm(int index, int term) const {
    const Statistics& s = stat(index);
    if (term < 0 || term >= (int) s.terms.size())
        throw OpenMMException("MOLINKForce: statistics '" + s.name + "' has no term " + std::to_string(term));
    return s.terms[term];
}

// 权重、只观测与统计的一致性(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md §2、§4); getModuleOrder 调用。
void MOLINKForce::checkReduction() const {
    for (int m = 0; m < (int) modules.size(); ++m) {
        const ModuleData& d = modules[m];
        const bool weighted = d.weight != 1.0 || !d.weightParameter.empty();
        if (weighted && (d.observeOnly || !d.producesForces))
            throw OpenMMException("MOLINKForce: module " + std::to_string(m) + " has a weight, but it " +
                                  (d.observeOnly ? "is observe-only" : "gives no forces"));
        if (d.observeOnly)
            continue;
        for (const std::string& b : d.inputs)
            for (int p = 0; p < (int) modules.size(); ++p)
                if (modules[p].observeOnly && std::find(modules[p].outputs.begin(), modules[p].outputs.end(), b) != modules[p].outputs.end())
                    throw OpenMMException("MOLINKForce: module " + std::to_string(m) + " runs in every force evaluation, but reads "
                                          "shared buffer '" + b + "' of module " + std::to_string(p) + ", which is observe-only");
    }
    for (const Statistics& s : statistics) {
        if (s.terms.size() < 2)
            throw OpenMMException("MOLINKForce: statistics '" + s.name + "' needs at least 2 terms, it has " +
                                  std::to_string(s.terms.size()));
        for (const std::vector<int>& t : s.terms)
            for (int m : t)
                if (!modules[m].producesForces)
                    throw OpenMMException("MOLINKForce: statistics '" + s.name + "' lists module " + std::to_string(m) +
                                          ", which gives no forces");
    }
}

std::vector<int> MOLINKForce::getModuleOrder() const {
    checkReduction();
    const int K = (int) modules.size();
    std::map<std::string, int> producer;
    for (int m = 0; m < K; ++m)
        for (const std::string& b : modules[m].outputs) {
            auto it = producer.find(b);
            if (it != producer.end())
                throw OpenMMException("MOLINKForce: shared buffer '" + b + "' has two producers (modules " +
                                      std::to_string(it->second) + " and " + std::to_string(m) + ")");
            producer[b] = m;
        }
    std::vector<std::vector<int>> next(K);
    std::vector<int> indegree(K, 0);
    for (int m = 0; m < K; ++m)
        for (const std::string& b : modules[m].inputs) {
            auto it = producer.find(b);
            if (it == producer.end())
                throw OpenMMException("MOLINKForce: module " + std::to_string(m) + " reads shared buffer '" + b +
                                      "', which no module writes (addModuleOutput)");
            if (std::find(next[it->second].begin(), next[it->second].end(), m) == next[it->second].end()) {
                next[it->second].push_back(m);
                ++indegree[m];
            }
        }
    std::vector<int> order, ready;
    for (int m = 0; m < K; ++m)
        if (indegree[m] == 0)
            ready.push_back(m);
    while (!ready.empty()) {
        auto lowest = std::min_element(ready.begin(), ready.end());
        const int m = *lowest;
        ready.erase(lowest);
        order.push_back(m);
        for (int c : next[m])
            if (--indegree[c] == 0)
                ready.push_back(c);
    }
    if ((int) order.size() != K) {
        std::string cycle;
        for (int m = 0; m < K; ++m)
            if (indegree[m] > 0) {
                cycle += (cycle.empty() ? "" : ", ") + std::to_string(m) + " (reads";
                for (const std::string& b : modules[m].inputs)
                    cycle += " '" + b + "'";
                cycle += ")";
            }
        throw OpenMMException("MOLINKForce: the shared buffers form a cycle among modules " + cycle);
    }
    return order;
}

void MOLINKForce::checkIndex(int index, const ModuleData& m) const {
    if (index < 0 || m.numParams == 0 || index >= (int) (m.values.size() / m.numParams))
        throw OpenMMException("MOLINKForce: particle index out of range");
}

void MOLINKForce::checkSize(const std::vector<double>& parameters, const ModuleData& m) const {
    if ((int) parameters.size() != m.numParams)
        throw OpenMMException("MOLINKForce: backend '" + backend + "' expects " + std::to_string(m.numParams) +
                              " per-particle parameters, got " + std::to_string(parameters.size()));
}

int MOLINKForce::addParticle(const std::vector<double>& parameters, int module) {
    ModuleData& m = modw(module);
    checkSize(parameters, m);
    m.values.insert(m.values.end(), parameters.begin(), parameters.end());
    return getNumParticles(module) - 1;
}

void MOLINKForce::setParticleParameters(int index, const std::vector<double>& parameters, int module) {
    ModuleData& m = modw(module);
    checkIndex(index, m);
    checkSize(parameters, m);
    std::copy(parameters.begin(), parameters.end(), m.values.begin() + (size_t) index * m.numParams);
}

void MOLINKForce::getParticleParameters(int index, std::vector<double>& parameters, int module) const {
    const ModuleData& m = mod(module);
    checkIndex(index, m);
    parameters.assign(m.values.begin() + (size_t) index * m.numParams, m.values.begin() + (size_t) (index + 1) * m.numParams);
}

void MOLINKForce::setUsesPeriodicBoundaryConditions(bool periodicReference) {
    periodic = periodicReference;
}

bool MOLINKForce::usesPeriodicBoundaryConditions() const {
    return periodic;
}

void MOLINKForce::updateParametersInContext(Context& context) {
    dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).updateParametersInContext(getContextImpl(context));
}

std::vector<double> MOLINKForce::getModuleVirial(Context& context, int module) {
    mod(module);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleQuantity(getContextImpl(context), module, "virial");
}

std::vector<double> MOLINKForce::getModuleAtomEnergies(Context& context, int module) {
    mod(module);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context))
        .getModuleQuantity(getContextImpl(context), module, "atom_energies");
}

std::string MOLINKForce::getModuleStateFormat(Context& context, int module) {
    mod(module);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleState(getContextImpl(context), module, false).first;
}

std::string MOLINKForce::getModuleState(Context& context, int module) {
    mod(module);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleState(getContextImpl(context), module, true).second;
}

void MOLINKForce::setModuleState(Context& context, int module, const std::string& format, const std::string& data) {
    mod(module);
    dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).setModuleState(getContextImpl(context), module, format, data);
}

void MOLINKForce::addEnergyParameterDerivative(const std::string& name) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: addEnergyParameterDerivative is only for 'abi.module'");
    if (std::find(derivatives.begin(), derivatives.end(), name) == derivatives.end())
        derivatives.push_back(name);
}

const std::string& MOLINKForce::getEnergyParameterDerivativeName(int index) const {
    if (index < 0 || index >= (int) derivatives.size())
        throw OpenMMException("MOLINKForce: energy parameter derivative index " + std::to_string(index) + " out of range (" +
                              std::to_string(derivatives.size()) + ")");
    return derivatives[index];
}

bool MOLINKForce::needsParameterDerivatives(int module) const {
    const ModuleData& m = mod(module);
    if (!m.producesForces || m.observeOnly || m.config.find("\"grad_weight_globals\"") != std::string::npos)
        return false;
    for (const std::string& g : m.globalNames)
        if (std::find(derivatives.begin(), derivatives.end(), g) != derivatives.end())
            return true;
    return false;
}

std::vector<double> MOLINKForce::getModuleParameterDerivatives(Context& context, int module) {
    mod(module);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context))
        .getModuleQuantity(getContextImpl(context), module, "parameter_derivatives");
}

void MOLINKForce::observe(Context& context) {
    dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).observe(getContextImpl(context));
}

std::vector<double> MOLINKForce::getStatisticsDeviation(Context& context, int index) {
    stat(index);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleQuantity(getContextImpl(context), index, "deviation");
}

std::vector<double> MOLINKForce::getStatisticsMeanForces(Context& context, int index) {
    stat(index);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleQuantity(getContextImpl(context), index, "mean_forces");
}

std::vector<double> MOLINKForce::getModuleEnergies(Context& context) {
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleQuantity(getContextImpl(context), 0, "energies");
}

std::vector<double> MOLINKForce::getModuleForces(Context& context, int module) {
    mod(module);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleQuantity(getContextImpl(context), module, "forces");
}

std::string MOLINKForce::replaceModule(Context& context, int module, const std::string& library, const std::string& config) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: replaceModule is only for 'abi.module'");
    ModuleData& m = modw(module);
    const std::string oldLibrary = m.library, oldConfig = m.config;
    m.library = library;
    m.config = config;
    try {
        return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).replaceModule(getContextImpl(context), module);
    }
    catch (...) {
        m.library = oldLibrary;
        m.config = oldConfig;
        throw;
    }
}

int MOLINKForce::checkModuleStatuses(Context& context) {
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).checkModuleStatuses(getContextImpl(context));
}

std::string MOLINKForce::getModuleInfo(Context& context, int module) {
    mod(module);
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleInfo(getContextImpl(context), module);
}

std::string MOLINKForce::getModuleTimings(Context& context, bool reset) {
    return dynamic_cast<MOLINKForceImpl&>(getImplInContext(context)).getModuleTimings(getContextImpl(context), reset);
}

ForceImpl* MOLINKForce::createImpl() const {
    return new MOLINKForceImpl(*this);
}
