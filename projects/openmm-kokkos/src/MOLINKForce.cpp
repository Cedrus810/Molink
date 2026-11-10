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

int MOLINKForce::addGlobalParameter(const std::string& name, double defaultValue) {
    const BackendInfo& info = backendInfo(backend);
    const std::vector<MOLINKGlobalSlot>& slots = info.globals;
    if (!info.instanceParameters && globalNames.size() >= slots.size())
        throw OpenMMException("MOLINKForce: backend '" + backend + "' has " + std::to_string(slots.size()) +
                              " global parameter slot(s), all already bound");
    globalNames.push_back(name);
    globalDefaults.push_back(defaultValue);
    return (int) globalNames.size() - 1;
}

void MOLINKForce::checkGlobalIndex(int index) const {
    if (index < 0 || index >= getNumGlobalParameters())
        throw OpenMMException("MOLINKForce: global parameter index out of range");
}

const std::string& MOLINKForce::getGlobalParameterName(int index) const {
    checkGlobalIndex(index);
    return globalNames[index];
}

double MOLINKForce::getGlobalParameterDefaultValue(int index) const {
    checkGlobalIndex(index);
    return globalDefaults[index];
}

void MOLINKForce::setGlobalParameterDefaultValue(int index, double defaultValue) {
    checkGlobalIndex(index);
    globalDefaults[index] = defaultValue;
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

MOLINKForce::MOLINKForce(const std::string& backendName) :
    backend(backendName), numParams((int) getBackendParameterNames(backendName).size()), periodic(false),
    perParticleNames(getBackendParameterNames(backendName)) {
}

const std::string& MOLINKForce::getPerParticleParameterName(int index) const {
    if (index < 0 || index >= numParams)
        throw OpenMMException("MOLINKForce: per-particle parameter index out of range");
    return perParticleNames[index];
}

int MOLINKForce::addPerParticleParameter(const std::string& name) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: backend '" + backend + "' has fixed per-particle parameters; "
                              "addPerParticleParameter is only for 'abi.module'");
    if (!values.empty())
        throw OpenMMException("MOLINKForce: addPerParticleParameter must be called before addParticle");
    perParticleNames.push_back(name);
    return numParams++;
}

int MOLINKForce::addTable(const std::string& name, const std::vector<int>& shape) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: addTable is only for 'abi.module'");
    size_t size = shape.empty() ? 0 : 1;
    for (int n : shape) {
        if (n <= 0)
            throw OpenMMException("MOLINKForce: table '" + name + "' has a non-positive dimension");
        size *= (size_t) n;
    }
    if (size == 0)
        throw OpenMMException("MOLINKForce: table '" + name + "' needs at least one dimension");
    tableNames.push_back(name);
    tableShapes.push_back(shape);
    tableValues.push_back(std::vector<double>(size, 0.0));
    return (int) tableNames.size() - 1;
}

static void checkTableIndex(int index, int numTables) {
    if (index < 0 || index >= numTables)
        throw OpenMMException("MOLINKForce: table index out of range");
}

const std::string& MOLINKForce::getTableName(int index) const {
    checkTableIndex(index, getNumTables());
    return tableNames[index];
}

const std::vector<int>& MOLINKForce::getTableShape(int index) const {
    checkTableIndex(index, getNumTables());
    return tableShapes[index];
}

void MOLINKForce::setTableValues(int index, const std::vector<double>& values) {
    checkTableIndex(index, getNumTables());
    if (values.size() != tableValues[index].size())
        throw OpenMMException("MOLINKForce: table '" + tableNames[index] + "' expects " +
                              std::to_string(tableValues[index].size()) + " values, got " + std::to_string(values.size()));
    tableValues[index] = values;
}

void MOLINKForce::getTableValues(int index, std::vector<double>& values) const {
    checkTableIndex(index, getNumTables());
    values = tableValues[index];
}

int MOLINKForce::addNeighborList(const std::string& name, const std::vector<int>& groupA, const std::vector<int>& groupB,
                                 double dMax) {
    if (!backendInfo(backend).instanceParameters)
        throw OpenMMException("MOLINKForce: addNeighborList is only for 'abi.module'");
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
    neighborNames.push_back(name);
    neighborGroupA.push_back(groupA);
    neighborGroupB.push_back(groupB);
    neighborCutoffs.push_back(dMax);
    neighborCapacities.push_back(0);
    return (int) neighborNames.size() - 1;
}

static void checkNeighborIndex(int index, int numLists) {
    if (index < 0 || index >= numLists)
        throw OpenMMException("MOLINKForce: neighbor list index out of range");
}

const std::string& MOLINKForce::getNeighborListName(int index) const {
    checkNeighborIndex(index, getNumNeighborLists());
    return neighborNames[index];
}

const std::vector<int>& MOLINKForce::getNeighborListGroupA(int index) const {
    checkNeighborIndex(index, getNumNeighborLists());
    return neighborGroupA[index];
}

const std::vector<int>& MOLINKForce::getNeighborListGroupB(int index) const {
    checkNeighborIndex(index, getNumNeighborLists());
    return neighborGroupB[index];
}

double MOLINKForce::getNeighborListCutoff(int index) const {
    checkNeighborIndex(index, getNumNeighborLists());
    return neighborCutoffs[index];
}

void MOLINKForce::setNeighborListInitialCapacity(int index, int pairs) {
    checkNeighborIndex(index, getNumNeighborLists());
    if (pairs < 0)
        throw OpenMMException("MOLINKForce: neighbor list capacity must be >= 0 (0 = automatic)");
    neighborCapacities[index] = pairs;
}

int MOLINKForce::getNeighborListInitialCapacity(int index) const {
    checkNeighborIndex(index, getNumNeighborLists());
    return neighborCapacities[index];
}

void MOLINKForce::checkIndex(int index) const {
    if (index < 0 || index >= getNumParticles())
        throw OpenMMException("MOLINKForce: particle index out of range");
}

void MOLINKForce::checkSize(const std::vector<double>& parameters) const {
    if ((int) parameters.size() != numParams)
        throw OpenMMException("MOLINKForce: backend '" + backend + "' expects " + std::to_string(numParams) +
                              " per-particle parameters, got " + std::to_string(parameters.size()));
}

int MOLINKForce::addParticle(const std::vector<double>& parameters) {
    checkSize(parameters);
    values.insert(values.end(), parameters.begin(), parameters.end());
    return getNumParticles() - 1;
}

void MOLINKForce::setParticleParameters(int index, const std::vector<double>& parameters) {
    checkIndex(index);
    checkSize(parameters);
    std::copy(parameters.begin(), parameters.end(), values.begin() + (size_t) index * numParams);
}

void MOLINKForce::getParticleParameters(int index, std::vector<double>& parameters) const {
    checkIndex(index);
    parameters.assign(values.begin() + (size_t) index * numParams, values.begin() + (size_t) (index + 1) * numParams);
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

ForceImpl* MOLINKForce::createImpl() const {
    return new MOLINKForceImpl(*this);
}
