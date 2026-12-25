/* MOLINKForce 的 Python 包装(SWIG; docs/ABI_MODULE_LOADER_DESIGN.md §2.6 A, 用户 2026-11-03 定)。
 *
 * 做法同 openmm-torch: %import OpenMM 自己的 SWIG 声明, MOLINKForce 作为 OpenMM.Force 的子类暴露,
 * 可直接 system.addForce(f)(所有权交给 System, 同 OpenMM 其他 Force)。只在建 Force、设参数时经过本包装;
 * 每步算力全在 C++ / CUDA 里, 不回 Python。
 *
 * 用法:
 *   import openmm, molinkforce
 *   openmm.Platform.loadPluginsFromDirectory(<plugins 目录>)   # CUDA kernel 经插件目录装载
 *   f = molinkforce.MOLINKForce("abi.module")
 *   f.setModuleLibrary(path); f.setModuleConfig(json); f.addGlobalParameter("kappa", 200.0)
 *   system.addForce(f)
 */
%module molinkforce

%import(module="openmm") "swig/OpenMMSwigHeaders.i"

// OpenMM 的 typemaps.i(vector<double> 等输入)用到 numpy C API 与 isNumpyAvailable(); 后者在 OpenMM 自己的
// Python 构建里定义、没有随 swig/ 安装, 这里补上: 第一次用到时 import numpy, 没有 numpy 就退回普通序列。
%{
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

static bool isNumpyAvailable() {
    static bool initialized = false, available = false;
    if (!initialized) {
        initialized = true;
        available = _import_array() >= 0;
        if (!available)
            PyErr_Clear();
    }
    return available;
}
%}

%include "swig/typemaps.i"
%include <std_string.i>

%{
#include "MOLINKForce.h"
#include "OpenMM.h"
#include "OpenMMAmoeba.h"
#include "OpenMMDrude.h"
#include "openmm/RPMDIntegrator.h"
#include "openmm/RPMDMonteCarloBarostat.h"
%}

%exception {
    try {
        $action
    }
    catch (std::exception& e) {
        PyErr_SetString(PyExc_Exception, e.what());
        return NULL;
    }
}

%feature("autodoc", "1");

namespace OpenMM {

class MOLINKForce : public Force {
public:
    explicit MOLINKForce(const std::string& backend);
    const std::string& getBackend() const;

    // 多个模块(docs/MULTI_MODULE_FORCE_DESIGN.md §3.2): 下列方法最后一个参数 module 缺省 0。
    int addModule(const std::string& library, const std::string& config);
    int getNumModules() const;

    int getNumPerParticleParameters(int module = 0) const;
    const std::string& getPerParticleParameterName(int index, int module = 0) const;
    int addPerParticleParameter(const std::string& name, int module = 0);
    int addParticle(const std::vector<double>& parameters, int module = 0);
    void setParticleParameters(int index, const std::vector<double>& parameters, int module = 0);
    int getNumParticles(int module = 0) const;

    int addGlobalParameter(const std::string& name, double defaultValue, int module = 0);
    int getNumGlobalParameters(int module = 0) const;
    const std::string& getGlobalParameterName(int index, int module = 0) const;
    double getGlobalParameterDefaultValue(int index, int module = 0) const;
    void setGlobalParameterDefaultValue(int index, double defaultValue, int module = 0);

    void setUsesPeriodicBoundaryConditions(bool periodic);
    bool usesPeriodicBoundaryConditions() const;
    void setAsyncExecution(bool enable);
    bool getAsyncExecution() const;
    void setAsyncStreamHighPriority(bool enable);
    bool getAsyncStreamHighPriority() const;
    void setConcurrentModules(bool enable);
    bool getConcurrentModules() const;
    void setProfiling(bool enable);
    bool getProfiling() const;
    std::string getModuleTimings(OpenMM::Context& context, bool reset = false);
    void setReportVirial(bool enable);
    bool getReportVirial() const;
    void setReportAtomEnergies(bool enable);
    bool getReportAtomEnergies() const;
    void addEnergyParameterDerivative(const std::string& name);
    int getNumEnergyParameterDerivatives() const;
    const std::string& getEnergyParameterDerivativeName(int index) const;
    bool needsParameterDerivatives(int module) const;
    int checkModuleStatuses(OpenMM::Context& context);
    std::string replaceModule(OpenMM::Context& context, int module, const std::string& library, const std::string& config);
    std::string getModuleInfo(OpenMM::Context& context, int module = 0);
    std::string getModuleStateFormat(OpenMM::Context& context, int module);
    void setVariant(const std::string& name);
    const std::string& getVariant() const;
    void setModuleLibrary(const std::string& path);
    const std::string& getModuleLibrary(int module = 0) const;
    void setModuleConfig(const std::string& json, int module = 0);
    const std::string& getModuleConfig(int module = 0) const;

    int getNumTables(int module = 0) const;
    int getNumNeighborLists(int module = 0) const;
    const std::string& getNeighborListName(int index, int module = 0) const;
    double getNeighborListCutoff(int index, int module = 0) const;
    void setNeighborListInitialCapacity(int index, int pairs, int module = 0);
    int getNeighborListInitialCapacity(int index, int module = 0) const;
    const std::string& getTableName(int index, int module = 0) const;
    void setTableValues(int index, const std::vector<double>& values, int module = 0);
    void setTableValuesRange(int index, int offset, const std::vector<double>& values, int module = 0);

    void updateParametersInContext(OpenMM::Context& context);

    // 模块间共享缓冲与依赖图(docs/MODULE_DATAFLOW_DESIGN.md, P3.1 / P3.2)
    int addSharedBuffer(const std::string& name, const std::string& dtype, long long count);
    int getNumSharedBuffers() const;
    const std::string& getSharedBufferName(int index) const;
    const std::string& getSharedBufferType(int index) const;
    long long getSharedBufferCount(int index) const;
    long long getSharedBufferBytes(int index) const;
    void addModuleOutput(const std::string& name, int module);
    void addModuleInput(const std::string& name, int module);
    void setModuleProducesForces(int module, bool produces);
    bool getModuleProducesForces(int module) const;

    // Hamiltonian 组合与归约(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md)
    void setModuleWeight(int module, double weight);
    double getModuleWeight(int module) const;
    void setModuleWeightParameter(int module, const std::string& name, double defaultValue);
    const std::string& getModuleWeightParameter(int module) const;
    double getModuleWeightParameterDefault(int module) const;
    bool hasModuleWeights() const;
    void setModuleObserveOnly(int module, bool observeOnly);
    bool getModuleObserveOnly(int module) const;
    int addStatistics(const std::string& name);
    int getNumStatistics() const;
    const std::string& getStatisticsName(int index) const;
    int getNumStatisticsTerms(int index) const;
    void observe(OpenMM::Context& context);

    %extend {
        // 表(docs/ABI_MODULE_LOADER_DESIGN.md §2.9)。OpenMM 的 typemaps 不带 vector<int>, shape 在这里从序列转换。
        int addTable(const std::string& name, PyObject* shape, int module = 0) {
            PyObject* seq = PySequence_Fast(shape, "shape must be a sequence of ints");
            if (seq == NULL)
                throw OpenMM::OpenMMException("MOLINKForce.addTable: shape must be a sequence of ints");
            std::vector<int> dims;
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); ++i)
                dims.push_back((int) PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i)));
            Py_DECREF(seq);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                throw OpenMM::OpenMMException("MOLINKForce.addTable: shape must be a sequence of ints");
            }
            return self->addTable(name, dims, module);
        }

        // 邻居表(docs/NEIGHBOR_LIST_DESIGN.md)。groupB 传空序列 = groupA 内部的对。
        int addNeighborList(const std::string& name, PyObject* groupA, PyObject* groupB, double dMax, int module = 0) {
            std::vector<int> g[2];
            PyObject* src[2] = {groupA, groupB};
            for (int k = 0; k < 2; ++k) {
                PyObject* seq = PySequence_Fast(src[k], "atom groups must be sequences of ints");
                if (seq == NULL)
                    throw OpenMM::OpenMMException("MOLINKForce.addNeighborList: atom groups must be sequences of ints");
                for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); ++i)
                    g[k].push_back((int) PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i)));
                Py_DECREF(seq);
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    throw OpenMM::OpenMMException("MOLINKForce.addNeighborList: atom groups must be sequences of ints");
                }
            }
            return self->addNeighborList(name, g[0], g[1], dMax, module);
        }

        PyObject* getNeighborListGroupA(int index, int module = 0) const {
            const std::vector<int>& v = self->getNeighborListGroupA(index, module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyLong_FromLong(v[i]));
            return list;
        }

        PyObject* getNeighborListGroupB(int index, int module = 0) const {
            const std::vector<int>& v = self->getNeighborListGroupB(index, module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyLong_FromLong(v[i]));
            return list;
        }

        PyObject* getTableShape(int index, int module = 0) const {
            const std::vector<int>& dims = self->getTableShape(index, module);
            PyObject* list = PyList_New((Py_ssize_t) dims.size());
            for (size_t i = 0; i < dims.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyLong_FromLong(dims[i]));
            return list;
        }

        PyObject* getTableValues(int index, int module = 0) const {
            std::vector<double> v;
            self->getTableValues(index, v, module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(v[i]));
            return list;
        }

        // 每粒子参数, 返回 Python list(OpenMM 的 typemaps 不带 vector<double> 输出)。
        PyObject* getParticleParameters(int index, int module = 0) const {
            std::vector<double> p;
            self->getParticleParameters(index, p, module);
            PyObject* list = PyList_New((Py_ssize_t) p.size());
            for (size_t i = 0; i < p.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(p[i]));
            return list;
        }

        void addStatisticsTerm(int index, PyObject* modules) {
            PyObject* seq = PySequence_Fast(modules, "modules must be a sequence of ints");
            if (seq == NULL)
                throw OpenMM::OpenMMException("MOLINKForce.addStatisticsTerm: modules must be a sequence of ints");
            std::vector<int> v;
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); ++i)
                v.push_back((int) PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i)));
            Py_DECREF(seq);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                throw OpenMM::OpenMMException("MOLINKForce.addStatisticsTerm: modules must be a sequence of ints");
            }
            self->addStatisticsTerm(index, v);
        }

        PyObject* getStatisticsTerm(int index, int term) const {
            const std::vector<int>& v = self->getStatisticsTerm(index, term);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyLong_FromLong(v[i]));
            return list;
        }

        PyObject* getStatisticsDeviation(OpenMM::Context& context, int index) {
            std::vector<double> v = self->getStatisticsDeviation(context, index);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(v[i]));
            return list;
        }

        PyObject* getStatisticsMeanForces(OpenMM::Context& context, int index) {
            std::vector<double> v = self->getStatisticsMeanForces(context, index);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(v[i]));
            return list;
        }

        PyObject* getModuleEnergies(OpenMM::Context& context) {
            std::vector<double> v = self->getModuleEnergies(context);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(v[i]));
            return list;
        }

        PyObject* getModuleForces(OpenMM::Context& context, int module = 0) {
            std::vector<double> v = self->getModuleForces(context, module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(v[i]));
            return list;
        }

        // 最近一次力评估的维里(9 个, 行优先 dE/dh)/ 每原子能量(N 个)
        PyObject* getModuleVirial(OpenMM::Context& context, int module = 0) {
            std::vector<double> v = self->getModuleVirial(context, module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(v[i]));
            return list;
        }

        PyObject* getModuleAtomEnergies(OpenMM::Context& context, int module = 0) {
            std::vector<double> v = self->getModuleAtomEnergies(context, module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(v[i]));
            return list;
        }

        // 模块实例的内部状态(bytes)
        PyObject* getModuleState(OpenMM::Context& context, int module) {
            const std::string s = self->getModuleState(context, module);
            return PyBytes_FromStringAndSize(s.data(), (Py_ssize_t) s.size());
        }

        void setModuleState(OpenMM::Context& context, int module, const std::string& format, PyObject* data) {
            char* p = nullptr;
            Py_ssize_t n = 0;
            if (PyBytes_AsStringAndSize(data, &p, &n) != 0) {
                PyErr_Clear();
                throw OpenMM::OpenMMException("setModuleState: data must be bytes");
            }
            self->setModuleState(context, module, format, std::string(p, (size_t) n));
        }

        // ∂E/∂g(按该模块全局参数的顺序, 不乘权重)
        PyObject* getModuleParameterDerivatives(OpenMM::Context& context, int module = 0) {
            std::vector<double> v = self->getModuleParameterDerivatives(context, module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyFloat_FromDouble(v[i]));
            return list;
        }

        PyObject* getModuleOutputs(int module) const {
            const std::vector<std::string>& v = self->getModuleOutputs(module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyUnicode_FromString(v[i].c_str()));
            return list;
        }

        PyObject* getModuleInputs(int module) const {
            const std::vector<std::string>& v = self->getModuleInputs(module);
            PyObject* list = PyList_New((Py_ssize_t) v.size());
            for (size_t i = 0; i < v.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyUnicode_FromString(v[i].c_str()));
            return list;
        }

        // 依赖图的执行顺序(模块下标); 不合法抛异常(点名缓冲与模块)。
        PyObject* getModuleOrder() const {
            std::vector<int> order = self->getModuleOrder();
            PyObject* list = PyList_New((Py_ssize_t) order.size());
            for (size_t i = 0; i < order.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyLong_FromLong(order[i]));
            return list;
        }

        // M4 执行顺序(docs/MERGE_KOKKOS_PLAN.md §3.3): 任务 id 的序列; 合法性在建 Context 时检查。
        void setExecutionOrder(PyObject* taskIds) {
            PyObject* seq = PySequence_Fast(taskIds, "task ids must be a sequence of str");
            if (seq == NULL)
                throw OpenMM::OpenMMException("MOLINKForce.setExecutionOrder: task ids must be a sequence of str");
            std::vector<std::string> ids;
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq); ++i) {
                const char* id = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(seq, i));
                if (id == NULL) {
                    Py_DECREF(seq);
                    PyErr_Clear();
                    throw OpenMM::OpenMMException("MOLINKForce.setExecutionOrder: task ids must be a sequence of str");
                }
                ids.push_back(id);
            }
            Py_DECREF(seq);
            self->setExecutionOrder(ids);
        }

        PyObject* getExecutionOrder() const {
            const std::vector<std::string>& ids = self->getExecutionOrder();
            PyObject* list = PyList_New((Py_ssize_t) ids.size());
            for (size_t i = 0; i < ids.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyUnicode_FromString(ids[i].c_str()));
            return list;
        }

        PyObject* resolveExecutionOrder() const {
            std::vector<int> order = self->resolveExecutionOrder();
            PyObject* list = PyList_New((Py_ssize_t) order.size());
            for (size_t i = 0; i < order.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyLong_FromLong(order[i]));
            return list;
        }

        // 后端表的查询(静态): 每粒子参数名、全局槽 (名字, 默认值)、任务 {id, kind, reads, writes}。
        static PyObject* getBackendParameterNames(const std::string& backend) {
            std::vector<std::string> names = OpenMM::MOLINKForce::getBackendParameterNames(backend);
            PyObject* list = PyList_New((Py_ssize_t) names.size());
            for (size_t i = 0; i < names.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, PyUnicode_FromString(names[i].c_str()));
            return list;
        }

        static PyObject* getBackendGlobalSlots(const std::string& backend) {
            std::vector<OpenMM::MOLINKGlobalSlot> slots = OpenMM::MOLINKForce::getBackendGlobalSlots(backend);
            PyObject* list = PyList_New((Py_ssize_t) slots.size());
            for (size_t i = 0; i < slots.size(); ++i)
                PyList_SET_ITEM(list, (Py_ssize_t) i, Py_BuildValue("(sd)", slots[i].name.c_str(), slots[i].defaultValue));
            return list;
        }

        static PyObject* getBackendTasks(const std::string& backend) {
            std::vector<OpenMM::MOLINKTask> tasks = OpenMM::MOLINKForce::getBackendTasks(backend);
            PyObject* list = PyList_New((Py_ssize_t) tasks.size());
            for (size_t i = 0; i < tasks.size(); ++i) {
                PyObject* reads = PyList_New((Py_ssize_t) tasks[i].reads.size());
                for (size_t j = 0; j < tasks[i].reads.size(); ++j)
                    PyList_SET_ITEM(reads, (Py_ssize_t) j, PyUnicode_FromString(tasks[i].reads[j].c_str()));
                PyObject* writes = PyList_New((Py_ssize_t) tasks[i].writes.size());
                for (size_t j = 0; j < tasks[i].writes.size(); ++j)
                    PyList_SET_ITEM(writes, (Py_ssize_t) j, PyUnicode_FromString(tasks[i].writes[j].c_str()));
                PyList_SET_ITEM(list, (Py_ssize_t) i, Py_BuildValue("{s:s,s:s,s:N,s:N}", "id", tasks[i].id.c_str(),
                                                                    "kind", tasks[i].kind.c_str(), "reads", reads,
                                                                    "writes", writes));
            }
            return list;
        }

        // 从 system.getForce(i) 拿回来的 Force 转回 MOLINKForce(同 openmm-torch 的 cast / isinstance)。
        static OpenMM::MOLINKForce& cast(OpenMM::Force& force) {
            return dynamic_cast<OpenMM::MOLINKForce&>(force);
        }

        static bool isinstance(OpenMM::Force& force) {
            return dynamic_cast<OpenMM::MOLINKForce*>(&force) != NULL;
        }
    }
};

} // namespace OpenMM
