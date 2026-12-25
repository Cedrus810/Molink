#ifndef OPENMM_MOLINK_MOLINKFORCE_H_
#define OPENMM_MOLINK_MOLINKFORCE_H_

/* MOLINKForce: MOLINK 的 OpenMM 插件 Force(由 KokkosForce 推广, docs/MERGE_KOKKOS_PLAN.md §3.1 M2)。
 *
 * 公共层(本 Force + MOLINKForceImpl + 各平台 CalcMOLINKForceKernel)负责接 OpenMM:
 * 零拷贝坐标 / atomIndex、2^32 定点力缓冲、能量缓冲、参数上传、force group、checkpoint。
 * "算什么"由后端决定, 按名字选择; 每个后端规定每粒子参数的个数与含义(getBackendParameterNames)。
 *
 * 已有后端:
 *   "kokkos.restraint"  每粒子谐和位置约束, 参数 (k, x0, y0, z0):
 *                       U = sum_i 0.5 k_i |D_i|^2, D_i = x_i - x0_i(可选最小镜像), k_i <= 0 表示不受约束。
 *   "abi.tool_s"        Tool S C ABI 模块(sdk/examples/tool_s, abi.h), 参数 (x0, y0, z0), k 由模块固定(100);
 *                       须用 setModuleLibrary() 指定模块 .so。仅 CUDA 平台。周期体系里模块拿到的是未折回的坐标
 *                       (与 getState(Positions) 相同), 不做最小镜像; setUsesPeriodicBoundaryConditions(true) 报错。
 *   "abi.module"        通用 C ABI 模块(docs/ABI_MODULE_LOADER_DESIGN.md)。每粒子参数与全局参数由实例声明
 *                       (addPerParticleParameter / addGlobalParameter), 个数与含义由模块在 create 时核对;
 *                       实例配置经 setModuleConfig(JSON) 交给 molink_module_create(§2.4); 每次力评估绑定 §2.3 的
 *                       标准缓冲区(positions / forces / energy / globals / particle_params / box)。仅 CUDA 平台。
 *
 * 粒子表按 system 粒子索引对齐: 第 i 个 addParticle 对应 system 粒子 i; 表外的粒子参数全为 0。
 *
 * Global 参数(2026-11-02): 后端在后端表里声明若干全局槽(getBackendGlobalSlots), 每槽有含义与默认值。
 * addGlobalParameter(name, default) 依次把一个 Context 参数名绑定到下一个槽; 之后 Context::setParameter(name, v)
 * 在下一次力评估生效(公共层每次 execute 现取 Context 的值, 按值传给后端, 无设备上传、无 host 同步)。
 * 未绑定的槽取槽默认值。参数值随 OpenMM checkpoint 保存与恢复。
 *   "kokkos.restraint"  1 个槽 "scale"(默认 1): U = scale * sum_i 0.5 k_i |D_i|^2。不绑定时与无此槽时逐位相同。
 *   "abi.tool_s"        无槽。
 *   "abi.module"        槽由实例声明(getBackendGlobalSlots 为空, addGlobalParameter 不设上限), 顺序即 globals 缓冲的顺序。
 *
 * 多个模块(2026-11-20, docs/MULTI_MODULE_FORCE_DESIGN.md, M-B): "abi.module" 的一个 Force 可以挂 K 个模块(addModule)。
 * 模块 0 由 setModuleLibrary / setModuleConfig 设; 每粒子参数、全局参数、表、邻居表都属于某个模块(各方法最后一个参数
 * module, 缺省 0), 下标在模块内各自从 0 起, 与该模块收到的 create JSON 一致。runtime 共享 gather、box、邻居表转换
 * (组相同的表只转一次)与 scatter; 模块一侧的约定不变。只有模块 0 时行为与之前逐位相同。
 *
 * 模块间共享缓冲与依赖图(2026-12-16, docs/MODULE_DATAFLOW_DESIGN.md, P3.1 / P3.2): "abi.module" 的 Force 可以声明
 * runtime 持有的设备缓冲(addSharedBuffer), 模块声明写(addModuleOutput, 每次 enqueue 写满)或读(addModuleInput)。
 * 模块按依赖图拓扑序执行(生产者在前, 同时就绪按下标), 同一条 stream; 不声明时顺序 = 下标, 行为逐位不变。
 * setModuleProducesForces(m, false) 的模块只产出中间量: 不绑定 forces / energy, 不进 scatter。
 *
 * 执行计划(M4, docs/MERGE_KOKKOS_PLAN.md §3.3): 每个后端在后端表里声明自己的任务及其读写的 buffer
 * (getBackendTasks); MOLINK 调度器据此出单 stream 计划, 经 setExecutionOrder 交给插件按计划执行。
 * 不设顺序时走后端手写的执行顺序(M3 及以前的路径)。
 */

#include "openmm/Force.h"
#include "openmm/internal/windowsExport.h"
#include <string>
#include <vector>

namespace OpenMM {

/**
 * 后端内部的一个任务(M4)。buffer 名的前缀表示归属: "openmm/" 由 OpenMM context 持有,
 * "molink/" 由公共层持有(参数数组), 以后端名开头的为后端自有。
 * kind 取 MOLINK IR 的 Task.kind: "compute" 或 "external"(调用外部模块)。
 */
struct MOLINKTask {
    std::string id;
    std::string kind;
    std::vector<std::string> reads;
    std::vector<std::string> writes;
};

/**
 * 后端的一个全局参数槽: 含义名(不是 Context 参数名)与未绑定时的取值。
 */
struct MOLINKGlobalSlot {
    std::string name;
    double defaultValue;
};

class OPENMM_EXPORT MOLINKForce : public Force {
public:
    /**
     * backend: 后端名, 例如 "kokkos.restraint"。未知后端抛 OpenMMException。
     */
    explicit MOLINKForce(const std::string& backend);

    const std::string& getBackend() const {
        return backend;
    }

    /**
     * 后端规定的每粒子参数名, 顺序即存储顺序。未知后端抛 OpenMMException。
     */
    static std::vector<std::string> getBackendParameterNames(const std::string& backend);

    /**
     * 后端声明的任务, 顺序即手写执行顺序。未知后端抛 OpenMMException。
     */
    static std::vector<MOLINKTask> getBackendTasks(const std::string& backend);

    /**
     * 后端声明的全局参数槽, 顺序即绑定顺序。未知后端抛 OpenMMException。
     */
    static std::vector<MOLINKGlobalSlot> getBackendGlobalSlots(const std::string& backend);

    /**
     * 仅 "abi.module": 再挂一个模块(docs/MULTI_MODULE_FORCE_DESIGN.md §3.2), 返回模块下标(1, 2, …)。
     * library 不能为空; config 同 setModuleConfig。须在建 Context 之前调用。
     */
    int addModule(const std::string& library, const std::string& config);
    int getNumModules() const {
        return (int) modules.size();
    }

    /**
     * 把 Context 参数 name 绑定到下一个未绑定的槽, defaultValue 为建 Context 时的初值; 返回槽下标(模块内)。
     * 槽已用完时抛 OpenMMException。name 在同一 Context 里与其他 Force 的同名参数是同一个参数(OpenMM 惯例);
     * 同一 Force 的两个模块用同一个名字时也是同一个参数, 两个模块的 globals 里各有一份它的值。
     */
    int addGlobalParameter(const std::string& name, double defaultValue, int module = 0);

    int getNumGlobalParameters(int module = 0) const {
        return (int) mod(module).globalNames.size();
    }

    const std::string& getGlobalParameterName(int index, int module = 0) const;

    double getGlobalParameterDefaultValue(int index, int module = 0) const;

    void setGlobalParameterDefaultValue(int index, double defaultValue, int module = 0);

    /**
     * 按 MOLINK 调度器给出的顺序执行后端任务(任务 id 见 getBackendTasks)。空表示用后端的手写顺序。
     * 合法性在建 Context 时检查(resolveExecutionOrder)。
     */
    void setExecutionOrder(const std::vector<std::string>& taskIds) {
        executionOrder = taskIds;
    }
    const std::vector<std::string>& getExecutionOrder() const {
        return executionOrder;
    }

    /**
     * 把执行顺序解析成 getBackendTasks 里的下标; 未设顺序时返回空。
     * 以下情况抛 OpenMMException(ARCH §6.3 legality: 只查声明):
     *   顺序不是全部任务的一个排列(缺、重、未知 id);
     *   某任务读的 buffer 由排在它后面的任务写(同一步内的 RAW 依赖被颠倒)。
     */
    std::vector<int> resolveExecutionOrder() const;

    int getNumPerParticleParameters(int module = 0) const {
        return mod(module).numParams;
    }

    /**
     * 每粒子参数名(后端表规定的, 或 "abi.module" 实例声明的)。
     */
    const std::string& getPerParticleParameterName(int index, int module = 0) const;

    /**
     * 仅 "abi.module": 声明一个每粒子参数, 返回其下标; 须在该模块的 addParticle 之前调用。其他后端抛 OpenMMException。
     */
    int addPerParticleParameter(const std::string& name, int module = 0);

    /**
     * 增加一个粒子的参数; parameters.size() 必须等于 getNumPerParticleParameters(module)。
     */
    int addParticle(const std::vector<double>& parameters, int module = 0);

    void setParticleParameters(int index, const std::vector<double>& parameters, int module = 0);

    void getParticleParameters(int index, std::vector<double>& parameters, int module = 0) const;

    int getNumParticles(int module = 0) const {
        const ModuleData& m = mod(module);
        return m.numParams == 0 ? 0 : (int) (m.values.size() / m.numParams);
    }

    /**
     * 后端是否对位移做周期最小镜像。默认 false(真空)。
     */
    void setUsesPeriodicBoundaryConditions(bool periodic);
    bool usesPeriodicBoundaryConditions() const override;

    /**
     * 异步执行(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md, 2026-11-24): true 时 MOLINK 链(gather → 模块 → scatter)在本 Force
     * 自建的侧流上与 OpenMM 之后的力计算(bonded / nonbonded 等)并行, 结果写私有缓冲, 在 post-computation 里汇合进
     * OpenMM 的力 / 能量缓冲。力与关闭时逐位相同; 能量只差 double 加法顺序。默认 false(与以前完全一样)。
     * 只对在 OpenMM context 里执行的后端("abi.module"、"abi.tool_s")生效, 其他后端忽略。建 Context 之后改无效。
     */
    void setAsyncExecution(bool enable) {  // 参数名不用 async: Python 关键字(SWIG 生成的包装会出语法错)
        asyncExecution = enable;
    }
    bool getAsyncExecution() const {
        return asyncExecution;
    }
    /**
     * 异步执行时侧流用设备允许的最高优先级(cuCtxGetStreamPriorityRange 的 greatest)建; 只改调度, 不改结果。默认 false。
     * openmm-ES 2026-11-24 提: PTP1B C5 开异步后 MOLINK 链被 nonbonded / PME 挤压, 成为关键路径。建 Context 之后改无效。
     */
    void setAsyncStreamHighPriority(bool enable) {
        asyncHighPriority = enable;
    }
    bool getAsyncStreamHighPriority() const {
        return asyncHighPriority;
    }
    /**
     * 仅 "abi.module", CUDA 平台(P3.3, docs/MODULE_DATAFLOW_DESIGN.md §7): true = 每个模块在自己的 stream 上执行,
     * 按依赖图用 event 同步(等 gather 与各生产者), scatter 之前汇合回主 stream; 互不依赖的模块可以并发。
     * 力的合并顺序不变(按模块下标做整数加法), 结果与 false 逐位相同。缺省 false(同一条 stream, 拓扑序)。建 Context 之后改无效。
     */
    void setConcurrentModules(bool enable) {
        concurrentModules = enable;
    }
    bool getConcurrentModules() const {
        return concurrentModules;
    }

    /**
     * 仅 "abi.module", CUDA 平台(F2, docs/DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md §3.4 C): true = 用
     * CUDA event 给每个模块计时, 不同步 host。缺省 false。建 Context 之后改无效; 不写进 XML(不影响计算)。
     */
    void setProfiling(bool enable) {
        profiling = enable;
    }
    bool getProfiling() const {
        return profiling;
    }
    /**
     * setProfiling(true) 时的计时结果, JSON(µs; 最近最多 4096 次力评估): samples、skipped、total_us、before_modules_us(gather、
     * 邻居表)、modules_us、after_modules_us(scatter)、overlap(各模块耗时之和 / 模块段耗时)、modules[{module, library, time_us}];
     * 每个时间是 {mean, median, p95}。会等已排队的力评估跑完。reset = true: 读完清零。没开计时时抛 OpenMMException。
     */
    std::string getModuleTimings(Context& context, bool reset = false);

    /**
     * 仅 "abi.module"(docs/DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md §3.5): 要求每个给力的模块另写维里 dE/dh 或每原子能量。
     * 有模块没在 molink_module_capabilities 的 outputs 里声明时, 建 Context 报错(点名模块)。缺省 false。建 Context 之后改无效。
     */
    void setReportVirial(bool enable) {
        reportVirial = enable;
    }
    bool getReportVirial() const {
        return reportVirial;
    }
    void setReportAtomEnergies(bool enable) {
        reportAtomEnergies = enable;
    }
    bool getReportAtomEnergies() const {
        return reportAtomEnergies;
    }
    /**
     * 最近一次力评估里模块 module 写的维里(9 个, 行优先 dE/dh, 分数坐标固定, kJ/mol/nm)/ 每原子能量(N 个, system 序, kJ/mol)。
     * 同步 host。没开 setReport*、模块不给力、或还没有力评估时抛 OpenMMException。
     */
    std::vector<double> getModuleVirial(Context& context, int module = 0);
    std::vector<double> getModuleAtomEnergies(Context& context, int module = 0);
    /**
     * 仅 "abi.module"(2026-12-23, docs/DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md): 同 OpenMM 各力的同名方法。登记之后
     * Context.getState(getParameterDerivatives=True) 里有本 Force 的 dU/dλ = Σ_m w_m ∂E_m/∂λ + Σ_m (∂w_m/∂λ) E_m(不含只观测的模块)。
     * name 是某个模块的全局参数时, 该模块要在能力里声明 "parameter_derivatives", 否则建 Context 报错; 只作模块权重时不要求。
     * 登记之后不用异步执行(结果相同)。建 Context 之后改无效。
     */
    void addEnergyParameterDerivative(const std::string& name);
    int getNumEnergyParameterDerivatives() const {
        return (int) derivatives.size();
    }
    const std::string& getEnergyParameterDerivativeName(int index) const;
    /** 模块 module 要不要写 parameter_derivatives: 给力、不是只观测、自己的全局参数里有登记的(反向汇总模块的权重参数不算, 它的能量恒为 0) */
    bool needsParameterDerivatives(int module) const;
    /** 最近一次力评估里模块 module 的 ∂E/∂g(按它的全局参数的顺序, 不乘权重)。needsParameterDerivatives 为假时抛 OpenMMException。 */
    std::vector<double> getModuleParameterDerivatives(Context& context, int module = 0);
    /**
     * 提交前检查(同上 §3.2): 对这个 Context 里本 Force 的每个模块调可选符号 molink_module_check_status(等它最近一次执行完)。
     * 任一模块报错就抛 OpenMMException(点名模块与原因); 返回有这个符号的模块数。只查这个 Context 自己的实例。
     */
    int checkModuleStatuses(Context& context);
    /**
     * 模块在这个 Context 里的情况, JSON: library、config(建这个实例时的文本)、generation(第几个实例, 从 1 起, 每换一次加 1)、
     * state_format(有内部状态时的格式名, 否则 null)、force_buffer(绑定的力缓冲名)、check_status、capabilities(模块自报的原文或 null)。
     * 几个 Context 共用一个 Force 时, 各自正在用的模块以这里为准: replaceModule 只换一个 Context, getModuleConfig 是最后写进 Force 的。
     */
    std::string getModuleInfo(Context& context, int module = 0);
    /**
     * 模块实例的内部状态(2026-12-23, docs/DESIGN_2026-12-23_MODULE_LIFECYCLE.md)。没有状态时 format 为空、data 为空。
     * 等已排队的力评估跑完。setModuleState: format 是保存时的格式; 模块不接受时抛 OpenMMException, 状态不变。
     */
    std::string getModuleStateFormat(Context& context, int module);
    std::string getModuleState(Context& context, int module);
    void setModuleState(Context& context, int module, const std::string& format, const std::string& data);

    /**
     * 选后端的实现变体; 空 = 该平台的默认变体。CUDA 平台: "kokkos.restraint" 默认 "native_cuda"(OpenMM 自己的
     * context 里执行, 不切换 context), "kokkos" 为可移植的 Kokkos 版本(primary context + event 桥接);
     * "abi.tool_s" 只有 "native_cuda"。Reference 平台只有 "kokkos"。不存在的变体在建 Context 时报错。
     */
    void setVariant(const std::string& name) {
        variant = name;
    }
    const std::string& getVariant() const {
        return variant;
    }

    /**
     * C ABI 后端("abi.*")要装载的模块共享库路径(模块 0; 其他模块由 addModule 给)。其他后端忽略。
     */
    void setModuleLibrary(const std::string& path) {
        modules[0].library = path;
    }
    const std::string& getModuleLibrary(int module = 0) const {
        return mod(module).library;
    }

    /**
     * "abi.module": 实例配置(JSON 对象文本, 例如 CV 的原子编号), 原样嵌进 create JSON 的 "config"
     * (docs/ABI_MODULE_LOADER_DESIGN.md §2.4)。runtime 不解析; 空 = {}。其他后端忽略。
     */
    void setModuleConfig(const std::string& json, int module = 0) {
        modw(module).config = json;
    }
    const std::string& getModuleConfig(int module = 0) const {
        return mod(module).config;
    }

    /**
     * 仅 "abi.module": 声明一张表(docs/ABI_MODULE_LOADER_DESIGN.md §2.9), shape 为各维长度, 值初始为 0, 返回表下标。
     * 须在建 Context 之前调用; 之后只能改值(setTableValues + updateParametersInContext)。
     */
    int addTable(const std::string& name, const std::vector<int>& shape, int module = 0);
    int getNumTables(int module = 0) const {
        return (int) mod(module).tableNames.size();
    }
    const std::string& getTableName(int index, int module = 0) const;
    const std::vector<int>& getTableShape(int index, int module = 0) const;
    /**
     * values.size() 必须等于 shape 各维之积(行优先)。
     */
    void setTableValues(int index, const std::vector<double>& values, int module = 0);
    /**
     * 只改一段(2026-11-27, openmm-ES docs/design_opes_gpu_table.md B6): 把 values 写进表的 [offset, offset + values.size()),
     * 其余元素不变。须 0 <= offset 且 offset + values.size() <= 表长。之后同样要 updateParametersInContext。
     */
    void setTableValuesRange(int index, int offset, const std::vector<double>& values, int module = 0);
    void getTableValues(int index, std::vector<double>& values, int module = 0) const;
    /**
     * 表的值的只读引用(C++ 用, 不拷贝; SWIG 不导出)。在下一次 setTableValues / setTableValuesRange 之前有效。
     */
    const std::vector<double>& getTableValuesRef(int index, int module = 0) const;

    /**
     * 仅 "abi.module": 声明一张邻居表(docs/NEIGHBOR_LIST_DESIGN.md)。runtime 每次力评估从 OpenMM 自己的 nonbonded
     * 邻居表里挑出 groupA × groupB 的对(groupB 为空 = groupA 内部的对), 换成 system 序, 经标准缓冲区 neighbor_pairs /
     * neighbor_counts 交给模块。对表是超集: 模块自己按 dMax 查距离(周期体系用 box 做最小镜像)。
     * 要求: System 里有用 cutoff 的 NonbondedForce, 且 dMax <= 它的 cutoff(否则建 Context 时报错); CV 的开关函数在 dMax
     * 处函数值与导数都为 0。须在建 Context 之前调用。返回表下标(模块内)。
     * 同一 Force 里组(作为集合)相同的表只转换一次(docs/MULTI_MODULE_FORCE_DESIGN.md §3.4)。
     */
    int addNeighborList(const std::string& name, const std::vector<int>& groupA, const std::vector<int>& groupB, double dMax,
                        int module = 0);
    int getNumNeighborLists(int module = 0) const {
        return (int) mod(module).neighborNames.size();
    }
    const std::string& getNeighborListName(int index, int module = 0) const;
    const std::vector<int>& getNeighborListGroupA(int index, int module = 0) const;
    const std::vector<int>& getNeighborListGroupB(int index, int module = 0) const;
    double getNeighborListCutoff(int index, int module = 0) const;
    /**
     * 对表的初始容量(对数); 0 = 自动估。装不下时 runtime 自动扩容并重算本次力(同 OpenMM 自己的邻居表), 这里只影响初值
     * (测试与调优用)。
     */
    void setNeighborListInitialCapacity(int index, int pairs, int module = 0);
    int getNeighborListInitialCapacity(int index, int module = 0) const;

    /**
     * 仅 "abi.module"(docs/MODULE_DATAFLOW_DESIGN.md §2): 声明一块模块间共享的设备缓冲, runtime 持有, 第一次力评估时
     * 分配并清零一次。dtype 为 "float32"、"float64"、"int32" 或 "uint8", count >= 1 个元素。名字在 Force 内唯一, 不能与
     * 标准缓冲区重名。返回下标。须在建 Context 之前调用。
     */
    int addSharedBuffer(const std::string& name, const std::string& dtype, long long count);
    int getNumSharedBuffers() const {
        return (int) sharedBuffers.size();
    }
    const std::string& getSharedBufferName(int index) const;
    const std::string& getSharedBufferType(int index) const;
    long long getSharedBufferCount(int index) const;
    /** 元素字节数 × count。 */
    long long getSharedBufferBytes(int index) const;
    /** 模块 module 每次 enqueue 写满共享缓冲 name(生产者; 一块缓冲只能有一个)。 */
    void addModuleOutput(const std::string& name, int module);
    /** 模块 module 读共享缓冲 name(同一次力评估里生产者写的值)。 */
    void addModuleInput(const std::string& name, int module);
    const std::vector<std::string>& getModuleOutputs(int module) const {
        return mod(module).outputs;
    }
    const std::vector<std::string>& getModuleInputs(int module) const {
        return mod(module).inputs;
    }
    /** false: 模块只产出中间量, 不绑定 forces / energy, 不参加 scatter(缺省 true)。 */
    void setModuleProducesForces(int module, bool produces);
    bool getModuleProducesForces(int module) const {
        return mod(module).producesForces;
    }

    // ---- Hamiltonian 组合与归约(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md), 仅 "abi.module"。建 Context 之后改无效
    /**
     * 模块的贡献乘权重: E = Σ w·E_m, F = Σ w·F_m; 缺省 1(全部为 1 时与没有权重逐位相同)。w = 0: 照常执行, 不进合力。
     * 权重不依赖坐标。共享边向量时反向汇总的模块要用同一个权重, 建 Context 时核对(契约键 reduce_weight)。
     */
    void setModuleWeight(int module, double weight);
    double getModuleWeight(int module) const {
        return mod(module).weight;
    }
    /** 有效权重 = getModuleWeight(m) × Context 参数 name 的当前值(运行中可改)。同名参数是同一个 Context 参数。空名 = 不用参数。 */
    void setModuleWeightParameter(int module, const std::string& name, double defaultValue);
    const std::string& getModuleWeightParameter(int module) const {
        return mod(module).weightParameter;
    }
    double getModuleWeightParameterDefault(int module) const {
        return mod(module).weightParameterDefault;
    }
    /** 有模块的权重不是 1 或绑了参数。 */
    bool hasModuleWeights() const;
    /** true: 只在 observe() 时执行, 从不进合力。驱动模块不许读它写的共享缓冲。 */
    void setModuleObserveOnly(int module, bool observeOnly);
    bool getModuleObserveOnly(int module) const {
        return mod(module).observeOnly;
    }
    /**
     * 声明一组力的统计, 返回下标。每个 term 的力 = 所列模块的力之和(不乘权重); 至少 2 个 term。只在 observe() 时算。
     */
    int addStatistics(const std::string& name);
    int getNumStatistics() const {
        return (int) statistics.size();
    }
    const std::string& getStatisticsName(int index) const;
    void addStatisticsTerm(int index, const std::vector<int>& modules);
    int getNumStatisticsTerms(int index) const;
    const std::vector<int>& getStatisticsTerm(int index, int term) const;
    /**
     * 在 Context 的当前坐标对本 Force 的力组做一次力评估, 连同只观测的模块与全部统计。等同于 getState(groups = 本力组):
     * 积分器下一步会按 OpenMM 的规则重算力。
     */
    void observe(Context& context);
    /** 每原子的力分歧 sqrt(Σ_t |F_t,i - F̄_i|² / M), N 个, kJ/mol/nm。最近一次力评估不是 observe() 时抛 OpenMMException。 */
    std::vector<double> getStatisticsDeviation(Context& context, int index);
    /** 各 term 的平均力, 3N 个(system 序)。条件同上。 */
    std::vector<double> getStatisticsMeanForces(Context& context, int index);
    /** 最近一次力评估里每个模块的能量(未乘权重), K 个; 不给力的模块与那一次没有执行的模块为 NaN。同步 host。 */
    std::vector<double> getModuleEnergies(Context& context);
    /** 最近一次力评估里模块的力(未乘权重), 3N 个, system 序。那一次没有执行时抛 OpenMMException。 */
    std::vector<double> getModuleForces(Context& context, int module = 0);

    /**
     * 依赖图的合法性检查 + 执行顺序(模块下标): 每块被读的缓冲恰好一个生产者, 无环; Kahn 拓扑序, 同时就绪取下标小的。
     * 不合法抛 OpenMMException(点名缓冲与模块)。建 Context 时也调用。
     */
    std::vector<int> getModuleOrder() const;

    /**
     * 把 setParticleParameters() / setTableValues() 的修改同步进已存在的 Context(不 reinitialize), 下一次力评估生效。
     * 与 CustomExternalForce::updateParametersInContext 同语义: 只更新参数与表的值, 不能增减粒子、不能改表的形状、
     * 不能增减模块。全部模块一起上传。
     */
    void updateParametersInContext(Context& context);
    /**
     * 运行中把一个模块换成另一个库 / 配置(docs/DESIGN_2026-12-23_REPLACE_MODULE.md), 仅 "abi.module"。
     * 新实例先建好并核对(create、力缓冲类型、斜盒子、共享缓冲契约), 都通过才替换; 任何一步失败抛 OpenMMException, 旧模块照常可用。
     * 全局参数、每粒子参数、表、邻居表、权重、读写哪些缓冲都沿用本 Force 的声明; 模块实例内部的状态不迁移。
     * 本 Force 的 library / config 同时改成新的(写进 XML); 别的 Context 不受影响。下一次力评估用新模块。
     * 返回旧模块在替换那一刻的状态检查结果: 空 = 正常; 非空 = 它自上次检查以来的结果不可信。
     */
    std::string replaceModule(Context& context, int module, const std::string& library, const std::string& config);

protected:
    friend class MOLINKForceImpl;
    ForceImpl* createImpl() const override;

private:
    // 一个模块的全部实例数据(模块 0 也是; 非 "abi.module" 后端只有模块 0, 每粒子参数由后端表决定)。
    struct ModuleData {
        std::string library;
        std::string config;
        int numParams = 0;
        std::vector<std::string> perParticleNames;
        // 平铺存放: 粒子 i 的参数在 [i*numParams, (i+1)*numParams)。
        std::vector<double> values;
        std::vector<std::string> tableNames;
        std::vector<std::vector<int>> tableShapes;
        std::vector<std::vector<double>> tableValues;
        std::vector<std::string> neighborNames;
        std::vector<std::vector<int>> neighborGroupA, neighborGroupB;
        std::vector<double> neighborCutoffs;
        std::vector<int> neighborCapacities;
        // 第 i 个绑定到后端第 i 个全局槽("abi.module": 模块的 globals 缓冲第 i 个)。
        std::vector<std::string> globalNames;
        std::vector<double> globalDefaults;
        // 共享缓冲(docs/MODULE_DATAFLOW_DESIGN.md): 本模块写 / 读的缓冲名, 声明顺序
        std::vector<std::string> outputs, inputs;
        bool producesForces = true;
        double weight = 1.0, weightParameterDefault = 1.0;
        std::string weightParameter;
        bool observeOnly = false;
    };
    struct Statistics {
        std::string name;
        std::vector<std::vector<int>> terms;
    };
    void checkReduction() const;
    const Statistics& stat(int index) const;
    struct SharedBuffer {
        std::string name, dtype;
        long long count;
    };
    int findSharedBuffer(const std::string& name) const;
    const ModuleData& mod(int module) const;
    ModuleData& modw(int module);
    void checkIndex(int index, const ModuleData& m) const;
    void checkSize(const std::vector<double>& parameters, const ModuleData& m) const;
    void checkGlobalIndex(int index, const ModuleData& m) const;

    std::string backend;
    bool periodic;
    bool asyncExecution = false;
    bool asyncHighPriority = false;
    bool concurrentModules = false;
    bool profiling = false;
    bool reportVirial = false, reportAtomEnergies = false;
    std::vector<std::string> derivatives;
    std::string variant;
    std::vector<std::string> executionOrder;
    std::vector<ModuleData> modules;  // 至少一个(模块 0)
    std::vector<SharedBuffer> sharedBuffers;
    std::vector<Statistics> statistics;
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_MOLINKFORCE_H_*/
