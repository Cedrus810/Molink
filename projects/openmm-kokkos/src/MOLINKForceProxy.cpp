/* MOLINKForce 的 XML 序列化(docs/ABI_MODULE_LOADER_DESIGN.md §2.6 B 的那一半; 用户 2026-11-03 "走起")。
 *
 * 让带 MOLINKForce 的 System 能经 XmlSerializer 存成 XML、再读回来(C++ 与 Python 都一样), 读回来的是同一个后端、
 * 同样的参数 / 全局参数 / 表 / 执行顺序。代理在本库(libOpenMMMOLINK)装载时自动注册。
 *
 * 版本 1 存的东西: 后端名、变体、模块库路径、实例配置、周期开关、force group、名字、执行顺序;
 * 每粒子参数名(仅 "abi.module" 由实例声明, 其他后端由后端表决定, 读回时核对个数); 全局参数(名字、默认值);
 * 每个粒子的参数; 表(名字、形状、值)。模块库按路径引用, 不嵌进 XML。
 * 版本 2(2026-11-20, docs/MULTI_MODULE_FORCE_DESIGN.md §3.6): 多模块时才写; 在版本 1 的全部内容(= 模块 0)之后加 <Modules>,
 * 每个 <Module> 存模块 1, 2, … 的库路径、实例配置、每粒子参数名、全局参数、粒子、表、邻居表(格式同模块 0)。
 * 只有模块 0 时照旧写版本 1, 输出逐字不变。读两个版本都行。
 */

#include "MOLINKForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include <string>
#include <vector>

using namespace OpenMM;

namespace {

// 模块 m(>= 1)的内容, 格式同模块 0 的各节(docs/MULTI_MODULE_FORCE_DESIGN.md §3.6)。
void serializeModule(const MOLINKForce& f, int m, SerializationNode& node) {
    node.setStringProperty("library", f.getModuleLibrary(m));
    node.setStringProperty("config", f.getModuleConfig(m));
    SerializationNode& perParticle = node.createChildNode("PerParticleParameters");
    for (int i = 0; i < f.getNumPerParticleParameters(m); ++i)
        perParticle.createChildNode("Parameter").setStringProperty("name", f.getPerParticleParameterName(i, m));
    SerializationNode& globals = node.createChildNode("GlobalParameters");
    for (int i = 0; i < f.getNumGlobalParameters(m); ++i)
        globals.createChildNode("Parameter")
            .setStringProperty("name", f.getGlobalParameterName(i, m))
            .setDoubleProperty("default", f.getGlobalParameterDefaultValue(i, m));
    SerializationNode& particles = node.createChildNode("Particles");
    std::vector<double> p;
    for (int i = 0; i < f.getNumParticles(m); ++i) {
        f.getParticleParameters(i, p, m);
        SerializationNode& particle = particles.createChildNode("Particle");
        for (size_t j = 0; j < p.size(); ++j)
            particle.setDoubleProperty("p" + std::to_string(j), p[j]);
    }
    SerializationNode& tables = node.createChildNode("Tables");
    std::vector<double> values;
    for (int t = 0; t < f.getNumTables(m); ++t) {
        SerializationNode& table = tables.createChildNode("Table").setStringProperty("name", f.getTableName(t, m));
        SerializationNode& shape = table.createChildNode("Shape");
        for (int n : f.getTableShape(t, m))
            shape.createChildNode("Dim").setIntProperty("n", n);
        SerializationNode& vals = table.createChildNode("Values");
        f.getTableValues(t, values, m);
        for (double v : values)
            vals.createChildNode("V").setDoubleProperty("v", v);
    }
    SerializationNode& lists = node.createChildNode("NeighborLists");
    for (int l = 0; l < f.getNumNeighborLists(m); ++l) {
        SerializationNode& list = lists.createChildNode("NeighborList")
                                      .setStringProperty("name", f.getNeighborListName(l, m))
                                      .setDoubleProperty("dMax", f.getNeighborListCutoff(l, m))
                                      .setIntProperty("capacity", f.getNeighborListInitialCapacity(l, m));
        SerializationNode& a = list.createChildNode("GroupA");
        for (int i : f.getNeighborListGroupA(l, m))
            a.createChildNode("I").setIntProperty("i", i);
        SerializationNode& b = list.createChildNode("GroupB");
        for (int i : f.getNeighborListGroupB(l, m))
            b.createChildNode("I").setIntProperty("i", i);
    }
}

void deserializeModule(MOLINKForce& f, const SerializationNode& node) {
    const int m = f.addModule(node.getStringProperty("library"), node.getStringProperty("config"));
    for (const SerializationNode& n : node.getChildNode("PerParticleParameters").getChildren())
        f.addPerParticleParameter(n.getStringProperty("name"), m);
    for (const SerializationNode& g : node.getChildNode("GlobalParameters").getChildren())
        f.addGlobalParameter(g.getStringProperty("name"), g.getDoubleProperty("default"), m);
    std::vector<double> p(f.getNumPerParticleParameters(m));
    for (const SerializationNode& particle : node.getChildNode("Particles").getChildren()) {
        for (size_t j = 0; j < p.size(); ++j)
            p[j] = particle.getDoubleProperty("p" + std::to_string(j));
        f.addParticle(p, m);
    }
    for (const SerializationNode& table : node.getChildNode("Tables").getChildren()) {
        std::vector<int> shape;
        for (const SerializationNode& d : table.getChildNode("Shape").getChildren())
            shape.push_back(d.getIntProperty("n"));
        std::vector<double> values;
        for (const SerializationNode& v : table.getChildNode("Values").getChildren())
            values.push_back(v.getDoubleProperty("v"));
        f.setTableValues(f.addTable(table.getStringProperty("name"), shape, m), values, m);
    }
    for (const SerializationNode& list : node.getChildNode("NeighborLists").getChildren()) {
        std::vector<int> a, b;
        for (const SerializationNode& i : list.getChildNode("GroupA").getChildren())
            a.push_back(i.getIntProperty("i"));
        for (const SerializationNode& i : list.getChildNode("GroupB").getChildren())
            b.push_back(i.getIntProperty("i"));
        const int l = f.addNeighborList(list.getStringProperty("name"), a, b, list.getDoubleProperty("dMax"), m);
        f.setNeighborListInitialCapacity(l, list.getIntProperty("capacity"), m);
    }
}

class MOLINKForceProxy : public SerializationProxy {
public:
    MOLINKForceProxy() : SerializationProxy("MOLINKForce") {
    }

    void serialize(const void* object, SerializationNode& node) const override {
        const MOLINKForce& f = *reinterpret_cast<const MOLINKForce*>(object);
        node.setIntProperty("version", f.getNumModules() > 1 ? 2 : 1);
        node.setStringProperty("backend", f.getBackend());
        node.setStringProperty("variant", f.getVariant());
        node.setStringProperty("moduleLibrary", f.getModuleLibrary());
        node.setStringProperty("moduleConfig", f.getModuleConfig());
        node.setBoolProperty("periodic", f.usesPeriodicBoundaryConditions());
        if (f.getAsyncExecution())  // 只有开着才写: 关着时 XML 逐字不变(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md §2)
            node.setBoolProperty("asyncExecution", true);
        if (f.getAsyncStreamHighPriority())
            node.setBoolProperty("asyncHighPriority", true);
        node.setIntProperty("forceGroup", f.getForceGroup());
        node.setStringProperty("name", f.getName());
        SerializationNode& order = node.createChildNode("ExecutionOrder");
        for (const std::string& id : f.getExecutionOrder())
            order.createChildNode("Task").setStringProperty("id", id);
        SerializationNode& perParticle = node.createChildNode("PerParticleParameters");
        for (int i = 0; i < f.getNumPerParticleParameters(); ++i)
            perParticle.createChildNode("Parameter").setStringProperty("name", f.getPerParticleParameterName(i));
        SerializationNode& globals = node.createChildNode("GlobalParameters");
        for (int i = 0; i < f.getNumGlobalParameters(); ++i)
            globals.createChildNode("Parameter")
                .setStringProperty("name", f.getGlobalParameterName(i))
                .setDoubleProperty("default", f.getGlobalParameterDefaultValue(i));
        SerializationNode& particles = node.createChildNode("Particles");
        std::vector<double> p;
        for (int i = 0; i < f.getNumParticles(); ++i) {
            f.getParticleParameters(i, p);
            SerializationNode& particle = particles.createChildNode("Particle");
            for (size_t j = 0; j < p.size(); ++j)
                particle.setDoubleProperty("p" + std::to_string(j), p[j]);
        }
        SerializationNode& tables = node.createChildNode("Tables");
        std::vector<double> values;
        for (int t = 0; t < f.getNumTables(); ++t) {
            SerializationNode& table = tables.createChildNode("Table").setStringProperty("name", f.getTableName(t));
            SerializationNode& shape = table.createChildNode("Shape");
            for (int n : f.getTableShape(t))
                shape.createChildNode("Dim").setIntProperty("n", n);
            SerializationNode& vals = table.createChildNode("Values");
            f.getTableValues(t, values);
            for (double v : values)
                vals.createChildNode("V").setDoubleProperty("v", v);
        }
        // 邻居表(docs/NEIGHBOR_LIST_DESIGN.md); 旧的 XML 没有这个节点, 读的时候按"没有"处理。
        SerializationNode& lists = node.createChildNode("NeighborLists");
        for (int l = 0; l < f.getNumNeighborLists(); ++l) {
            SerializationNode& list = lists.createChildNode("NeighborList")
                                          .setStringProperty("name", f.getNeighborListName(l))
                                          .setDoubleProperty("dMax", f.getNeighborListCutoff(l))
                                          .setIntProperty("capacity", f.getNeighborListInitialCapacity(l));
            SerializationNode& a = list.createChildNode("GroupA");
            for (int i : f.getNeighborListGroupA(l))
                a.createChildNode("I").setIntProperty("i", i);
            SerializationNode& b = list.createChildNode("GroupB");
            for (int i : f.getNeighborListGroupB(l))
                b.createChildNode("I").setIntProperty("i", i);
        }
        if (f.getNumModules() > 1) {  // 版本 2
            SerializationNode& mods = node.createChildNode("Modules");
            for (int m = 1; m < f.getNumModules(); ++m)
                serializeModule(f, m, mods.createChildNode("Module"));
        }
    }

    void* deserialize(const SerializationNode& node) const override {
        const int version = node.getIntProperty("version");
        if (version != 1 && version != 2)
            throw OpenMMException("MOLINKForce: unsupported serialization version " + std::to_string(version));
        MOLINKForce* f = new MOLINKForce(node.getStringProperty("backend"));
        try {
            f->setVariant(node.getStringProperty("variant"));
            f->setModuleLibrary(node.getStringProperty("moduleLibrary"));
            f->setModuleConfig(node.getStringProperty("moduleConfig"));
            f->setUsesPeriodicBoundaryConditions(node.getBoolProperty("periodic"));
            f->setAsyncExecution(node.hasProperty("asyncExecution") && node.getBoolProperty("asyncExecution"));
            f->setAsyncStreamHighPriority(node.hasProperty("asyncHighPriority") && node.getBoolProperty("asyncHighPriority"));
            f->setForceGroup(node.getIntProperty("forceGroup"));
            f->setName(node.getStringProperty("name", f->getName()));
            std::vector<std::string> order;
            for (const SerializationNode& task : node.getChildNode("ExecutionOrder").getChildren())
                order.push_back(task.getStringProperty("id"));
            f->setExecutionOrder(order);
            const std::vector<SerializationNode>& names = node.getChildNode("PerParticleParameters").getChildren();
            if (f->getNumPerParticleParameters() == 0)  // "abi.module": 实例声明
                for (const SerializationNode& n : names)
                    f->addPerParticleParameter(n.getStringProperty("name"));
            else if ((int) names.size() != f->getNumPerParticleParameters())
                throw OpenMMException("MOLINKForce: serialized per-particle parameters do not match backend '" +
                                      f->getBackend() + "'");
            for (const SerializationNode& g : node.getChildNode("GlobalParameters").getChildren())
                f->addGlobalParameter(g.getStringProperty("name"), g.getDoubleProperty("default"));
            std::vector<double> p(f->getNumPerParticleParameters());
            for (const SerializationNode& particle : node.getChildNode("Particles").getChildren()) {
                for (size_t j = 0; j < p.size(); ++j)
                    p[j] = particle.getDoubleProperty("p" + std::to_string(j));
                f->addParticle(p);
            }
            for (const SerializationNode& table : node.getChildNode("Tables").getChildren()) {
                std::vector<int> shape;
                for (const SerializationNode& d : table.getChildNode("Shape").getChildren())
                    shape.push_back(d.getIntProperty("n"));
                std::vector<double> values;
                for (const SerializationNode& v : table.getChildNode("Values").getChildren())
                    values.push_back(v.getDoubleProperty("v"));
                f->setTableValues(f->addTable(table.getStringProperty("name"), shape), values);
            }
            for (const SerializationNode& child : node.getChildren()) {
                if (child.getName() != "NeighborLists")
                    continue;
                for (const SerializationNode& list : child.getChildren()) {
                    std::vector<int> a, b;
                    for (const SerializationNode& i : list.getChildNode("GroupA").getChildren())
                        a.push_back(i.getIntProperty("i"));
                    for (const SerializationNode& i : list.getChildNode("GroupB").getChildren())
                        b.push_back(i.getIntProperty("i"));
                    const int l = f->addNeighborList(list.getStringProperty("name"), a, b, list.getDoubleProperty("dMax"));
                    f->setNeighborListInitialCapacity(l, list.getIntProperty("capacity"));
                }
            }
            if (version >= 2)
                for (const SerializationNode& m : node.getChildNode("Modules").getChildren())
                    deserializeModule(*f, m);
        }
        catch (...) {
            delete f;
            throw;
        }
        return f;
    }
};

} // namespace

// 本库装载时注册(同 OpenMM 插件惯例: 构造函数属性的注册函数)。
extern "C" void __attribute__((constructor)) registerMOLINKSerializationProxies();

extern "C" void registerMOLINKSerializationProxies() {
    SerializationProxy::registerProxy(typeid(MOLINKForce), new MOLINKForceProxy());
}
