// M4(molink/docs/MERGE_KOKKOS_PLAN.md §3.3): 把 MOLINKForce 后端表里的任务声明导出为 MOLINK IR JSON
// (molink/molink/ir.py 的 Graph.to_json 格式, ir_version 0.1), 交给 `molink plan plugin` 出执行计划。
// 只导出声明(任务 + 读写的 buffer), 不写边: 依赖由 MOLINK legality 按读写集推出(G3)。
//
// 用法: molink_backend_tasks <backend>   例: molink_backend_tasks abi.tool_s > tool_s.graph.json

#include "MOLINKForce.h"
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <vector>

using namespace OpenMM;

namespace {

std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\')
            out += '\\';
        out += c;
    }
    return out + "\"";
}

std::string list(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i)
        out += (i ? ", " : "") + quote(items[i]);
    return out + "]";
}

// buffer 归属按名字前缀(MOLINKTask 的约定) -> IR Buffer.owner。
std::string owner(const std::string& buffer) {
    if (buffer.rfind("openmm/", 0) == 0)
        return "openmm";
    if (buffer.rfind("molink/", 0) == 0)
        return "runtime";
    return "module";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <backend>\n", argv[0]);
        return 2;
    }
    try {
        const std::vector<MOLINKTask> tasks = MOLINKForce::getBackendTasks(argv[1]);
        std::set<std::string> buffers;
        for (const MOLINKTask& t : tasks) {
            buffers.insert(t.reads.begin(), t.reads.end());
            buffers.insert(t.writes.begin(), t.writes.end());
        }
        std::printf("{\n  \"ir_version\": \"0.1\",\n  \"buffers\": [\n");
        size_t i = 0;
        for (const std::string& b : buffers)
            std::printf("    {\"name\": %s, \"dtype\": \"unspecified\", \"owner\": %s, \"memory_space\": \"device\"}%s\n",
                        quote(b).c_str(), quote(owner(b)).c_str(), ++i < buffers.size() ? "," : "");
        std::printf("  ],\n  \"tasks\": [\n");
        for (i = 0; i < tasks.size(); ++i)
            std::printf("    {\"id\": %s, \"kind\": %s, \"inputs\": %s, \"outputs\": %s, \"device\": \"cuda\", \"module\": null}%s\n",
                        quote(tasks[i].id).c_str(), quote(tasks[i].kind).c_str(), list(tasks[i].reads).c_str(),
                        list(tasks[i].writes).c_str(), i + 1 < tasks.size() ? "," : "");
        std::printf("  ],\n  \"edges\": []\n}\n");
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
