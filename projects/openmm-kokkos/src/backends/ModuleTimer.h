#ifndef OPENMM_MOLINK_MODULETIMER_H_
#define OPENMM_MOLINK_MODULETIMER_H_

/* "abi.module" 的分模块 GPU 计时(F2, docs/DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md §3.4 C)。
 *
 * 每次力评估在 stream 上记一组 CUDA event: 评估开始(gather 前)、模块段开始、每个模块的始末、模块段结束(汇合后)、
 * 评估结束(scatter 后)。一组 event 放进长度 RING 的环里, 以后的评估用 cudaEventQuery 收已经跑完的组, 不等 host;
 * 环里没有空位时这次不采样(计入 skipped)。每个量保留最近 KEEP 个值, 给平均、中位数与 95 分位。
 * 只在 setProfiling(true) 时创建; 关着时力评估路径上只多一次空指针判断。
 */

#include "openmm/OpenMMException.h"
#include <algorithm>
#include <cstdio>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace OpenMM {

class ModuleTimer {
public:
    // skip[m]: 模块 m 平时不执行(只观测), 不记它的 event, 时间为 0
    ModuleTimer(int numModules, const std::vector<bool>& skip) : K(numModules), skip(skip), values(numModules + 4) {
    }
    ~ModuleTimer() {
        for (Sample& s : ring)
            for (cudaEvent_t e : s.events)
                if (e != nullptr)
                    cudaEventDestroy(e);
    }
    ModuleTimer(const ModuleTimer&) = delete;
    ModuleTimer& operator=(const ModuleTimer&) = delete;

    // 一次力评估开始(gather 之前)
    void begin(cudaStream_t stream) {
        if (ring.empty()) {  // 第一次评估时建(OpenMM context 是当前 context)
            ring.resize(RING);
            for (Sample& s : ring) {
                s.events.assign(4 + 2 * K, nullptr);
                for (cudaEvent_t& e : s.events)
                    ok(cudaEventCreateWithFlags(&e, cudaEventDefault));
            }
        }
        harvest(false);
        cur = nullptr;
        if (ring[head].pending) {
            ++skipped;
            return;
        }
        cur = &ring[head];
        record(0, stream);
    }
    void modulesBegin(cudaStream_t stream) { record(1, stream); }
    void modulesEnd(cudaStream_t stream) { record(2, stream); }
    void moduleBegin(int m, cudaStream_t stream) { record(4 + 2 * m, stream); }
    void moduleEnd(int m, cudaStream_t stream) { record(5 + 2 * m, stream); }
    void end(cudaStream_t stream) {
        if (cur == nullptr)
            return;
        record(3, stream);
        cur->pending = true;
        cur = nullptr;
        head = (head + 1) % RING;
    }

    // JSON; 先等已经排队的采样跑完。reset: 读完清零
    std::string json(const std::vector<std::string>& libraries, bool reset) {
        harvest(true);
        double sum = 0;
        for (int m = 0; m < K; ++m)
            sum += mean(values[4 + m]);
        std::string s = "{\"samples\": " + std::to_string(samples) + ", \"skipped\": " + std::to_string(skipped) +
                        ", \"total_us\": " + stats(values[0]) + ", \"before_modules_us\": " + stats(values[1]) +
                        ", \"modules_us\": " + stats(values[2]) + ", \"after_modules_us\": " + stats(values[3]) +
                        ", \"overlap\": " + num(mean(values[2]) > 0 ? sum / mean(values[2]) : 0) + ", \"modules\": [";
        for (int m = 0; m < K; ++m) {
            std::string lib;
            for (char c : libraries[m])
                lib += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
            s += (m ? ", " : "") + std::string("{\"module\": ") + std::to_string(m) + ", \"library\": \"" + lib +
                 "\", \"time_us\": " + stats(values[4 + m]) + "}";
        }
        if (reset) {
            for (auto& v : values)
                v = Series();
            samples = skipped = 0;
        }
        return s + "]}";
    }

private:
    static constexpr int RING = 64;
    static constexpr size_t KEEP = 4096;
    struct Sample {
        std::vector<cudaEvent_t> events;  // 0 开始, 1 模块段开始, 2 模块段结束, 3 结束, 4+2m / 5+2m 模块 m 的始末
        bool pending = false;
    };
    struct Series {
        std::vector<float> v;
        size_t next = 0;
        void add(float x) {
            if (v.size() < KEEP)
                v.push_back(x);
            else
                v[next] = x;
            next = (next + 1) % KEEP;
        }
    };
    static void ok(cudaError_t e) {
        if (e != cudaSuccess)
            throw OpenMMException(std::string("MOLINKForce: profiling: ") + cudaGetErrorString(e));
    }
    void record(int k, cudaStream_t stream) {
        if (cur != nullptr)
            ok(cudaEventRecord(cur->events[k], stream));
    }
    float us(const Sample& s, int a, int b) {
        float ms = 0;
        ok(cudaEventElapsedTime(&ms, s.events[a], s.events[b]));
        return ms * 1000.0f;
    }
    void harvest(bool wait) {  // 最早的在 tail
        while (!ring.empty() && ring[tail].pending) {
            Sample& s = ring[tail];
            if (wait)
                ok(cudaEventSynchronize(s.events[3]));
            else {
                cudaError_t e = cudaEventQuery(s.events[3]);
                if (e == cudaErrorNotReady)
                    return;
                ok(e);
            }
            values[0].add(us(s, 0, 3));
            values[1].add(us(s, 0, 1));
            values[2].add(us(s, 1, 2));
            values[3].add(us(s, 2, 3));
            for (int m = 0; m < K; ++m)
                if (!skip[m])
                    values[4 + m].add(us(s, 4 + 2 * m, 5 + 2 * m));
            ++samples;
            s.pending = false;
            tail = (tail + 1) % RING;
        }
    }
    static double mean(const Series& s) {
        double t = 0;
        for (float x : s.v)
            t += x;
        return s.v.empty() ? 0 : t / s.v.size();
    }
    static std::string num(double x) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.4f", x);
        return b;
    }
    static std::string stats(const Series& s) {
        std::vector<float> v = s.v;
        std::sort(v.begin(), v.end());
        auto q = [&](double p) { return v.empty() ? 0.0 : (double) v[std::min(v.size() - 1, (size_t) (p * v.size()))]; };
        return "{\"mean\": " + num(mean(s)) + ", \"median\": " + num(q(0.5)) + ", \"p95\": " + num(q(0.95)) + "}";
    }

    const int K;
    const std::vector<bool> skip;
    std::vector<Series> values;  // 0 全部, 1 模块之前, 2 模块段, 3 模块之后, 4+m 模块 m
    std::vector<Sample> ring;
    Sample* cur = nullptr;
    int head = 0, tail = 0;
    long long samples = 0, skipped = 0;
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_MODULETIMER_H_*/
