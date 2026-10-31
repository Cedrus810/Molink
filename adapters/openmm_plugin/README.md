# 已停用的 OpenMM 插件骨架

正式实现位于 `projects/openmm-kokkos/`，M2 将 Kokkos 插件推广为
`MOLINKForce(backend)`。本目录的 `MOLINKForce(manifestPath, variantId)`
属于历史骨架，布局和接口与正式实现不兼容；CMake 入口已停止构建。
原 C++ 源码保留作历史参考，不应安装或与新实现共同加载。

本目录 Python loader 也已停用。新实现目前通过 C++ 使用，尚无 Python
Force 包装；不能把加载动态库当作已经获得 Python 类。

M2 验证入口和未验收边界见
`experiments/2026-10-30_M2_validation/README.md`。
