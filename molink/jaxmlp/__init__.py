"""JAX 写的 MLP 的导出工具(构建期;docs/PLAN_2026-11-23_JAX_MLP_BASE_TASKS.md)。

只在构建期用:导出 .pjrt 时 import(要 jax)。运行期由 sdk/modules/jax_mlp 的 abi.module 执行,MD 进程不 import jax。
`import molink` 不会 import 本包。
"""
