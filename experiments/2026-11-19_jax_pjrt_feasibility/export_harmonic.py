"""构建期：把谐和对势的 能量 + 力 导出成 StableHLO 文本，供 PJRT C API 编译。

JAX_MLP_DESIGN.md §3.1 / §4 第 1 步。运行期探针 pjrt_probe.cpp 不 import jax。

产物（写到 --out 目录）：
  harmonic.mlir        StableHLO 文本：(pos f32[N,3], pairs i32[P,2], params f32[2]) -> (forces f32[N,3], energy f32[])
  harmonic_alias.mlir  同上，但多一个输入 forces_in f32[N,3] 并 donate 给输出 0（测 Q4：输出能否写进外部缓冲）
  compile_options.pb   序列化的 xla CompileOptionsProto（1 replica / 1 partition）
  inputs.bin / ref.bin 确定性输入与 CPU float32 参考结果（float64 参考另存 ref64.bin）
  meta.json            形状、文件布局
"""
import argparse
import json
import os

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax._src.lib import xla_client  # noqa: E402

N, P = 64, 63


def energy(pos, pairs, params):
    k, r0 = params[0], params[1]
    d = pos[pairs[:, 0]] - pos[pairs[:, 1]]
    r = jnp.sqrt(jnp.sum(d * d, axis=1))
    return 0.5 * k * jnp.sum((r - r0) ** 2)


def energy_forces(pos, pairs, params):
    e, g = jax.value_and_grad(energy)(pos, pairs, params)
    return -g, e


def energy_forces_alias(pos, pairs, params, forces_in):
    f, e = energy_forces(pos, pairs, params)
    return forces_in * 0.0 + f, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rng = np.random.default_rng(20261119)
    pos = (np.cumsum(rng.normal(0.0, 0.1, size=(N, 3)), axis=0) + 1.0).astype(np.float32)
    pairs = np.stack([np.arange(P), np.arange(1, P + 1)], axis=1).astype(np.int32)
    params = np.array([1000.0, 0.15], dtype=np.float32)  # k kJ/mol/nm^2, r0 nm

    spec = (jax.ShapeDtypeStruct((N, 3), jnp.float32),
            jax.ShapeDtypeStruct((P, 2), jnp.int32),
            jax.ShapeDtypeStruct((2,), jnp.float32))
    exp = jax.export.export(jax.jit(energy_forces), platforms=["cuda"])(*spec)
    with open(os.path.join(a.out, "harmonic.mlir"), "w") as fh:
        fh.write(exp.mlir_module())

    # donation 只在 jit.lower 里保留（tf.aliasing_output / jax.buffer_donor）
    low = jax.jit(energy_forces_alias, donate_argnums=(3,)).lower(
        *spec, jax.ShapeDtypeStruct((N, 3), jnp.float32))
    with open(os.path.join(a.out, "harmonic_alias.mlir"), "w") as fh:
        fh.write(low.as_text())

    opts = xla_client.CompileOptions()
    eb = opts.executable_build_options
    eb.num_replicas = 1
    eb.num_partitions = 1
    with open(os.path.join(a.out, "compile_options.pb"), "wb") as fh:
        fh.write(opts.SerializeAsString())

    f32, e32 = jax.jit(energy_forces)(pos, pairs, params)
    f32 = np.asarray(f32, dtype=np.float32)
    e32 = np.float32(e32)
    # float64 参考（numpy 解析梯度）
    p64 = pos.astype(np.float64)
    d = p64[pairs[:, 0]] - p64[pairs[:, 1]]
    r = np.linalg.norm(d, axis=1)
    k, r0 = float(params[0]), float(params[1])
    e64 = 0.5 * k * np.sum((r - r0) ** 2)
    fp = (-(k * (r - r0) / r))[:, None] * d
    f64 = np.zeros((N, 3))
    np.add.at(f64, pairs[:, 0], fp)
    np.add.at(f64, pairs[:, 1], -fp)

    with open(os.path.join(a.out, "inputs.bin"), "wb") as fh:
        fh.write(pos.tobytes() + pairs.tobytes() + params.tobytes())
    with open(os.path.join(a.out, "ref.bin"), "wb") as fh:
        fh.write(f32.tobytes() + np.array([e32], np.float32).tobytes())
    with open(os.path.join(a.out, "ref64.bin"), "wb") as fh:
        fh.write(f64.tobytes() + np.array([e64]).tobytes())
    meta = {"N": N, "P": P, "jax": jax.__version__,
            "e32": float(e32), "e64": float(e64),
            "max_abs_f32_vs_f64": float(np.max(np.abs(f32 - f64))),
            "max_abs_f64": float(np.max(np.abs(f64)))}
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
