"""构建期（JAX，CPU 即可）：谐和键势 E = Σ ½k(|r_i − r_j| − r0)²，F = −∂E/∂R，导出 StableHLO。

docs/JAX_MLP_DESIGN.md §3.1、§4.2。之后用 jaxc 在目标 GPU 上编译成 .pjrt。
签名: (pos f32[N,3], pairs i32[P,2], params f32[2], forces_in f32[N,3], energy_in f64[1])
      -> (forces f32[N,3], energy f64[1])
forces_in / energy_in 不参与计算，只 donate 给两个输出（tf.aliasing_output），让输出直接落进
abi.module 绑定的 forces / energy 缓冲（不读它们，旧值是什么都不影响结果）。

体系：N 个原子的链，键 (i, i+1)；k、r0 进 weights.bin（作为输入缓冲，换参数不重编）。
产物（--out 目录）: model.mlir、compile_options.pb、weights.bin、meta.json
"""
import argparse
import json
import os

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # 只为 energy 输出 float64；其余计算是 float32
import jax.numpy as jnp  # noqa: E402
from jax._src.lib import xla_client  # noqa: E402


def energy(pos, pairs, params):
    k, r0 = params[0], params[1]
    d = pos[pairs[:, 0]] - pos[pairs[:, 1]]
    r = jnp.sqrt(jnp.sum(d * d, axis=1))
    return 0.5 * k * jnp.sum((r - r0) ** 2)


def model(pos, pairs, params, forces_in, energy_in):
    e, g = jax.value_and_grad(energy)(pos, pairs, params)
    return (-g).astype(jnp.float32), e.astype(jnp.float64).reshape(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--k", type=float, default=1000.0)
    ap.add_argument("--r0", type=float, default=0.15)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n, p = a.n, a.n - 1
    pairs = np.stack([np.arange(p), np.arange(1, p + 1)], axis=1).astype(np.int32)
    params = np.array([a.k, a.r0], dtype=np.float32)

    spec = (jax.ShapeDtypeStruct((n, 3), jnp.float32),
            jax.ShapeDtypeStruct((p, 2), jnp.int32),
            jax.ShapeDtypeStruct((2,), jnp.float32),
            jax.ShapeDtypeStruct((n, 3), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.float64))
    low = jax.jit(model, donate_argnums=(3, 4), keep_unused=True).lower(*spec)
    text = low.as_text()
    if text.count("tf.aliasing_output") != 2:
        raise SystemExit("export: expected 2 aliased inputs in the lowered module")
    with open(os.path.join(a.out, "model.mlir"), "w") as fh:
        fh.write(text)

    opts = xla_client.CompileOptions()
    eb = opts.executable_build_options
    eb.num_replicas = 1
    eb.num_partitions = 1
    with open(os.path.join(a.out, "compile_options.pb"), "wb") as fh:
        fh.write(opts.SerializeAsString())

    with open(os.path.join(a.out, "weights.bin"), "wb") as fh:
        fh.write(np.array([n, p], np.int32).tobytes() + pairs.tobytes() + params.tobytes())
    meta = {"n_atoms": n, "n_pairs": p, "k": a.k, "r0": a.r0, "jax": jax.__version__,
            "bonds": "chain (i, i+1)", "units": "nm, kJ/mol"}
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
