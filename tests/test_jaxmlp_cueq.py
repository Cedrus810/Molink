"""molink.jaxmlp.cueq 的纯 Python 部分(不需要 GPU、cuequivariance):custom_call 解析与 plan 文本格式。
GPU 上的导出、jaxc、OpenMM 端到端见 experiments/2026-12-03_cueq_probe/b2_5/。
运行:openmm_dev/bin/python -m pytest tests/test_jaxmlp_cueq.py -q -p no:cacheprovider
"""
from molink.jaxmlp import cueq

LINE = ('    %3 = stablehlo.custom_call @uniform_1d_cuda(%0, %1, %2) {api_version = 4 : i32, '
        'mhlo.backend_config = {first_batch_size = 31674 : i64, handle = 1 : i64, num_indices = 2 : i64}} : '
        '(tensor<31674x84xf32>) -> tensor<306x128xf32>')


def test_custom_calls_parse_target_and_handle():
    text = "\n".join(["func.func @main() {", LINE, '    %4 = stablehlo.custom_call @Sharding(%3) : (f32) -> f32', "}"])
    assert cueq.custom_calls(text) == [("uniform_1d_cuda", 1), ("Sharding", None)]


def test_custom_calls_none():
    assert cueq.custom_calls("func.func @main() {\n  %0 = stablehlo.add %a, %b\n}") == []


def test_write_plans_format(tmp_path):
    arrays = {name: list(range(k)) for k, name in enumerate(cueq.ARRAY_NAMES)}
    plans = [{"name": "p0", "scalars": [1, 2, 3, 4, 5], "arrays": arrays, "tail": 0, "handle_at_export": 0},
             {"name": "p1", "scalars": [6, 7, 8, 9, 10], "arrays": arrays, "tail": 0, "handle_at_export": 1}]
    path = tmp_path / cueq.PLANS_FILE
    cueq.write_plans(str(path), ["/a/libx.so.12", "/b/liby.so"], "/c/libcue_ops_jax.so", plans)
    lines = path.read_text().splitlines()
    assert lines[0] == cueq.HEADER == "MOLINK_CUEQ_PLANS 1"
    assert lines[1:4] == ["PRELOAD /a/libx.so.12", "PRELOAD /b/liby.so", "OPS_JAX /c/libcue_ops_jax.so"]
    assert lines[4] == "PLAN p0 1 2 3 4 5 0 0 14"  # 名字、5 个标量、尾参、handle、数组个数(cueq_loader.h 按此读)
    assert lines[5] == "ARRAY batch_sizes 0"
    assert lines[6] == "ARRAY buffer_batch_dim 1 0"
    assert lines[4 + 15] == "END_PLAN"
    assert lines[20] == "PLAN p1 6 7 8 9 10 0 1 14"
    assert sum(line.startswith("ARRAY ") for line in lines) == 2 * len(cueq.ARRAY_NAMES)
