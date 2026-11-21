"""生成带 HLO dump 的 compile_options.pb。

与 sdk/examples/jax_dpa4/export_dpa4.py:264-268 相同（num_replicas = num_partitions = 1），
只多设 debug_options 的 dump 选项，让 jaxc 编译时把优化前后的 HLO 写成文本。
用法: python make_dump_options.py <out.pb> <dump_dir>
"""
import sys

from jax._src.lib import xla_client

out, dump_dir = sys.argv[1], sys.argv[2]
opts = xla_client.CompileOptions()
opts.executable_build_options.num_replicas = 1
opts.executable_build_options.num_partitions = 1
opts.env_option_overrides = [
    ("xla_dump_to", dump_dir),
    ("xla_dump_hlo_as_text", True),
]
with open(out, "wb") as fh:
    fh.write(opts.SerializeAsString())
print("wrote", out)
