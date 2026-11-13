"""BufferSpec 与实例记法(06 §1.1)。

V0 纪律:无地址复用(02 §1)→ alias_policy 预留;buffer 实例 = name@epoch;
身份用 epoch + run_id,不用 hash(D-5)。
"""
from __future__ import annotations

LIFETIME_PERSISTENT = "persistent_state"
LIFETIME_TEMPORARY = "temporary_stage"
LIFETIME_HOST_VISIBLE = "host_visible_output"

MEMORY_DEVICE = "device"
MEMORY_HOST_VISIBLE = "host_visible"


def instance(name: str, epoch: str) -> str:
    """实例记法 <buffer>@<epoch>(06 §1.2)。"""
    return f"{name}@{epoch}"


def split_instance(inst: str):
    """instance → (name, epoch);V0 实例名不含 @,partition 足够。"""
    name, sep, epoch = inst.partition("@")
    if not sep:
        raise ValueError(f"非法实例记法:{inst!r}")
    return name, epoch


def make_buffer_spec(name, dtype, shape, unit, owner, memory_space, lifetime_class):
    """owner: "runtime" | "operator:<算子名>"。alias_policy/version 为 V1 预留
    字段位(01 §7),V0 恒 None,保证 dump 形状稳定。"""
    return {
        "name": name,
        "dtype": dtype,
        "shape": [int(s) for s in shape],
        "stride": "contiguous",
        "unit": unit,
        "owner": owner,
        "memory_space": memory_space,
        "lifetime_class": lifetime_class,
        "alias_policy": None,   # V1 预留(02 §1:V0 无地址复用)
        "version": None,        # V1 预留(实例级 epoch 承担版本)
    }
