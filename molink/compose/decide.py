"""共享方式与并发的自动决策:短暖机实测 + 缓存(2026-12-22;首次遇到新组合时短暖机并缓存,是设计稿的建议)。

每个候选在 System 的副本上建一个 Context(步长 1e-6 ps,坐标几乎不动,各候选算的是同一个构型),先预热(至少 20 步且 0.3 s,
等 GPU 升频),再测 5 轮 × 20 步。候选不做全组合:先在能并发时开并发比较各共享方式,再对最快的那种比较不并发。
选择:按 (共享方式, 并发) 从简到繁,取第一个"与最快者之差不超过两者各自轮间半幅之和"的候选,不另设阈值。
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import statistics
import time

from molink.units import nm

SCHEMA = 1
STEPS, ROUNDS, WARM_S = 20, 5, 0.3
_ORDER = {"none": 0, "edges": 1, "vectors": 2}


def key_name(sharing: str, concurrent: bool) -> str:
    return f"{sharing}{'+concurrent' if concurrent else ''}"


def device_identity() -> dict:
    """GPU 名与驱动版本(读不到时 None,照样逐字段比)。"""
    from molink.forces.entries.kernelcraft_region import _kernelcraft
    _kernelcraft()
    from kernelcraft.analysis import calib_cache
    return {"gpu_name": calib_cache._gpu_name(), "driver_version": calib_cache._driver_version()}


def default_cache_dir() -> str:
    return os.environ.get("MOLINK_COMPOSE_CACHE_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "build", "compose-cache")


def cache_path(device: dict, cache_dir: str | None = None) -> str:
    import re
    stem = re.sub(r"[^A-Za-z0-9._]+", "-", "_".join(str(v) for v in device.values())).strip("-")
    return os.path.join(cache_dir or default_cache_dir(), f"{stem}.json")


def _read(path: str) -> list:
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return d["entries"] if d.get("schema") == SCHEMA else []
    except (OSError, ValueError, KeyError):
        return []


def lookup(path: str, key: dict):
    """键逐字段一致的那一条的 "decision";没有返回 None。"""
    key = json.loads(json.dumps(key))
    return next((e["decision"] for e in _read(path) if e.get("key") == key), None)


def store(path: str, key: dict, decision: dict) -> None:
    key = json.loads(json.dumps(key))
    entries = [e for e in _read(path) if e.get("key") != key]
    entries.append({"key": key, "decision": decision, "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds")})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"schema": SCHEMA, "entries": entries}, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def measure(system, forces_of, positions, box, platform: str, properties: dict) -> list:
    """一个候选的每步 ms(ROUNDS 个数)。forces_of(system) → 要加进副本的 Force 列表。"""
    import numpy as np
    import openmm as mm
    s = mm.XmlSerializer.clone(system)
    for f in forces_of(s):
        s.addForce(f)
    ctx = mm.Context(s, mm.VerletIntegrator(1e-6), mm.Platform.getPlatformByName(platform), dict(properties))
    try:
        if box is not None:
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*map(float, v)) for v in nm(box)])
        ctx.setPositions(nm(positions))
        step = ctx.getIntegrator().step

        def block():
            t0 = time.perf_counter()
            step(STEPS)
            ctx.getState(getEnergy=True)
            return (time.perf_counter() - t0) / STEPS * 1e3
        t0 = time.perf_counter()
        block()
        while time.perf_counter() - t0 < WARM_S:
            block()
        return [block() for _ in range(ROUNDS)]
    finally:
        del ctx


def choose(options: list, run, log=print) -> dict:
    """options: 可用的 [(sharing, concurrent)];run(sharing, concurrent) → 每步 ms 的列表。返回
    {"sharing", "concurrent", "ms_per_step": {名字: [..]}, "failed": {名字: 原因}, "why"}。"""
    options = sorted(options, key=lambda o: (_ORDER[o[0]], o[1]))
    if len(options) == 1:
        return {"sharing": options[0][0], "concurrent": options[0][1], "ms_per_step": {}, "failed": {}, "why": "only one option"}
    ms, failed = {}, {}

    def do(o):
        try:
            ms[o] = [float(v) for v in run(*o)]
            log(f"[molink compose] probe {key_name(*o)}: {statistics.median(ms[o]):.4f} ms/step")
        except Exception as e:  # noqa: BLE001  这个候选跑不起来(显存、模块错误……):不选它,原因写进计划
            failed[key_name(*o)] = f"{type(e).__name__}: {e}"
            log(f"[molink compose] probe {key_name(*o)} failed: {e}")
    med = lambda o: statistics.median(ms[o])  # noqa: E731
    first = [(s, max(c for s2, c in options if s2 == s)) for s in dict.fromkeys(s for s, _ in options)]
    for o in first:
        do(o)
    if ms:
        other = (min(ms, key=med)[0], False)
        if other in options and other not in ms:
            do(other)
    if not ms:
        raise RuntimeError("compose: every option failed: " + "; ".join(f"{k}: {v}" for k, v in failed.items()))
    half = lambda o: (max(ms[o]) - min(ms[o])) / 2  # noqa: E731
    best = min(ms, key=med)
    pickd = next(o for o in options if o in ms and med(o) - med(best) <= half(o) + half(best))
    why = f"fastest {key_name(*best)} {med(best):.4f} ms/step"
    if pickd != best:
        why += f"; {key_name(*pickd)} {med(pickd):.4f} is within the spread between rounds and simpler"
    return {"sharing": pickd[0], "concurrent": pickd[1], "ms_per_step": {key_name(*o): v for o, v in ms.items()},
            "failed": failed, "why": why}
