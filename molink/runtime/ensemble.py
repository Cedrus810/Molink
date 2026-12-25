"""多副本联合恢复点(2026-12-22,F3;docs/DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md §3.2)。

副本交换、多 walker 等作业的 R 个副本必须从同一步恢复。两阶段:
  1 准备:每个副本在同步边界步 S 写自己的文件(文件名带步号和本次运行的 session,不覆盖任何旧文件),最后写 ready 记录;
  2 发布:协调者确认 R 个副本都为同一步、同一 session 准备好、文件大小与 sha256 都对,才原子替换唯一的指针
    ensemble_state.json。发布之前的任何失败都不影响上一个恢复点。
恢复时先核对身份、全部副本的文件,全部通过才返回;不通过抛 ResumeFileError,目录原样不动。

只管状态的提交与恢复;交换判据、偏置更新等算法状态由调用方放进 global_state(JSON)或各副本的 state / files。

单进程(副本是同一进程里的几个 Context):
    ck = EnsembleCheckpoint(outdir, R, identity)
    st = ck.load()                                       # None = 新作业
    if st: st.restore(contexts)
    ...
    ck.save(step, contexts, global_state={...})          # 准备全部副本并发布
多进程:协调者建 EnsembleCheckpoint 并把 ck.session 发给各副本进程;副本进程用同一 session 建一个,调 ck.prepare(r, step, files);
协调者调 ck.publish(step, global_state)(还没准备齐时抛 NotReady,由调用方决定等还是放弃)。
"""
from __future__ import annotations

import json
import os
import re
import uuid

from .resume_files import ResumeFileError, verify, write_atomic

STATE = "ensemble_state.json"
FORMAT = 1
_NAME = re.compile(r"^(?:[A-Za-z][A-Za-z0-9]*|ready)_(\d+)_([0-9a-f]{8})\.[A-Za-z0-9]+(?:\.tmp)?$")
_ROLE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


class NotReady(RuntimeError):
    """还有副本没为这一步准备好。missing:副本号列表。"""

    def __init__(self, step, missing):
        self.step, self.missing = step, list(missing)
        super().__init__(f"replicas {self.missing} have not prepared step {step}")


def identity_diffs(old, new, path="") -> list:
    """逐字段比对(不用 hash),返回 ["字段: 旧 -> 新", …]。"""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            p = f"{path}.{k}" if path else str(k)
            if k not in old:
                out.append(f"{p}: not in the recorded identity")
            elif k not in new:
                out.append(f"{p}: no longer given")
            else:
                out += identity_diffs(old[k], new[k], p)
        return out
    return [] if old == new else [f"{path}: {old!r} -> {new!r}"]


class EnsembleState:
    """一个通过核对的恢复点:step、global_state、replicas = [{"files": {角色: bytes}, "state": …}…]。"""

    def __init__(self, step, global_state, replicas):
        self.step, self.global_state, self.replicas = step, global_state, replicas

    def restore(self, contexts) -> None:
        """把每个副本的 OpenMM checkpoint 装进对应的 Context,并核对步数。"""
        if len(contexts) != len(self.replicas):
            raise ValueError(f"{len(contexts)} contexts for {len(self.replicas)} replicas")
        for r, (c, rep) in enumerate(zip(contexts, self.replicas)):
            try:
                c.loadCheckpoint(rep["files"]["checkpoint"])
            except Exception as e:  # noqa: BLE001 - OpenMMException
                raise ResumeFileError(f"replica {r}: OpenMM cannot load the checkpoint of step {self.step}: {e}") from None
            if c.getStepCount() != self.step:
                raise ResumeFileError(f"replica {r}: the checkpoint is at step {c.getStepCount()}, {STATE} says {self.step}")


class EnsembleCheckpoint:
    def __init__(self, outdir: str, n_replicas: int, identity: dict | None = None, session: str | None = None):
        if n_replicas < 1:
            raise ValueError("n_replicas must be >= 1")
        if session is not None and not re.fullmatch(r"[0-9a-f]{8}", session):
            raise ValueError(f"session must be the .session of the coordinator (8 hex digits); got {session!r}")
        self.outdir, self.n = outdir, int(n_replicas)
        self.identity = json.loads(json.dumps(identity or {}))
        self.session = session or uuid.uuid4().hex[:8]
        self.path = os.path.join(outdir, STATE)
        os.makedirs(outdir, exist_ok=True)

    def replica_dir(self, r: int) -> str:
        return os.path.join(self.outdir, f"replica_{r}")

    def _ready(self, r, step):
        return os.path.join(self.replica_dir(r), f"ready_{step}_{self.session}.json")

    # ---- 阶段 1
    def prepare(self, replica: int, step: int, files: dict, state=None) -> dict:
        """写副本 replica 在第 step 步的文件({角色: bytes},角色只用字母数字)和 ready 记录。state:小的 JSON 状态。"""
        if not 0 <= replica < self.n:
            raise ValueError(f"replica {replica} is not in [0, {self.n})")
        bad = [k for k in files if not _ROLE.match(k) or k == "ready"]
        if bad:
            raise ValueError(f"file roles must be alphanumeric (and not 'ready'); got {bad}")
        d = self.replica_dir(replica)
        os.makedirs(d, exist_ok=True)
        rec = {"replica": replica, "step": int(step), "session": self.session, "state": state, "files": {}}
        for role, data in files.items():
            name = f"{role}_{int(step)}_{self.session}.{'chk' if role == 'checkpoint' else 'bin'}"
            rec["files"][role] = {"name": name, **write_atomic(os.path.join(d, name), bytes(data))}
        write_atomic(self._ready(replica, int(step)), json.dumps(rec).encode())
        return rec

    def pending(self, step: int) -> list:
        """还没为 step 准备好的副本。"""
        return [r for r in range(self.n) if not os.path.isfile(self._ready(r, int(step)))]

    # ---- 阶段 2
    def publish(self, step: int, global_state=None) -> None:
        """全部副本都准备好、文件核对通过后,原子发布;然后清理更早的恢复点文件。"""
        step = int(step)
        missing = self.pending(step)
        if missing:
            raise NotReady(step, missing)
        reps = []
        for r in range(self.n):
            with open(self._ready(r, step), encoding="utf-8") as fh:
                rec = json.load(fh)
            if (rec["replica"], rec["step"], rec["session"]) != (r, step, self.session):
                raise ResumeFileError(f"replica {r}: {os.path.basename(self._ready(r, step))} belongs to replica {rec['replica']}, "
                                      f"step {rec['step']}, session {rec['session']}")
            for role, f in rec["files"].items():
                verify(os.path.join(self.replica_dir(r), f["name"]), f, f"replica {r} {role}")
            reps.append({"files": rec["files"], "state": rec["state"]})
        if len({frozenset(x["files"]) for x in reps}) > 1:
            raise ResumeFileError("the replicas prepared different kinds of files: "
                                  + ", ".join(f"{r}: {sorted(x['files'])}" for r, x in enumerate(reps)))
        write_atomic(self.path, json.dumps({"molink_ensemble_state": FORMAT, "step": step, "session": self.session, "n_replicas": self.n,
                                            "identity": self.identity, "global_state": global_state, "replicas": reps}, indent=1).encode())
        self._clean({(step, self.session)})

    def _clean(self, keep) -> None:
        """删掉副本目录里不属于 keep = {(步, session)} 的恢复点文件(只认本模块的文件名)。"""
        for r in range(self.n):
            d = self.replica_dir(r)
            for f in os.listdir(d) if os.path.isdir(d) else ():
                m = _NAME.match(f)
                if m and (int(m.group(1)), m.group(2)) not in keep:
                    os.remove(os.path.join(d, f))

    # ---- 恢复
    def load(self) -> EnsembleState | None:
        """没有 ensemble_state.json 时 None;有就核对身份与全部副本的文件,任何一项不对抛 ResumeFileError。只读。"""
        if not os.path.isfile(self.path):
            return None
        try:
            with open(self.path, encoding="utf-8") as fh:
                s = json.load(fh)
        except ValueError as e:
            raise ResumeFileError(f"{self.path} is unreadable ({e})") from None
        if s.get("molink_ensemble_state") != FORMAT:
            raise ResumeFileError(f"{self.path}: format {s.get('molink_ensemble_state')!r}, expected {FORMAT}")
        if s["n_replicas"] != self.n:
            raise ResumeFileError(f"{self.path} has {s['n_replicas']} replicas, this run {self.n}")
        diffs = identity_diffs(s["identity"], self.identity)
        if diffs:
            raise ResumeFileError("the ensemble identity changed since this checkpoint was written:\n  " + "\n  ".join(diffs))
        reps = [{"state": x["state"], "files": {role: verify(os.path.join(self.replica_dir(r), f["name"]), f, f"replica {r} {role}")
                                                for role, f in x["files"].items()}} for r, x in enumerate(s["replicas"])]
        return EnsembleState(int(s["step"]), s["global_state"], reps)

    # ---- 单进程:副本是几个 Context
    def save(self, step: int, contexts, global_state=None, files=None, states=None) -> None:
        """contexts[r] 先过提交前检查(molink.runtime.commit_checks),再准备各副本并发布。files[r] = {角色: bytes}、states[r]:
        每个副本另外要存的东西。"""
        from . import commit_checks
        if len(contexts) != self.n:
            raise ValueError(f"{len(contexts)} contexts for {self.n} replicas")
        for c in contexts:
            commit_checks.run(commit_checks.scopes_of(c))
        for r, c in enumerate(contexts):
            if c.getStepCount() != step:
                raise ValueError(f"replica {r} is at step {c.getStepCount()}, not {step}")
            self.prepare(r, step, {"checkpoint": c.createCheckpoint(), **(files[r] if files else {})},
                         states[r] if states else None)
        self.publish(step, global_state)
