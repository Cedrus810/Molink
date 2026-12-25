"""按批求值用的近邻(2026-12-23;docs/DESIGN_2026-12-23_BATCH.md)。两种挑法,给出的边表逐位相同:
  all    每帧看全部原子对(小体系);
  cells  元胞表:原子按元胞号排序,每个原子只看周围 27 个元胞(几万原子的体系)。
不指定时按要看的候选对数选:27 × 原子数 × 每个元胞的槽数 < 全部对数时用 cells。
几个互不相连的体系(which:每个原子属于哪个体系,盒子 K×3×3)可以一起挑,元胞号按体系错开。
reserve = (原子数上限, 体系数上限):体系的组成变了不重编(set_sizes)。这时 which、全部原子对是运行时的输入(inputs),不够长的补齐:
多出来的占位原子都算在最后一个(空的)体系里,不和任何原子成对。
元胞的个数跟着盒子逐帧变,不影响编译;会触发重编的只有两个容量:边数 capacity、每个元胞的槽数 cell_capacity,不够时放大重算,不丢边。
"""
from __future__ import annotations

import itertools

MODES = (None, "all", "cells")


def _cells(pos, box, inv, which, rc, periodic, spare=False):
    """每个原子的元胞坐标 c(N×3)、元胞号;每个体系的元胞数 n(K×3)、起始号 base。元胞的宽度 >= 截断,截断内的对一定在相邻元胞里。
    spare:最后一个体系是占位原子,它们各占一个没人看的元胞号。"""
    import jax
    import jax.numpy as jnp
    N, K = pos.shape[0], box.shape[0]
    p = jnp.nan_to_num(pos.astype(jnp.float64), nan=0.0, posinf=0.0, neginf=0.0)   # 坏坐标只影响它自己:距离仍用原坐标算,判定不成立
    reach = rc + 4 * float(jnp.finfo(jnp.float32).eps) * jnp.max(jnp.abs(p))       # 边的判定用 float32 坐标相减,留出这一步的舍入
    if periodic:
        width = 1.0 / jnp.linalg.norm(inv, axis=1)   # 盒子三个方向的垂直宽度
        f = jnp.einsum("ia,iab->ib", p, inv[which])
        f = f - jnp.floor(f)
    else:
        lo = jax.ops.segment_min(p, which, num_segments=K)
        width = jnp.maximum(jax.ops.segment_max(p, which, num_segments=K) - lo, reach)
        f = (p - lo[which]) / width[which]
    n = jnp.clip(jnp.floor(width / reach), 1, N).astype(jnp.int64)
    c = jnp.clip(jnp.floor(f * n[which]).astype(jnp.int64), 0, n[which] - 1)
    size = jnp.prod(n, axis=1)
    base = jnp.cumsum(size) - size
    ids = _number(c, n[which], base[which])
    if spare:
        ids = jnp.where(which == K - 1, base[-1] + size[-1] + jnp.arange(N), ids)
    return c, ids, n, base


def _number(c, n, base):
    return base + c[:, 0] + n[:, 0] * (c[:, 1] + n[:, 1] * c[:, 2])


def _occupancy(s):
    """排好序的元胞号 → 最挤的元胞里有几个原子。"""
    import jax.numpy as jnp
    return jnp.max(jnp.searchsorted(s, s, side="right") - jnp.searchsorted(s, s, side="left"))


class Neighbors:
    def __init__(self, sizes, rcut_nm: float, capacity: int, mode: str | None = None, reserve: tuple | None = None):
        if mode not in MODES:
            raise ValueError(f"neighbors must be one of {list(MODES)}; got {mode!r}")
        self.rcut, self.mode, self.reserve, self.pair_room = float(rcut_nm), mode, reserve, 0
        self.set_sizes(sizes)
        self.capacity = int(capacity) if reserve else min(int(capacity), max(self.total, 1))   # 留了位的:下一组可能更大
        self.cell_capacity = 0

    def set_sizes(self, sizes) -> None:
        """换一组体系;有 reserve 时要放得下(由调用方保证)。"""
        import numpy as np
        self.sizes = [int(n) for n in sizes]
        self.total, self._all = sum(n * (n - 1) // 2 for n in self.sizes), None
        self.which = np.repeat(np.arange(len(self.sizes)), self.sizes)
        self.n = len(self.which)
        if self.reserve:
            self.n, last = self.reserve
            self.which = np.concatenate([self.which, np.full(self.n - len(self.which), last)])

    def inputs(self) -> dict | None:
        """有 reserve 时传给 select 的数组(形状只在 pair_room 变大时变)。decide 之后调。"""
        import numpy as np
        if not self.reserve:
            return None
        out = {"which": self.which}
        if self.mode == "all":
            if self.total > self.pair_room:
                self.pair_room = int(1.2 * self.total) + 1
            out["pairs"] = np.zeros((max(self.pair_room, 1), 2), np.int32)   # 补齐的是 (0, 0):距离为 0,不会选中
            out["pairs"][:self.total] = self.pairs
        return out

    @property
    def pairs(self):
        """全部原子对(i < j,字典序);只有 all 用,第一次用到时才建。"""
        import numpy as np
        if self._all is None:
            start = np.cumsum([0] + self.sizes[:-1])
            self._all = np.concatenate([np.stack(np.triu_indices(n, 1), 1) + a for n, a in zip(self.sizes, start)]).astype(np.int32)
        return self._all

    def decide(self, pos, box, periodic: bool) -> None:
        """第一批构型(F×N×3、F×K×3×3)定下用哪种、每个元胞留几个槽;以后不再改用另一种。"""
        import jax
        import jax.numpy as jnp
        if self.mode is None and 27 * self.n >= self.total:   # 每个元胞只有 1 个槽时 cells 也不划算
            self.mode = "all"
        if self.mode == "all" or self.cell_capacity:
            return
        which = jnp.asarray(self.which)
        occ = jax.jit(lambda p, h: jax.lax.map(
            lambda a: _occupancy(jnp.sort(_cells(a[0], a[1], jnp.linalg.inv(a[1]), which, self.rcut, periodic, bool(self.reserve))[1])),
            (p, h)))(pos, box)
        self.cell_capacity = self._larger(int(occ.max()))
        if self.mode is None:
            self.mode = "cells" if 27 * self.n * self.cell_capacity < self.total else "all"

    def _larger(self, occ):
        return min(int(1.2 * occ) + 1, self.n)

    def grow(self, k: int, occ: int) -> bool:
        """容量不够时放大,返回 True = 要重算。元胞槽不够时 k 少数了,先只放大槽。"""
        if self.mode == "cells" and occ > self.cell_capacity:
            self.cell_capacity = self._larger(occ)
        elif k > self.capacity:
            self.capacity = min(int(1.2 * k) + 1, self.total)
        else:
            return False
        return True

    @property
    def key(self):
        return self.mode, self.capacity, self.cell_capacity, self.pair_room

    def select(self, pos, box, inv, dist2, periodic: bool, inputs: dict | None = None):
        """在 jax 函数里调。inputs:self.inputs() 的结果。pos N×3,box / inv K×3×3,dist2(i, j) → 每对的 r²。
        返回 (边表 capacity×2、空槽为 0,截断内的对数,最挤的元胞的原子数)。对数超过 capacity 时边表不全,由 grow 处理。"""
        import jax.numpy as jnp
        if self.mode == "cells":
            return self._select_cells(pos, box, inv, dist2, periodic, jnp.asarray(inputs["which"] if inputs else self.which))
        cap, pairs = self.capacity, jnp.asarray(inputs["pairs"] if inputs else self.pairs)
        r2 = dist2(pairs[:, 0], pairs[:, 1])
        m = (r2 < self.rcut * self.rcut) & (r2 > 0.0)
        tgt = jnp.where(m, jnp.cumsum(m.astype(jnp.int32)) - 1, cap)
        return jnp.zeros((cap, 2), jnp.int32).at[tgt].set(pairs, mode="drop"), jnp.sum(m, dtype=jnp.int64), jnp.int32(0)

    def _select_cells(self, pos, box, inv, dist2, periodic, which):
        import jax
        import jax.numpy as jnp
        N, cap = self.n, self.capacity
        c, ids, n, base = _cells(pos, box, inv, which, self.rcut, periodic, bool(self.reserve))
        order = jnp.argsort(ids)
        s, na, ba = ids[order], n[which], base[which]
        me, slot = jnp.arange(N)[:, None], jnp.arange(self.cell_capacity)[None, :]

        def look(carry, o):   # 一次看一个方向的相邻元胞,中间量是 N × 槽数
            buf, k = carry
            once = jnp.all((na >= 3) | (o == 0) | ((na == 2) & (o == 1)), axis=1)   # 只有 1、2 个元胞的方向,同一个元胞不看两次
            cell = _number((c + o) % na, na, ba)
            at = jnp.searchsorted(s, cell)[:, None] + slot
            inside = at < N
            at = jnp.minimum(at, N - 1)
            j = order[at]
            ok = inside & (s[at] == cell[:, None]) & once[:, None] & (me < j)
            i, j = jnp.broadcast_to(me, j.shape).reshape(-1), j.reshape(-1)
            r2 = dist2(i, j)
            m = ok.reshape(-1) & (r2 < self.rcut * self.rcut) & (r2 > 0.0)
            tgt = jnp.where(m, k + jnp.cumsum(m.astype(jnp.int32)) - 1, cap)
            return (buf.at[tgt].set(i.astype(jnp.int64) * N + j, mode="drop"), k + jnp.sum(m, dtype=jnp.int64)), None

        offsets = jnp.asarray(list(itertools.product((-1, 0, 1), repeat=3)), jnp.int64)
        (buf, k), _ = jax.lax.scan(look, (jnp.full(cap, N * N, jnp.int64), jnp.int64(0)), offsets)
        buf = jnp.sort(buf)   # 排成 (i, j) 字典序,与 all 的边表相同
        edg = jnp.where((buf < N * N)[:, None], jnp.stack([buf // N, buf % N], axis=1), 0).astype(jnp.int32)
        return edg, k, _occupancy(s).astype(jnp.int32)
