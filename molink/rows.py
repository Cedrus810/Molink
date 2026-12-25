"""按行追加的输出文件(energies.csv、events.csv、states.csv……):整段运行只打开一次(2026-12-25)。

以前每写一行就开关一次文件。输出目录在 NFS 上时,每次开关都要等服务器,TYK2 自由能(每 250 步写两行)因此从 0.51 变成 2.5 ms/步
(experiments/2026-12-23_tyk2_fe/RESULTS.md)。现在每行写完就交给系统(同一台机器上立刻能读到;别的机器经 NFS 看会晚一点),
存恢复点之前调 sync():state.json 记到的步数,它之前的行一定已经落盘。
"""
from __future__ import annotations

import os


class Rows:
    def __init__(self, path: str):
        self.path, self._fh = path, None

    def write(self, text: str) -> None:
        if self._fh is None:
            self._fh = open(self.path, "a", newline="")
        self._fh.write(text)
        self._fh.flush()

    def sync(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        if self._fh is not None:
            fh, self._fh = self._fh, None
            fh.close()
