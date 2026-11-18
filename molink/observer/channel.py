"""传输缝:JSON 头 + 原始字节的信封(POC 版)。

设计约束(docs/JAXPBSA_CONNECTOR_ZCODE.md §2,契约 v0.2 §2):
- 进程之间不传 pickle:每条消息 = 一行 JSON 头 + 可选原始字节载荷
  (帧的载荷是 float64 坐标,JAXPBSA 现在走 pickle,这里换成数值 schema);
- 信封字段与 esc.v2 核心同构(run_id 在 init 里、seq/step 逐帧、原始 float64 帧),
  R3 换 esc.v2 通道时只替换本模块,reporter / worker / 入口都不动。

线程模型:一根 Wire 只由一个线程使用(父进程在 IPC 线程,worker 在主线程)。
"""

from __future__ import annotations

import json
import select
import socket

# "molink_observer" 消息格式版本;格式变了就加 1,不用 hash(契约 §2)。
ENVELOPE_VERSION = 1


class Wire:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._buf = b""

    def send(self, obj: dict, payload: bytes = b"") -> None:
        header = dict(obj)
        header["molink_observer"] = ENVELOPE_VERSION
        if payload:
            header["payload_len"] = len(payload)
        self.sock.sendall(json.dumps(header).encode() + b"\n" + payload)

    def poll(self, timeout: float) -> bool:
        return bool(select.select([self.sock], [], [], timeout)[0])

    def _recv_some(self) -> bytes:
        # 有多少读多少(填 header 缓冲用);绝不能按凑满 n 收,否则短消息后死等
        chunk = self.sock.recv(65536)
        if not chunk:
            raise EOFError("peer closed")
        return chunk

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        while n > 0:
            chunk = self.sock.recv(min(65536, n))
            if not chunk:
                raise EOFError("peer closed")
            chunks.append(chunk)
            n -= len(chunk)
        return b"".join(chunks)

    def _take(self, n: int) -> bytes:
        # 头循环一次 recv 可能多读到载荷的前缀,先从缓冲里取,再从 socket 补齐。
        out = []
        while n > 0 and self._buf:
            piece = self._buf[:n]
            self._buf = self._buf[len(piece):]
            out.append(piece)
            n -= len(piece)
        if n:
            out.append(self._recv_exact(n))
        return b"".join(out)

    def recv(self):
        """返回 (header dict, payload bytes)。EOF 抛 EOFError。"""
        while b"\n" not in self._buf:
            self._buf += self._recv_some()
        header_bytes, self._buf = self._buf.split(b"\n", 1)
        header = json.loads(header_bytes)
        version = header.pop("molink_observer", None)
        if version != ENVELOPE_VERSION:
            raise RuntimeError(f"unexpected envelope version {version!r}")
        n = header.pop("payload_len", 0)
        payload = self._take(n) if n else b""
        return header, payload

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
