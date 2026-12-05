"""181 CPU 单线程：G2 大小（230,422 格点）的表，旧（list）与新（ndarray）走 protocol 编码 / 解码的耗时；中位数 of 20。
用法：cd <runtime 根> && python bench_protocol.py"""
import time, numpy as np
from molink.runtime.transport import protocol as P
n = 302 * 763
a = np.random.default_rng(1).standard_normal(n)
def t(f, k=20):
    xs = []
    for _ in range(k):
        s = time.perf_counter(); f(); xs.append(time.perf_counter() - s)
    return np.median(xs) * 1e3
lst = a.tolist()
m_l = P.make(P.RESULT, "r", 0, 1, step=500, sample_seq=2, update_id=3, incarnation=1, summary=None, parameters={"os": lst})
m_a = dict(m_l, parameters={"os": a})
f_l, f_a = P.encode(m_l), P.encode(m_a)
print(P.__file__)
print(f"encode list {t(lambda: P.encode(m_l)):.2f} ms, ndarray {t(lambda: P.encode(m_a)):.2f} ms")
print(f"decode {t(lambda: P.decode(f_a)):.2f} ms  (returns {type(P.decode(f_a)['parameters']['os']).__name__})")
