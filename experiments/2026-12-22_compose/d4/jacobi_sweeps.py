"""组 CV 里 4×4 Jacobi(table_bias.cu kc_tb_jacobi4、rmsd.cu kc_jacobi4)的轮数:现行写法 vs 旋转后把 A[p][q] 显式置零。CPU 复算。"""
import numpy as np
def jac(A, zero):
    A = [[float(v) for v in r] for r in A]; V = [[float(i == j) for j in range(4)] for i in range(4)]
    for sweep in range(50):
        if sum(A[p][q] ** 2 for p in range(4) for q in range(p + 1, 4)) == 0.0: return sweep, A, V
        for p in range(4):
            for q in range(p + 1, 4):
                if A[p][q] == 0.0: continue
                th = (A[q][q] - A[p][p]) / (2 * A[p][q]) if abs(A[p][q]) > 1e-300 else np.inf
                t = (1.0 if th >= 0 else -1.0) / (abs(th) + (th * th + 1) ** .5); c = 1 / (t * t + 1) ** .5; s = t * c
                for M, col in ((A, 1), (A, 0), (V, 1)):
                    for k in range(4):
                        if col: a, b = M[k][p], M[k][q]; M[k][p], M[k][q] = c * a - s * b, s * a + c * b
                        else: a, b = M[p][k], M[q][k]; M[p][k], M[q][k] = c * a - s * b, s * a + c * b
                if zero: A[p][q] = A[q][p] = 0.0
    return 50, A, V
rng = np.random.default_rng(0); n = {0: [], 1: []}; d = []
for _ in range(400):
    m = int(rng.integers(4, 300)); x = rng.normal(size=(m, 3)); Q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
    y = x @ (Q * np.sign(np.linalg.det(Q))) + rng.normal(scale=.1, size=(m, 3)); x -= x.mean(0); y -= y.mean(0); S = x.T @ y
    K = np.array([[S[0,0]+S[1,1]+S[2,2], S[1,2]-S[2,1], S[2,0]-S[0,2], S[0,1]-S[1,0]], [0, S[0,0]-S[1,1]-S[2,2], S[0,1]+S[1,0], S[2,0]+S[0,2]], [0,0,-S[0,0]+S[1,1]-S[2,2], S[1,2]+S[2,1]], [0,0,0,-S[0,0]-S[1,1]+S[2,2]]])
    K = K + np.triu(K, 1).T; q = []
    for z in (0, 1):
        s, A, V = jac(K, z); n[z].append(s); b = int(np.argmax([A[i][i] for i in range(4)])); v = np.array([V[i][b] for i in range(4)]); q.append(v / np.linalg.norm(v))
    d.append(1 - abs(q[0] @ q[1]))
    e = np.linalg.eigh(K)[1][:, -1]; d[-1] = (d[-1], 1 - abs(q[0] @ e), 1 - abs(q[1] @ e))
for z, nm in ((0, "现行"), (1, "置零")): print(nm, "轮数 中位", np.median(n[z]), "最小/最大", min(n[z]), max(n[z]), "跑满 50 的比例", np.mean(np.array(n[z]) == 50))
print("1-|q·q'| 最大(现行 vs 置零, 现行 vs eigh, 置零 vs eigh):", np.abs(np.array(d)).max(0))
