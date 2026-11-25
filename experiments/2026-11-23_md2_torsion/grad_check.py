"""二面角梯度公式(Blondel–Karplus 形式,映射到 b0=p1-p0, b1=p2-p1, b2=p3-p2)对有限差分的核对;纯 Python。"""
import math, random
def sub(a,b): return [a[i]-b[i] for i in range(3)]
def dot(a,b): return sum(a[i]*b[i] for i in range(3))
def cross(a,b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def phi(p):
    b0,b1,b2 = sub(p[1],p[0]), sub(p[2],p[1]), sub(p[3],p[2])
    n1,n2 = cross(b0,b1), cross(b1,b2)
    return math.atan2(math.sqrt(dot(b1,b1))*dot(b0,n2), dot(n1,n2))
def grad(p):
    b0,b1,b2 = sub(p[1],p[0]), sub(p[2],p[1]), sub(p[3],p[2])
    n1,n2 = cross(b0,b1), cross(b1,b2)
    b1n = math.sqrt(dot(b1,b1)); a2, c2 = dot(n1,n1), dot(n2,n2)
    fg, hg = dot(b0,b1), dot(b2,b1)
    g0 = [-(b1n/a2)*v for v in n1]
    g3 = [(b1n/c2)*v for v in n2]
    g1 = [(b1n/a2 + fg/(a2*b1n))*n1[i] + hg/(c2*b1n)*n2[i] for i in range(3)]
    g2 = [-(hg/(c2*b1n))*n2[i] - fg/(a2*b1n)*n1[i] - (b1n/c2)*n2[i] for i in range(3)]
    return [g0,g1,g2,g3]
random.seed(1); worst = 0
for t in range(200):
    p = [[random.uniform(-1,1) for _ in range(3)] for _ in range(4)]
    g = grad(p); h = 1e-6
    for a in range(4):
        for d in range(3):
            q = [r[:] for r in p]; q[a][d] += h; up = phi(q)
            q[a][d] -= 2*h; dn = phi(q)
            fd = (up-dn); fd = (fd + math.pi) % (2*math.pi) - math.pi
            worst = max(worst, abs(fd/(2*h) - g[a][d]) / max(1.0, abs(g[a][d])))
print("max rel err vs FD:", worst)
