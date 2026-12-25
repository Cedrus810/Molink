"""模型只作用在 System 的一部分原子上(docs/DESIGN_2026-12-22_REGION_MODEL.md)。CPU;GPU 与真实体系在 experiments/2026-12-22_region。"""
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
mm = pytest.importorskip("openmm")
from molink.jaxmlp import export, region  # noqa: E402
from molink.jaxmlp.models import pair_mlp  # noqa: E402

N, ATOMS = 40, [31, 4, 17, 8, 25, 12]   # 不连续、不按顺序
SYM = ["H", "O", "H", "H", "O", "H"]
BOX = np.array([[1.6, 0, 0], [0.3, 1.5, 0], [-0.2, 0.25, 1.4]])


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    jax.config.update("jax_enable_x64", True)
    p = tmp_path_factory.mktemp("m") / "p.npz"
    pair_mlp.make_params(p, ["H", "O"], 3)
    return pair_mlp.load({"params": str(p)}, SYM)


def _run(m, n, pos, pairs, cap, member=None, quantities=("virial", "atom_energies"), keep=12):
    fn, _ = export.make_fn(m, n, cap, True, keep, quantities=quantities, member=member)
    buf = np.zeros((cap, 2), np.int32)
    buf[:len(pairs)] = pairs
    out = fn(pos.astype(np.float32), buf, np.array([0, len(pairs), cap], np.int32), BOX, np.zeros((n, 3), np.float32), np.zeros(1),
             np.zeros(1, np.int32), *[np.zeros({"virial": 9, "atom_energies": n}[q]) for q in quantities])
    return [np.asarray(x) for x in out]


def test_region_equals_the_model_on_its_atoms_alone(model):
    pos = np.random.default_rng(1).uniform(0, 1, (N, 3)) @ BOX
    r = region.check({"n_system": N, "atoms": ATOMS, "symbols": SYM})
    wrapped = region.RegionModel(model, r)
    alone = export.brute_pairs(pos[ATOMS], BOX, model.rcut_nm)
    every = export.brute_pairs(pos, BOX, model.rcut_nm)       # 邻居表里混进区域外的对:也只算区域内的
    assert 0 < len(alone) < len(every)
    f0, e0, flag0, w0, a0 = _run(model, len(ATOMS), pos[ATOMS], alone, 60)
    for pairs in (np.array(ATOMS, np.int32)[alone], every):
        f, e, flag, w, a = _run(wrapped, N, pos, pairs, 800, wrapped.member)
        out = np.setdiff1d(np.arange(N), ATOMS)
        np.testing.assert_allclose(f[ATOMS], f0, rtol=0, atol=2e-5 * np.abs(f0).max())
        np.testing.assert_allclose([e[0], *w], [e0[0], *w0], rtol=1e-6, atol=1e-6 * abs(e0[0]))
        np.testing.assert_allclose(a[ATOMS], a0, rtol=0, atol=1e-6 * np.abs(a0).max())
        assert not f[out].any() and not a[out].any() and flag[0] == flag0[0] == 0


def test_region_file(tmp_path):
    from openmm import app
    top = app.Topology()
    ch = top.addChain()
    atoms = [top.addAtom(n, app.Element.getBySymbol(s), top.addResidue("R", ch)) for n, s in (("O", "O"), ("H1", "H"), ("H2", "H"), ("X", "C"))]
    top.addBond(atoms[0], atoms[1])
    top.addBond(atoms[0], atoms[2])
    r = region.write(str(tmp_path / "r.json"), top, [2, 0, 1])
    assert region.load(str(tmp_path / "r.json")) == r == {"n_system": 4, "atoms": [2, 0, 1], "symbols": ["H", "O", "H"]}
    with pytest.raises(ValueError, match="cross the boundary"):
        region.write(str(tmp_path / "r.json"), top, [0, 1])
    for bad in ({"atoms": [0, 0], "symbols": ["H", "H"]}, {"atoms": [4], "symbols": ["H"]}, {"atoms": [1], "symbols": []}, {"atoms": [], "symbols": []}):
        with pytest.raises(ValueError):
            region.check({"n_system": 4, **bad})


def test_region_picks_its_edges_from_a_shared_list(model):
    """边表含区域外和跨区域的边(几个区域共用一张):两种共享形式都与按边形式相同。"""
    pos = np.random.default_rng(1).uniform(0, 1, (N, 3)) @ BOX
    m = region.RegionModel(model, region.check({"n_system": N, "atoms": ATOMS, "symbols": SYM}))
    pairs, S, q = export.brute_pairs(pos, BOX, model.rcut_nm), 800, ("virial", "atom_energies")
    f0, e0, _flag, w0, a0 = _run(m, N, pos, pairs, S, m.member)
    assert np.abs(f0).max() > 0
    p32, buf, k = pos.astype(np.float32), np.zeros((S, 2), np.int32), len(pairs)
    buf[:k] = pairs
    d = (p32[buf[:, 1]] - p32[buf[:, 0]]).astype(float)
    f = d @ np.linalg.inv(BOX)
    d = (f - np.round(f)) @ BOX
    count, tail = np.array([k, 0], np.int32), [np.zeros((N, 3), np.float32), np.zeros(1), np.zeros(1, np.int32)]
    kw = dict(superset=S, quantities=q, member=m.member)
    edges = export.make_fn(m, N, None, True, 12, shared=True, **kw)[0](p32, buf, count, BOX, *tail, np.zeros(9), np.zeros(N))
    vec = export.make_fn(m, N, None, True, 12, vec_in=True, **kw)[0](buf, count, d, BOX, *tail, np.zeros((S, 3)), np.zeros(9), np.zeros(N))
    g, fv = np.asarray(vec[3]), np.zeros((N, 3))
    np.add.at(fv, buf[:k, 0], g[:k])
    np.add.at(fv, buf[:k, 1], -g[:k])
    for force, e, flag, w, a in ((edges[0], *edges[1:]), (fv, vec[1], vec[2], *vec[4:])):
        np.testing.assert_allclose(force, f0, rtol=0, atol=2e-5 * np.abs(f0).max())
        np.testing.assert_allclose([e[0], *w], [e0[0], *w0], rtol=1e-6, atol=1e-6 * abs(e0[0]))
        np.testing.assert_allclose(a, a0, rtol=0, atol=1e-6 * np.abs(a0).max())
        assert flag[0] == 0
    with pytest.raises(ValueError, match="give superset"):
        export.make_fn(m, N, None, True, 12, shared=True, member=m.member)


def _linked():
    """区域 6 个原子;两根切断的键:4–5(里–外)、12–30。外面的原子放在离里面 0.15 nm 处。"""
    pos = np.random.default_rng(3).uniform(0, 1, (N, 3)) @ BOX
    pos[ATOMS] = np.array([0.7, 0.7, 0.7]) + np.random.default_rng(4).uniform(-0.15, 0.15, (6, 3))
    for q, m, u in ((4, 5, [1.0, 0.2, 0.1]), (12, 30, [-0.3, 1.0, 0.4])):
        pos[m] = pos[q] + 0.15 * np.array(u) / np.linalg.norm(u)
    pos[5] = pos[5] + BOX[0]   # 在另一个映像里也要取最近的
    return pos, [{"inside": 4, "outside": 5, "distance_nm": 0.109}, {"inside": 12, "outside": 30, "distance_nm": 0.1}]


@pytest.mark.parametrize("twice", [False, True])
def test_link_atoms_equal_explicit_hydrogens(tmp_path, twice):
    """链接原子 = 真的在那个位置放 H:能量、每原子能量、力(分到里外两个原子)、维里都对得上。
    twice:同一个里面的原子(12)上补两个 H,如脯氨酸的 N(切 N–CA 和 N–CD)。"""
    jax.config.update("jax_enable_x64", True)
    pair_mlp.make_params(tmp_path / "p.npz", ["H", "O"], 3)
    pos, links = _linked()
    if twice:
        u = np.array([0.5, -0.8, 0.6])
        pos[33] = pos[12] + 0.147 * u / np.linalg.norm(u)
        links.append({"inside": 12, "outside": 33, "distance_nm": 0.101})
    m = pair_mlp.load({"params": str(tmp_path / "p.npz")}, SYM + ["H"] * len(links))
    r = region.check({"n_system": N, "atoms": ATOMS, "symbols": SYM, "links": links})
    w = region.RegionModel(m, r)
    inv = np.linalg.inv(BOX)

    def explicit(x, box=BOX):
        cap = []
        for k in links:
            u = x[k["outside"]] - x[k["inside"]]
            f = u @ np.linalg.inv(box); u = (f - np.round(f)) @ box
            cap.append(x[k["inside"]] + k["distance_nm"] * u / np.linalg.norm(u))
        y = np.concatenate([x[ATOMS], cap])
        return y, pair_mlp.reference(m, y, box)
    y, (e0, f0) = explicit(pos)
    pairs = export.brute_pairs(pos, BOX, m.rcut_nm)
    f, e, flag, v, ea = _run(w, N, pos, pairs, 800, w.member, keep=15)   # 6 个原子最多 15 对;链接边不占这些槽
    assert flag[0] == 0 and e[0] == pytest.approx(e0, rel=1e-5)
    assert ea.sum() == pytest.approx(e[0], rel=1e-9) and not ea[np.setdiff1d(np.arange(N), ATOMS)].any()
    h, F = 1e-5, np.zeros((N, 3))
    out = [k["outside"] for k in links]
    for a in ATOMS + out:   # 参照力:对显式 H 的能量差分
        for c in range(3):
            up, dn = pos.copy(), pos.copy()
            up[a, c] += h; dn[a, c] -= h
            F[a, c] = -(explicit(up)[1][0] - explicit(dn)[1][0]) / (2 * h)
    assert np.abs(F[out]).max() > 1e-3 * np.abs(F).max()   # 外面的原子确实受力
    assert np.abs(f - F).max() < 1e-4 * np.abs(F).max() and np.abs(f.sum(0)).max() < 1e-4 * np.abs(F).max()
    V, s = np.zeros((3, 3)), pos @ inv
    for a in range(3):
        for c in range(3):
            up, dn = BOX.copy(), BOX.copy()
            up[a, c] += h; dn[a, c] -= h
            V[a, c] = (explicit(s @ up, up)[1][0] - explicit(s @ dn, dn)[1][0]) / (2 * h)
    assert np.abs(v.reshape(3, 3) - V).max() < 1e-4 * np.abs(V).max()
    with pytest.raises(ValueError, match="shared edge vectors"):
        export.make_fn(w, N, None, True, 12, vec_in=True, superset=800, member=w.member)


class _Whole:
    """按坐标的模型,自己处理周期边界:所有原子对 exp(−3r²)·w_i w_j(最小镜像)。"""
    name = "whole"

    def energy_atoms(self, pos, box, g):
        jnp = jax.numpy
        w = jnp.arange(1.0, len(pos) + 1)
        i, j = np.triu_indices(len(pos), 1)
        d = pos[j] - pos[i]
        d = d - jnp.round(d @ jnp.linalg.inv(box)) @ box
        e = w[i] * w[j] * jnp.exp(-3 * jnp.sum(d * d, axis=1))
        return jnp.sum(e), jnp.zeros(len(pos)).at[i].add(0.5 * e).at[j].add(0.5 * e)

    def energy(self, pos, box, g):
        return self.energy_atoms(pos, box, g)[0]


def test_links_across_the_boundary_with_a_positions_model():
    """切断的键跨过盒子边界(坐标重新折回过):按坐标的模型也要把链接 H 放在对的方向;能量、力、维里与没折回时相同。"""
    jax.config.update("jax_enable_x64", True)
    pos, links = _linked()
    whole = pos.copy(); whole[5] -= BOX[0]                      # 每根键两端都在同一个映像里
    m = _Whole()
    w = region.RegionModel(m, region.check({"n_system": N, "atoms": ATOMS, "symbols": SYM, "links": links}))
    q = ("virial", "atom_energies")
    fn, _ = export.make_fn_positions(w, N, 0, q)
    run = lambda x: [np.asarray(v) for v in fn(x.astype(np.float32), BOX, np.zeros((N, 3), np.float32), np.zeros(1), np.zeros(1, np.int32), np.zeros(9), np.zeros(N))]  # noqa: E731
    cap = [whole[k["inside"]] + k["distance_nm"] * (whole[k["outside"]] - whole[k["inside"]]) / 0.15 for k in links]
    e0 = float(m.energy(jax.numpy.asarray(np.concatenate([whole[ATOMS], cap])), jax.numpy.asarray(BOX), None))
    ref = run(whole)
    assert ref[1][0] == pytest.approx(e0, rel=1e-6)
    moved = whole.copy(); moved[12] += BOX[1] - BOX[2]          # 里面的原子也换一个映像
    for x in (pos, moved):
        got = run(x)
        for a, b in zip((got[0], got[1], got[3], got[4]), (ref[0], ref[1], ref[3], ref[4])):
            assert np.abs(a - b).max() < 1e-5 * np.abs(b).max()
    free, _ = export.make_fn_positions(w, N, 0, ())             # 非周期:box 是单位阵
    e = free(whole.astype(np.float32), np.eye(3), np.zeros((N, 3), np.float32), np.zeros(1), np.zeros(1, np.int32))[1][0]
    assert float(e) == pytest.approx(float(m.energy(jax.numpy.asarray(np.concatenate([whole[ATOMS], cap])), jax.numpy.eye(3), None)), rel=1e-6)


def test_region_file_with_links(tmp_path):
    from openmm import app
    top = app.Topology(); ch = top.addChain(); res = top.addResidue("ALA", ch)
    at = [top.addAtom(n, app.Element.getBySymbol(s), res) for n, s in (("N", "N"), ("CA", "C"), ("CB", "C"), ("HB1", "H"), ("HB2", "H"), ("HB3", "H"))]
    for i, j in ((0, 1), (1, 2), (2, 3), (2, 4), (2, 5)):
        top.addBond(at[i], at[j])
    p = str(tmp_path / "r.json")
    r = region.write(p, top, [2, 3, 4, 5], links=True)
    assert r["links"] == [{"inside": 2, "outside": 1, "distance_nm": 0.109}] and region.load(p) == r
    assert "links" not in region.write(p, top, list(range(6)), links=True)
    with pytest.raises(ValueError, match="links=True to cap"):
        region.write(p, top, [2, 3, 4, 5])
    assert region.write(p, top, [0], links=True)["links"] == [{"inside": 0, "outside": 1, "distance_nm": 0.101}]
    assert region.write(p, top, [1], links=True, link_distance_nm={"C": 0.11})["links"][0]["distance_nm"] == 0.11
    assert region.write(p, top, [0], links=True, link_distance_nm={"C": 0.11})["links"][0]["distance_nm"] == 0.101   # 没给的元素用缺省值
    assert [k["distance_nm"] for k in region.write(p, top, [1], links=True, link_distance_nm=0.12)["links"]] == [0.12, 0.12]
    with pytest.raises(ValueError, match="give link_distance_nm"):
        region.write(p, top, [3], links=True)
    for bad in ({"inside": 1, "outside": 0, "distance_nm": 0.1}, {"inside": 2, "outside": 3, "distance_nm": 0.1}, {"inside": 2, "outside": 1, "distance_nm": 0}):
        with pytest.raises(ValueError, match="a link needs"):
            region.check({"n_system": 6, "atoms": [2, 3], "symbols": ["C", "H"], "links": [bad]})


def _peptide(names):
    """只有主链的多肽 Topology(PRO 的 N 上没有 H,有 CD);返回 topology 和 {(残基, 原子名): 下标}。"""
    from openmm import app
    top, at = app.Topology(), {}
    ch = top.addChain()
    for i, name in enumerate(names):
        res = top.addResidue(name, ch)
        for a in ("N", "CD" if name == "PRO" else "H", "CA", "HA", "C", "O"):
            at[i, a] = top.addAtom(a, app.Element.getBySymbol(a[0]), res)
        for a, b in (("N", "CD" if name == "PRO" else "H"), ("N", "CA"), ("CA", "HA"), ("CA", "C"), ("C", "O")) + ((("CD", "CA"),) if name == "PRO" else ()):
            top.addBond(at[i, a], at[i, b])
        if i:
            top.addBond(at[i - 1, "C"], at[i, "N"])
    return top, {k: v.index for k, v in at.items()}


def test_residue_with_its_peptide_bonds(tmp_path):
    """残基进区域:两侧的肽键整个带上,切 CA–C 和 N–CA。"""
    top, at = _peptide(["ALA", "VAL", "SER", "PRO", "GLY", "ALA"])
    p, own = str(tmp_path / "r.json"), lambda i: [v for (j, _a), v in at.items() if j == i]
    a = region.peptide_atoms(top, [1])
    assert a == sorted(own(1) + [at[0, "C"], at[0, "O"], at[2, "N"], at[2, "H"]])
    assert region.write(p, top, a, links=True)["links"] == [
        {"inside": at[0, "C"], "outside": at[0, "CA"], "distance_nm": 0.109}, {"inside": at[2, "N"], "outside": at[2, "CA"], "distance_nm": 0.101}]
    # 后面是脯氨酸:它的 N 上补两个 H
    links = region.write(p, top, region.peptide_atoms(top, [2]), links=True)["links"]
    assert {(k["inside"], k["outside"]) for k in links} == {(at[1, "C"], at[1, "CA"]), (at[3, "N"], at[3, "CA"]), (at[3, "N"], at[3, "CD"])}
    # 连着的两个残基之间不切;链端没有肽键的一头不加
    assert region.peptide_atoms(top, [1, 0]) == sorted(own(0) + own(1) + [at[2, "N"], at[2, "H"]])
    with pytest.raises(ValueError, match="residue 9"):
        region.peptide_atoms(top, [9])
    # 只隔一个残基:中间那个 CA 两边都切,两个链接 H 挤在一起,提醒但照写
    with pytest.warns(UserWarning, match="more than one link H"):
        assert len(region.write(p, top, region.peptide_atoms(top, [0, 2]), links=True)["links"]) == 4


def test_overlapping_regions_count_every_pair_once():
    regions = {"a": [5, 0, 1, 2, 3], "b": [2, 3, 4], "c": [3, 4, 5, 6], "far": [10, 11], "a_again": [0, 1, 2, 3, 5]}
    terms = region.overlap_terms(regions)
    for i in range(12):
        for j in range(i + 1):
            n = sum(t["weight"] for t in terms if {i, j} <= set(t["atoms"]))
            assert n == any({i, j} <= set(v) for v in regions.values()), (i, j)
    assert region.overlap_terms({"x": [2, 0], "y": [7]}) == [{"regions": ["x"], "atoms": [2, 0], "weight": 1}, {"regions": ["y"], "atoms": [7], "weight": 1}]
    assert [region.ranges(a) for a in ([3, 1, 2, 9], [4], [0, 2])] == ["1-3,9", "4", "0,2"]


def test_shared_forms_need_a_superset_capacity(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps({"n_system": 3, "atoms": [0], "symbols": ["H"]}))
    with pytest.raises(SystemExit, match="needs --superset-capacity"):
        export.main(["--model", "molink.jaxmlp.models.pair_mlp:load", "--region", str(tmp_path / "r.json"), "--shared-vec", "--pair-capacity", "5",
                     "--out", str(tmp_path / "o")])


def test_mm_terms_inside():
    s = mm.System()
    for _ in range(5):
        s.addParticle(1.0)
    b = mm.HarmonicBondForce()
    b.addBond(0, 1, 0.1, 100.0), b.addBond(1, 2, 0.1, 100.0), b.addBond(2, 3, 0.1, 100.0)
    nb = mm.NonbondedForce()
    for _ in range(5):
        nb.addParticle(0.1, 0.3, 0.5)
    nb.addException(0, 1, 0, 0.1, 0)
    nb.addException(1, 2, 0.005, 0.3, 0.25)
    s.addForce(b), s.addForce(nb), s.addConstraint(0, 1, 0.1)
    assert region.mm_terms_inside(s, [0, 1, 2]) == {"bonded": {"HarmonicBondForce": 2}, "nonbonded_pairs": 2, "constraints": 1}
    from molink.system_patch import apply_patches
    apply_patches(s, [{"op": "mask_region_bonded", "atoms": [0, 1, 2]}, {"op": "add_nonbonded_exclusions", "atoms": [0, 1, 2], "on_conflict": "zero"}])
    assert region.mm_terms_inside(s, [0, 1, 2]) == {"bonded": {}, "nonbonded_pairs": 0, "constraints": 1}
