"""molink doctor(2026-12-22,F1,验收 E4):负向用例都给 error、退出码 1 和修复办法。二进制用例现场用 gcc 编。"""
import json
import os
import shutil
import struct
import subprocess

import pytest

from molink import doctor

CC = shutil.which("gcc") or shutil.which("cc")


def _lib(path, body="", flags=(), fat=()):
    """小 .so;fat = [(kind, arch)…]:把手写的 fatbin 头放进只读数据段。"""
    doctor.uses_avx512.cache_clear()
    src = str(path) + ".c"
    blob = b""
    if fat:
        ents = b"".join(struct.pack("<HHIQIIIII", k, 1, 64, 8, 0, 0, 0, 0, 0)[:28] + struct.pack("<I", a) + b"\0" * 32 + b"\0" * 8
                        for k, a in fat)
        blob = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(ents)) + ents
    arr = f"const unsigned char fat[] = {{{','.join(map(str, blob))}}};\n" if blob else ""
    with open(src, "w") as fh:
        fh.write(arr + body + "\nunsigned molink_abi_version(void){return 1;}\n")
    subprocess.run([CC, "-shared", "-fPIC", "-O1", *flags, src, "-o", str(path)], check=True)
    return str(path)


def _rows(rep, level):
    return [r for r in rep.rows if r["level"] == level]


@pytest.mark.skipif(not CC, reason="no C compiler")
def test_gpu_architecture(tmp_path):
    so = _lib(tmp_path / "a.so", fat=[(2, 75), (1, 75), (2, 120)])
    assert doctor.gpu_code(so) == {"cubin": [75, 120], "ptx": [75]}
    only = _lib(tmp_path / "b.so", fat=[(2, 75)])
    ok = doctor.diagnose(libs=[so, only], arch=75, manifest="none")
    assert ok.errors == 0 and "molink_abi_version 1" in ok.text()
    (e,) = _rows(doctor.diagnose(libs=[so, only], arch=120, manifest="none"), "error")
    assert "no GPU code for this card (sm_120)" in e["message"] and "ARCHS=\"120\"" in e["fix"]
    assert doctor.runs_on({"cubin": [86], "ptx": []}, 89) == "cubin" and doctor.runs_on({"cubin": [89], "ptx": []}, 86) is None
    assert doctor.runs_on({"cubin": [75], "ptx": [75]}, 120) == "ptx"


@pytest.mark.skipif(not CC or not shutil.which("objdump") or os.uname().machine != "x86_64", reason="needs gcc and objdump on x86-64")
def test_avx512_on_a_cpu_without_it(tmp_path):
    body = "#include <immintrin.h>\nvoid f(double*x){_mm512_storeu_pd(x,_mm512_add_pd(_mm512_loadu_pd(x),_mm512_set1_pd(1)));}"
    so = _lib(tmp_path / "v.so", body, ["-mavx512f"])
    plain = _lib(tmp_path / "p.so", "double g(double x){return x*x;}")
    rep = doctor.diagnose(libs=[so, plain], arch=None, avx512_cpu=False, manifest="none")
    (e,) = _rows(rep, "error")
    assert "AVX-512" in e["message"] and "build_all.sh" in e["fix"] and e["subject"].endswith("v.so")
    assert doctor.diagnose(libs=[plain], arch=None, avx512_cpu=False, manifest="none").errors == 0


def _model(d, **meta):
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"format": "molink.jaxmlp/1", "form": "edges", **meta}))
    (d / "model.pjrt").write_text("x")
    return str(d)


def test_models_and_vendor_environment(tmp_path):
    from molink.jaxmlp import vendor
    m = _model(tmp_path / "cue", arch="sm_75")
    lib = tmp_path / "libcue.so"
    lib.write_text("x")
    vendor.write(m, [vendor.cueq_entry([str(lib)], str(lib), {})])
    (e,) = _rows(doctor.diagnose(models=[m], arch=75, env={}), "error")
    assert "CUEQUIVARIANCE_OPS_U1D_ALGOS" in e["message"] and e["fix"]
    env = {"CUEQUIVARIANCE_OPS_U1D_ALGOS": "4"}
    assert doctor.diagnose(models=[m], arch=75, env=env).errors == 0
    (e,) = _rows(doctor.diagnose(models=[m], arch=120, env=env), "error")
    assert "compiled for sm_75, this card is sm_120" in e["message"]


@pytest.mark.skipif(not CC, reason="no C compiler")
def test_manifest_and_command_line(tmp_path, monkeypatch, capsys):
    from molink.cli import main
    so = _lib(tmp_path / "m.so")
    man = str(tmp_path / "manifest.json")
    assert main(["doctor", "--record", man, so]) == 0
    (a,) = json.load(open(man))["artifacts"]
    assert a["path"] == so and a["abi"] == {"molink_abi_version": 1} and a["avx512"] in (False, None)
    assert not _rows(doctor.diagnose(libs=[so], arch=None, manifest=man), "warning")
    _lib(tmp_path / "m.so", "int other(void){return 3;}")
    (w,) = _rows(doctor.diagnose(libs=[so], arch=None, manifest=man), "warning")
    assert "differs from the build manifest" in w["message"]
    capsys.readouterr()
    assert main(["doctor", "--lib", so]) == 0
    assert main(["doctor", "--lib", str(tmp_path / "missing.so"), "--json", str(tmp_path / "r.json")]) == 1
    assert "does not exist" in capsys.readouterr().out and json.load(open(tmp_path / "r.json"))
    bad = tmp_path / "text.so"
    bad.write_text("not elf")
    assert main(["doctor", "--lib", str(bad)]) == 1
    broken = _lib(tmp_path / "u.so", "extern int nowhere; int h(void){return nowhere;}")
    assert "cannot be loaded" in doctor.diagnose(libs=[broken], arch=None, manifest="none").text()


@pytest.mark.skipif(not CC, reason="no C compiler")
def test_a_library_that_kills_the_process_is_named(tmp_path):
    a, c = _lib(tmp_path / "a.so"), _lib(tmp_path / "c.so")
    b = _lib(tmp_path / "b.so", "#include <signal.h>\n__attribute__((constructor)) static void f(void){raise(SIGILL);}")
    r = doctor.abi_versions([a, b, c])
    assert r[0] == r[2] == {"molink_abi_version": 1} and "signal 4" in r[1]["error"]
