"""`molink doctor`:运行前自检(2026-12-22,F1;docs/DESIGN_2026-12-18_SUBSTRATE_SYSTEM_PATCH_AND_ENSEMBLE_RUNTIME.md §3.4)。
只读:不改环境、不建 Context;是单独的命令,不拦任何运行。有 error 时退出码 1,每条都带修复办法。

  molink doctor [--compose spec.yaml] [--lib X.so]… [--model DIR]… [--check-nfs] [--json OUT]
      没给 --compose / --lib / --model 时检查环境变量指向的库(MOLINK_JAX_MLP_LIB、MOLINK_EDGE_BUILDER_LIB、MOLINK_BUFFER_STATS_LIB、MOLINK_KC_MODULE、
      OPENMM_KOKKOS_PLUGIN_DIR)。
  molink doctor --record build/build_manifest.json LIB…     把这些产物的信息记进构建清单(同一路径覆盖旧的一条)

检查:库在不在、CPU 指令集(AVX-512)、内嵌的 GPU 架构、ABI 版本、与构建清单是否一致;导出模型的架构与文件;厂商库(cueq)的
环境变量与预加载库(以及它们是不是在 NFS 上);--check-nfs 时直读一遍与缓存内容比对(别的机器刚写的文件可能读到旧内容)。
GPU 架构直接从 fatbin 头里读,不需要 CUDA 工具;CPU 指令集要 objdump(没有就写"没查")。
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import functools
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "build", "build_manifest.json")
_FAT_MAGIC = struct.pack("<I", 0xBA55ED50)
_LIB_ENV = ("MOLINK_JAX_MLP_LIB", "MOLINK_EDGE_BUILDER_LIB", "MOLINK_BUFFER_STATS_LIB", "MOLINK_KC_MODULE")


# ---- 读二进制

def gpu_code(path: str) -> dict:
    """库里内嵌的 GPU 代码:{"cubin": [架构号…], "ptx": [...]}(fatbin 头逐项读;与 cuobjdump --list-elf / --list-ptx 一致)。"""
    out = {"cubin": set(), "ptx": set()}
    if os.path.getsize(path) == 0:
        return {"cubin": [], "ptx": []}
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as m:
        p = m.find(_FAT_MAGIC)
        while p >= 0:
            try:
                _magic, _ver, hsize, fsize = struct.unpack_from("<IHHQ", m, p)
                q, end = p + hsize, min(p + hsize + fsize, len(m))
                while q + 32 <= end:
                    kind, _v, esize, dsize = struct.unpack_from("<HHIQ", m, q)
                    arch, = struct.unpack_from("<I", m, q + 28)
                    if kind not in (1, 2) or esize < 32:
                        break
                    if 10 <= arch <= 999:
                        out["ptx" if kind == 1 else "cubin"].add(arch)
                    q += esize + dsize
            except struct.error:
                pass
            p = m.find(_FAT_MAGIC, p + 4)
    return {k: sorted(v) for k, v in out.items()}


@functools.lru_cache(maxsize=None)
def uses_avx512(path: str):
    """代码段里有没有 AVX-512 指令(zmm / 掩码寄存器);没有 objdump 时 None。"""
    exe = shutil.which("objdump")
    if not exe:
        return None
    pr = subprocess.Popen([exe, "-d", "--no-show-raw-insn", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                          errors="replace")
    pat = re.compile(r"%zmm|\{%k[1-7]\}|%[xy]mm(?:1[6-9]|2\d|3[01])\b")
    try:
        return any(pat.search(ln) for ln in pr.stdout)
    finally:
        pr.kill()
        pr.stdout.close()
        pr.wait()


def _is_elf(path: str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(4) == b"\x7fELF"


def _compiler(path: str):
    exe = shutil.which("readelf")
    if not exe:
        return None
    t = subprocess.run([exe, "-p", ".comment", path], capture_output=True, text=True, errors="replace").stdout
    return sorted(set(re.findall(r"\]\s+(.*\S)", t)))


_PROBE = r"""
import ctypes, json, sys
try:
    import openmm            # as in a real run: its libraries are loaded first and reused by soname (otherwise the RPATH of a
except ImportError:          # library built elsewhere is read, e.g. a whole conda environment over NFS)
    pass
for p in sys.argv[1:]:
    r = {}
    try:
        lib = ctypes.CDLL(p)
        for n in ("molink_abi_version", "kc_abi_version"):
            f = getattr(lib, n, None)
            if f is not None:
                f.restype = ctypes.c_uint32
                r[n] = f()
    except OSError as e:
        r = {"error": str(e)}
    print("DOCTOR " + json.dumps(r), flush=True)
"""


def abi_versions(paths: list) -> list:
    """每个库的 {"molink_abi_version" / "kc_abi_version": 值},装不上时 {"error": 原因}。在一个子进程里依次装(顺序同真实运行:先
    openmm);某个库让进程崩掉时记在它头上,从下一个继续。"""
    import sys
    out = []
    while len(out) < len(paths):
        rest = paths[len(out):]
        p = subprocess.run([sys.executable, "-c", _PROBE, *rest], capture_output=True, text=True, errors="replace")
        got = [json.loads(ln[7:]) for ln in p.stdout.splitlines() if ln.startswith("DOCTOR ")]
        out += got
        if len(got) < len(rest):
            why = f"signal {-p.returncode}" if p.returncode < 0 else (p.stderr.strip().splitlines() or [f"exit {p.returncode}"])[-1]
            out.append({"error": f"loading it ends the process ({why})"})
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---- 本机

def cpu_has_avx512(cpuinfo="/proc/cpuinfo") -> bool:
    with open(cpuinfo) as fh:
        return next((" avx512f" in ln for ln in fh if ln.startswith("flags")), False)


def device_arch():
    """GPU 0 的架构号(75、120……);没有 GPU 时 None。"""
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        dev, a, b = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), 0) or cu.cuDeviceGetAttribute(ctypes.byref(a), 75, dev) \
                or cu.cuDeviceGetAttribute(ctypes.byref(b), 76, dev):   # COMPUTE_CAPABILITY_MAJOR / MINOR
            return None
        return 10 * a.value + b.value
    except OSError:
        return None


def fs_type(path: str) -> str:
    best = ("", "")
    path = os.path.realpath(path)
    with open("/proc/mounts") as fh:
        for ln in fh:
            f = ln.split()
            mp = f[1].replace("\\040", " ")
            if (path == mp or path.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best[0]):
                best = (mp, f[2])
    return best[1]


def runs_on(code: dict, arch: int):
    """"cubin"(直接能跑)| "ptx"(驱动现编)| None(跑不了)。cubin 只在同一主版本、不低于编译架构的卡上能跑。"""
    if any(a // 10 == arch // 10 and a <= arch for a in code["cubin"]):
        return "cubin"
    return "ptx" if any(a <= arch for a in code["ptx"]) else None


# ---- 检查

class Report:
    def __init__(self):
        self.rows = []

    def add(self, level, subject, message, fix=None):
        self.rows.append({"level": level, "subject": subject, "message": message, **({"fix": fix} if fix else {})})

    @property
    def errors(self):
        return sum(r["level"] == "error" for r in self.rows)

    def text(self):
        tag = {"ok": "ok   ", "note": "note ", "warning": "WARN ", "error": "ERROR"}
        out = []
        for r in self.rows:
            out.append(f"[{tag[r['level']]}] {r['subject']}: {r['message']}")
            if r.get("fix"):
                out.append(f"        fix: {r['fix']}")
        n = sum(r["level"] == "warning" for r in self.rows)
        return "\n".join(out + [f"molink doctor: {self.errors} error(s), {n} warning(s)"])


def read_manifest(path=MANIFEST) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            return {a["path"]: a for a in json.load(fh)["artifacts"]}
    except (OSError, ValueError, KeyError):
        return {}


def check_library(rep: Report, path: str, arch, avx512_cpu: bool, manifest: dict, load) -> None:
    """load(路径) → 这个库的 abi_versions 结果。"""
    path = os.path.abspath(path)
    name = os.path.join(os.path.basename(os.path.dirname(path)), os.path.basename(path))
    if not os.path.isfile(path):
        rep.add("error", name, f"{path} does not exist", "build it (scripts/build_all.sh) or correct the path")
        return
    if not _is_elf(path):
        rep.add("error", name, f"{path} is not a shared library", "rebuild it (scripts/build_all.sh)")
        return
    bad = rep.errors
    vec = uses_avx512(path)
    if vec and not avx512_cpu:
        rep.add("error", name, "contains AVX-512 instructions, this CPU has none (it would stop with SIGILL)",
                "rebuild with the conda compiler: scripts/build_all.sh (not the system g++ of the build host)")
    code = gpu_code(path)
    how = None
    if arch is not None and (code["cubin"] or code["ptx"]):
        how = runs_on(code, arch)
        if how is None:
            rep.add("error", name, f"has no GPU code for this card (sm_{arch}); it has cubin {code['cubin']}, ptx {code['ptx']}",
                    f"rebuild with sm_{arch}: ARCHS=\"{arch}\" scripts/build_all.sh <tag>")
    abi = {} if rep.errors > bad else load(path)  # 已知装不了的不再装
    if "error" in abi:
        rep.add("error", name, f"cannot be loaded: {abi['error']}", "check LD_LIBRARY_PATH / the environment it was built against")
    rec = manifest.get(path)
    if rec and rec.get("sha256") != _sha256(path):
        rep.add("warning", name, "differs from the build manifest (rebuilt since, or this machine reads an old cached copy)",
                "molink doctor --check-nfs --lib …, or record it again with --record")
    if rep.errors == bad:
        bits = ["avx512 not checked (no objdump)"] if vec is None else []
        if code["cubin"] or code["ptx"]:
            bits.append("no GPU here, arch not checked" if arch is None else
                        f"sm_{arch}: {'built in' if how == 'cubin' else 'compiled from ptx by the driver at first load'}")
        bits += [f"{k} {v}" for k, v in abi.items()]
        rep.add("ok", name, ", ".join(bits) or "loads")


def check_model(rep: Report, d: str, arch, env=None) -> None:
    from molink.jaxmlp import vendor
    name = os.path.basename(os.path.normpath(d))
    try:
        with open(os.path.join(d, "meta.json")) as fh:
            meta = json.load(fh)
    except (OSError, ValueError) as e:
        rep.add("error", name, f"no readable meta.json in {d} ({type(e).__name__})", "export it again (molink.jaxmlp.export)")
        return
    bad = rep.errors
    if not os.path.isfile(os.path.join(d, "model.pjrt")):
        rep.add("error", name, "model.pjrt is missing (exported but not compiled)", "compile it on this card with jaxc")
    want = str(meta.get("arch") or "")
    if arch is not None and want and want != f"sm_{arch}":
        rep.add("error", name, f"compiled for {want}, this card is sm_{arch}", "run jaxc on this card into a separate model directory")
    elif arch is not None and not want:
        rep.add("note", name, "meta.json does not say which card model.pjrt was compiled for")
    for p in vendor.problems(d, env):
        rep.add("error", name, p, "set it in the run script (not in code) / correct the library path: python -m molink.jaxmlp.vendor check DIR")
    for v in vendor.read(d):
        slow = [p for p in [*v.get("preload_libs", []), v.get("ops_library")] if p and os.path.exists(p) and fs_type(p).startswith("nfs")]
        if slow:
            rep.add("warning", name, f"{len(slow)} vendor libraries are on NFS (the first start reads them cold): {slow[0]} …",
                    "point the model at a local copy: python -m molink.jaxmlp.vendor localize")
    if rep.errors == bad:
        rep.add("ok", name, f"form {meta.get('form')}, {want or 'arch not recorded'}")


def check_nfs(rep: Report, paths: list) -> None:
    """直读(O_DIRECT)与缓存读比对。直读之后本机缓存通常也更新了,所以报出来的同时多半已经修好,再跑一次即知。"""
    dd = shutil.which("dd")
    for p in paths:
        if not os.path.isfile(p) or not fs_type(p).startswith("nfs"):
            continue
        cached = _sha256(p)
        r = subprocess.run([dd, f"if={p}", "iflag=direct", "bs=1M", "status=none"], capture_output=True)
        if r.returncode:
            rep.add("warning", os.path.basename(p), f"direct read failed: {r.stderr.decode(errors='replace').strip()}", "run the check again")
        elif hashlib.sha256(r.stdout).hexdigest() != cached:
            rep.add("error", os.path.basename(p), f"this machine read an old copy of {p}", "run the check again; start the job when it passes")
        else:
            rep.add("ok", os.path.basename(p), "cached and direct reads agree")


def _from_compose(path: str) -> tuple:
    from molink.compose import load_spec
    spec = load_spec(path)
    libs, models = [spec["execution"].get("edge_builder")], []
    for c in spec["components"]:
        i = c["instance"]
        libs.append(i.get("module"))
        for m in i.get("modules") or []:
            libs.append(m.get("library"))
            cfg = m.get("config")
            if isinstance(cfg, dict) and cfg.get("meta"):
                models.append(os.path.dirname(cfg["meta"]))
        models += [i["model_dir"]] if i.get("model_dir") else []
        models += i.get("model_dirs") or []
    return [x for x in libs if x], models


def diagnose(compose=None, libs=(), models=(), nfs=False, env=None, arch="auto", avx512_cpu=None, manifest=MANIFEST) -> Report:
    env = os.environ if env is None else env
    rep = Report()
    arch = device_arch() if arch == "auto" else arch
    avx = cpu_has_avx512() if avx512_cpu is None else avx512_cpu
    rep.add("ok" if arch else "note", "machine", f"GPU {'sm_' + str(arch) if arch else 'not found'}, CPU {'with' if avx else 'without'} AVX-512")
    libs, models = list(libs), list(models)
    if compose:
        a, b = _from_compose(compose)
        libs, models = libs + a, models + b
    if compose or not (libs or models):
        libs += [env[v] for v in _LIB_ENV if env.get(v)]
        pd = env.get("OPENMM_KOKKOS_PLUGIN_DIR")
        if not pd:
            rep.add("warning", "OPENMM_KOKKOS_PLUGIN_DIR", "not set: the MOLINKForce plugin will not be loaded",
                    "set it to <build>/cuda/plugins and put <build>/cuda/python on PYTHONPATH")
        elif not os.path.isdir(pd):
            rep.add("error", "OPENMM_KOKKOS_PLUGIN_DIR", f"{pd} is not a directory", "set it to <build>/cuda/plugins")
        else:
            libs += [os.path.join(pd, f) for f in sorted(os.listdir(pd)) if f.endswith(".so")]
    seen = read_manifest(manifest)
    libs = list(dict.fromkeys(os.path.abspath(p) for p in libs))
    cache = {}

    def load(path):  # 第一次要用时把还没装过的库一次装完
        if path not in cache:
            todo = [p for p in libs if p not in cache and os.path.isfile(p) and _is_elf(p)
                    and not (uses_avx512(p) and not avx)]
            cache.update(zip(todo, abi_versions(todo)))
        return cache[path]
    for p in libs:
        check_library(rep, p, arch, avx, seen, load)
    models = list(dict.fromkeys(os.path.abspath(d) for d in models))
    for d in models:
        check_model(rep, d, arch, env)
    if nfs:
        check_nfs(rep, libs + [os.path.join(d, f) for d in models for f in ("model.pjrt", "meta.json")])
    return rep


def artifact_info(path: str) -> dict:
    st = os.stat(path)
    code = gpu_code(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "sha256": _sha256(path),
            "built": _dt.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds"),
            "cuda_cubin": code["cubin"], "cuda_ptx": code["ptx"], "avx512": uses_avx512(path), "compiler": _compiler(path),
            "abi": abi_versions([path])[0]}


def record(manifest: str, paths: list) -> dict:
    """把产物信息写进构建清单(原子替换)。"""
    have = read_manifest(manifest)
    for p in paths:
        i = artifact_info(p)
        have[i["path"]] = i
    d = {"molink_build_manifest": 1, "artifacts": [have[k] for k in sorted(have)]}
    os.makedirs(os.path.dirname(os.path.abspath(manifest)), exist_ok=True)
    tmp = f"{manifest}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, manifest)
    return d


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--compose", help="composition file (molink.compose): check every library and model it uses")
    p.add_argument("--lib", action="append", default=[], help="a module / plugin .so")
    p.add_argument("--model", action="append", default=[], help="a molink.jaxmlp.export directory")
    p.add_argument("--check-nfs", action="store_true", help="compare cached and direct reads of the files")
    p.add_argument("--json", help="also write the findings here")
    p.add_argument("--record", metavar="MANIFEST", help="record the given libraries in a build manifest instead of checking")
    p.add_argument("paths", nargs="*", help="libraries for --record")


def run(args) -> int:
    if args.record:
        d = record(args.record, args.paths)
        print(f"{args.record}: {len(args.paths)} recorded, {len(d['artifacts'])} in total")
        return 0
    try:
        rep = diagnose(args.compose, args.lib + args.paths, args.model, args.check_nfs)
    except (OSError, ValueError) as e:
        print(f"molink doctor: {e}")
        return 1
    print(rep.text())
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rep.rows, fh, indent=1, ensure_ascii=False)
    return 1 if rep.errors else 0
