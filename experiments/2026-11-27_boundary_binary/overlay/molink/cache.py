"""Module cache (DKMS-like lifecycle, v0 subset).

Cache key = sha256 over: name, version, abi_version, target arch (optional),
and the checksum of every file in the module directory. Excludes .git,
__pycache__, runs/. Dynamic coordinates / RNG state / velocities are runtime
state and never part of the key (ARCH §9.3).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil

IGNORE_DIRS = {".git", "__pycache__", "runs", ".cache", "build"}
KEY_VERSION = 1


def cache_root() -> str:
    return os.environ.get("MOLINK_CACHE", os.path.expanduser("~/.molink/cache"))


def _iter_files(module_dir: str):
    for dirpath, dirnames, filenames in os.walk(module_dir):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for fn in sorted(filenames):
            yield os.path.join(dirpath, fn)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_key(module_dir: str, arch: str | None = None) -> dict:
    """Return {'key', 'files', 'name', 'version', 'abi_version'} for a module dir."""
    from .manifest import load_manifest

    manifest_path = None
    for cand in ("manifest.yaml", "manifest.yml", "manifest.json"):
        p = os.path.join(module_dir, cand)
        if os.path.exists(p):
            manifest_path = p
            break
    if manifest_path is None:
        raise FileNotFoundError(f"no manifest.yaml|yml|json in {module_dir}")
    m = load_manifest(manifest_path)

    files = {}
    for path in _iter_files(module_dir):
        rel = os.path.relpath(path, module_dir)
        files[rel] = _sha256_file(path)
    payload = {
        "key_version": KEY_VERSION,
        "name": m.get("name"),
        "version": m.get("version"),
        "abi_version": m.get("abi_version"),
        "arch": arch,
        "files": files,
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return {
        "key": hashlib.sha256(blob).hexdigest(),
        "payload": payload,
        "name": m.get("name"),
        "version": m.get("version"),
        "abi_version": m.get("abi_version"),
        "arch": arch,
    }


def install(module_dir: str, arch: str | None = None, validate: bool = True) -> dict:
    """Validate (optional), copy into cache/<key>/, update index.json."""
    from .manifest import load_manifest, validate_manifest

    if validate:
        manifest_path = None
        for cand in ("manifest.yaml", "manifest.yml", "manifest.json"):
            p = os.path.join(module_dir, cand)
            if os.path.exists(p):
                manifest_path = p
                break
        if manifest_path is None:
            raise FileNotFoundError(f"no manifest in {module_dir}")
        res = validate_manifest(load_manifest(manifest_path), subject=manifest_path)
        if not res.ok:
            raise ValueError(f"manifest invalid, refusing to install:\n{res.summary()}")

    info = compute_key(module_dir, arch=arch)
    root = cache_root()
    dest = os.path.join(root, info["key"])
    if os.path.isdir(dest):
        shutil.rmtree(dest)  # same key => identical content; keep dir fresh
    shutil.copytree(module_dir, dest,
                    ignore=shutil.ignore_patterns(*IGNORE_DIRS))

    index_path = os.path.join(root, "index.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as fh:
            index = json.load(fh)
    index[info["key"]] = {
        "name": info["name"],
        "version": info["version"],
        "abi_version": info["abi_version"],
        "arch": info["arch"],
        "files": len(info["payload"]["files"]),
        "path": dest,
    }
    os.makedirs(root, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2, sort_keys=True)
    return index[info["key"]] | {"key": info["key"]}


def list_entries() -> list:
    index_path = os.path.join(cache_root(), "index.json")
    if not os.path.exists(index_path):
        return []
    with open(index_path, "r", encoding="utf-8") as fh:
        index = json.load(fh)
    return [v | {"key": k} for k, v in sorted(index.items())]


def invalidate(name_or_key: str) -> int:
    """Remove cache entries matching a module name or exact key. Returns count."""
    root = cache_root()
    index_path = os.path.join(root, "index.json")
    if not os.path.exists(index_path):
        return 0
    with open(index_path, "r", encoding="utf-8") as fh:
        index = json.load(fh)
    doomed = [k for k, v in index.items() if k == name_or_key or v.get("name") == name_or_key]
    for k in doomed:
        d = index.pop(k)
        if os.path.isdir(d.get("path", "")):
            shutil.rmtree(d["path"])
    if doomed:
        with open(index_path, "w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=2, sort_keys=True)
    return len(doomed)
