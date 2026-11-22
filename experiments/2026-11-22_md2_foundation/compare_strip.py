"""对比两个基线目录:去掉指定的新增键(如 explain.cse)后逐文件比较 JSON。用法:compare_strip.py A B key.path ..."""
import json, os, sys
a, b, keys = sys.argv[1], sys.argv[2], [k.split(".") for k in sys.argv[3:]]
def strip(o):
    for path in keys:
        cur = o
        for k in path[:-1]:
            cur = cur.get(k) if isinstance(cur, dict) else None
            if cur is None:
                break
        if isinstance(cur, dict):
            cur.pop(path[-1], None)
    return o
bad, added = [], {}
for f in sorted(os.listdir(a)):
    ja, jb = json.load(open(os.path.join(a, f))), json.load(open(os.path.join(b, f)))
    for path in keys:
        cur = jb
        for k in path:
            cur = cur.get(k) if isinstance(cur, dict) else None
        if cur is not None:
            added.setdefault(".".join(path), []).append(f)
    if strip(ja) != strip(jb):
        bad.append(f)
print("files", len(os.listdir(a)), "differ after strip:", bad)
for k, fs in added.items():
    print(k, "added in", len(fs), "files:", sorted({x.split(".")[0] for x in fs}))
