"""旧版 molink run(molink/cli.py.bak_20261207)force_provider 中断复现(2026-12-07)。用法:repro_cli_old.py <old|new> <outdir>"""
import importlib.util, json, os, shutil, sys
from unittest import mock
ROOT = "/home/ruigengji/molink"
which, out = sys.argv[1], os.path.abspath(sys.argv[2])
if which == "old":
    import importlib.machinery
    spec = importlib.util.spec_from_file_location("molink.cli_old", f"{ROOT}/molink/cli.py.bak_20261207", loader=importlib.machinery.SourceFileLoader("molink.cli_old", f"{ROOT}/molink/cli.py.bak_20261207"))
    cli = importlib.util.module_from_spec(spec); sys.modules["molink.cli_old"] = cli; spec.loader.exec_module(cli)
else:
    import molink.cli as cli
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
ip = os.path.join(out, "instance.json"); json.dump({"k": 200.0, "force_group": 3}, open(ip, "w"))
argv = ["run", "--manifest", f"{ROOT}/molink/forces/manifests/demo_harmonic.yaml", "--instance", ip,
        "--driver", "molink.runtime.demo:build_force_provider_md"]
A, B = os.path.join(out, "A"), os.path.join(out, "B")
print("A continuous 150:", cli.main(argv + ["--total-steps", "150", "--out", A]))
print("B to 50:", cli.main(argv + ["--total-steps", "50", "--out", B]))
real = os.replace
def flaky(src, dst):
    if os.path.basename(dst) == "state.json":
        raise OSError("injected")
    return real(src, dst)
with mock.patch.object(cli.os, "replace", side_effect=flaky):
    print("B to 100 with injected failure:", cli.main(argv + ["--total-steps", "100", "--out", B]))
print("B state.json:", json.load(open(os.path.join(B, "state.json"))))
print("B resume to 100:", cli.main(argv + ["--total-steps", "100", "--out", B, "--resume"]))
a = open(os.path.join(A, "energies.csv")).read().strip().splitlines()
b = open(os.path.join(B, "energies.csv")).read().strip().splitlines()
print("A rows:", *a[1:], sep="\n  ")
print("B rows:", *b[1:], sep="\n  ")
