"""2026-12-16_multi_context/two_contexts.py,但登记的提交前检查一律不登记:只剩插件的 checkModuleStatuses(ABI v1)。"""
import runpy

from molink.runtime import commit_checks

commit_checks.register = lambda *a, **k: None
runpy.run_path("<repo>/experiments/2026-12-16_multi_context/two_contexts.py", run_name="__main__")
