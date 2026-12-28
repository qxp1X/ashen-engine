"""All of Ashen works through one core, mac/studio/crew.py. Nothing beside it may start helpers or say how many it wants.

Modified 2026-12-28 by qxp1X, unofficial Linux work: every file is searched, and each exception is named.
"""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
CORE = {f"mac/studio/{name}.py" for name in ("crew", "once", "machine", "threads")}
# Everything else is searched, and each of these may do no more than what stands beside it.
WAITS, ASIDE, NUMBER = "starts workers of its own", "starts another Python", "names a number of workers"
MAY = {
    # They wait for something while the work goes on: a film or pictures being written, a window. None is there for speed.
    "mac/encode.py": {WAITS}, "linux/encode.py": {WAITS}, "mac/studio/live.py": {WAITS},
    "mac/ashen_core/ordered_v1.py": {WAITS, NUMBER}, "linux/bridge.py": {WAITS, NUMBER},
    # These start Python once more for something that goes on by itself: a film, a shot asked for its length, a look for news.
    # Or for a driver that is tried once.
    "mac/studio/film.py": {ASIDE}, "mac/studio/listen.py": {ASIDE}, "mac/studio/update.py": {ASIDE}, "linux/gl.py": {ASIDE},
}
POOLS = {"ThreadPoolExecutor", "ProcessPoolExecutor", "InterpreterPoolExecutor", "ThreadPool", "Pool", "Process", "Thread", "Timer",
         "start_new_thread", "start_joinable_thread", "to_thread", "run_in_executor", "forkpty"}
COUNTS = {"cpu_count", "process_cpu_count", "sched_getaffinity", "cores", "seats"}


def faults(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            asked = {a.name for a in node.names} if (getattr(node, "module", "") or "").split(".")[-1] in ("machine", "os") else set()
            if asked & COUNTS: yield node.lineno, "counts the cores itself"
            names = {a.name.split(".")[0] for a in node.names} | {(getattr(node, "module", "") or "").split(".")[0]}
            if names & (POOLS | {"multiprocessing", "fork"}): yield node.lineno, WAITS
        if isinstance(node, ast.Attribute) and (node.attr in POOLS or node.attr == "fork" and getattr(node.value, "id", "") == "os"): yield node.lineno, WAITS
        if isinstance(node, ast.Attribute) and node.attr == "executable": yield node.lineno, ASIDE
        if isinstance(node, ast.Attribute) and node.attr in COUNTS: yield node.lineno, "counts the cores itself"
        if isinstance(node, ast.keyword) and node.arg in ("workers", "max_workers", "n_jobs"):
            try: ast.literal_eval(node.value)
            except ValueError: continue
            yield node.value.lineno, NUMBER


class OneCore(unittest.TestCase):
    def test_all_work_goes_through_it(self):
        found = []
        for folder in ("mac", "linux", "gpu"):
            for path in sorted((ROOT/folder).rglob("*.py")):
                here = path.relative_to(ROOT).as_posix()
                if here in CORE or "/tests/" in here or "site-packages" in here: continue
                found += [f"{here}:{line} {what}" for line, what in sorted(set(faults(path.read_text())))
                          if what not in MAY.get(here, ())]
        self.assertFalse(found, "\nGive this work to the core. from .crew import each, every, once, hands\n"+"\n".join(found))


if __name__ == "__main__":
    unittest.main()
