"""Runs every test, each in a process of its own and several at once: a few seconds instead of fifteen. python tests/fast.py [part of a name]"""
import glob
import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.getcwd())


def every(suite):
    return [name for part in suite for name in every(part)] if isinstance(suite, unittest.TestSuite) else [suite.id()]


def run(name):
    start = time.time()
    try:
        done = subprocess.run([sys.executable, "-m", "unittest", "-v", name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
        code, said = done.returncode, done.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as error:
        code, said = 1, (error.stdout or b"").decode("utf-8", "replace") + "\ntook too long"
    if code:
        print(f"FAILED {name}\n{said}", flush=True)
    return code, name, time.time() - start, "(skipped=" in said


names = [n for n in every(unittest.defaultTestLoader.loadTestsFromNames(f"tests.{os.path.basename(p)[:-3]}" for p in sorted(glob.glob("tests/test_*.py")))) if (sys.argv[1:] or [""])[0] in n]
with ThreadPoolExecutor((os.cpu_count() or 2) // 2 + 1) as pool:
    done = list(pool.map(run, names))
failed = [d for d in done if d[0]]
print(f"{len(done) - len(failed)} ok, {len(failed)} failed, {sum(d[3] for d in done)} skipped; slowest: " + ", ".join(f"{n.split('.')[-1]} {s:.0f} s" for _, n, s, _ in sorted(done, key=lambda d: -d[2])[:3]))
sys.exit(bool(failed) or not done)
