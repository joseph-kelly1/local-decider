#!/bin/bash
# Runs every test, each in a process of its own and several at once: a few seconds instead of fifteen.
cd "$(dirname "$0")/.."
python3 - <<'PY' | xargs -P "$(( $(nproc) / 2 + 1 ))" -I{} sh -c 'o=$(python3 -m unittest -q {} 2>&1) && echo ok || { echo "FAILED {}"; echo "$o"; }' | sort | uniq -c
import glob, unittest
def every(s): return [y for x in s for y in every(x)] if isinstance(s, unittest.TestSuite) else [s.id()]
names = [p[:-3].replace("/", ".") for p in sorted(glob.glob("tests/test_*.py"))]
print("\n".join(every(unittest.defaultTestLoader.loadTestsFromNames(names))))
PY
