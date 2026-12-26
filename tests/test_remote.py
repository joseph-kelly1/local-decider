"""Training on another computer, with a stand-in for ssh that runs every command here, in a home folder of its own."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_decider import engine, remote

SSH = """#!/bin/sh
[ -e {tmp}/cable-out ] && {{ echo 'ssh: connect to host pc port 22: No route to host' >&2; exit 255; }}
while :; do case "$1" in -O) exit 0;; -o|-i|-p|-L) shift 2;; -*) shift;; *) break;; esac; done
shift; export HOME={tmp}/there; cd; exec /bin/sh -c "$*"
"""
TRAINER = """#!{python}
import json, os, sys, time
a = json.loads(sys.argv[3]); os.makedirs(a["out"], exist_ok=True); open("{tmp}/starts", "a").write("x")
for n in range(1, 4): print(f"step {{n}}/3", flush=True); time.sleep(.3)
open(a["out"] + "/decider.json", "w").write("{{}}")
"""


@unittest.skipIf(sys.platform == "win32", "the stand-in is a shell script")
class RemoteTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        python = self.tmp / "there" / remote.HOME / "engine" / engine.PACKAGES[0].replace("==", "-") / "bin/python"
        for path, text in ((self.tmp / "bin/ssh", SSH), (self.tmp / "bin/nvidia-smi", "#!/bin/sh\necho '0, 16000, 0, 16384'\n"), (python, TRAINER)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text.format(tmp=self.tmp, python=sys.executable))
            path.chmod(0o755)
        for p in (mock.patch.dict(os.environ, {"PATH": f"{self.tmp / 'bin'}:{os.environ['PATH']}", "LOCAL_DECIDER_HOME": str(self.tmp / "here")}), mock.patch.object(remote, "LOOK", .1)):
            p.start()
            self.addCleanup(p.stop)

    def train(self, rows="{}\n", on_step=lambda done, of: None):
        there = remote.Remote("sam@pc", "p")
        self.addCleanup(there.hang_up)
        (self.tmp / "rows.jsonl").write_text(rows)
        there.train(self.tmp / "rows.jsonl", self.tmp / "model", None, 0, "base", 3, 1, self.tmp / "log", lambda *a: None, on_step)
        self.assertTrue((self.tmp / "model/decider.json").exists())
        return len((self.tmp / "starts").read_text())

    def test_a_training_that_finished_without_us_is_not_repeated(self):
        class Gone(Exception):
            pass

        def gone(*_):
            raise Gone
        with self.assertRaises(Gone):       # as if the app was killed: nobody tells the other computer to stop
            self.train(on_step=gone)
        code = self.tmp / "there" / remote.HOME / "work/p/code"
        for _ in range(100):
            if code.exists():
                break
            time.sleep(.1)
        self.assertEqual(code.read_text().strip(), "0")
        self.assertEqual(self.train(), 1)
        self.assertEqual(self.train('{"other": 1}\n'), 2)       # other examples need a training of their own

    def test_no_contact_is_not_no_graphics_card(self):
        there = remote.Remote("sam@pc", "p")
        self.addCleanup(there.hang_up)
        self.assertEqual(there.best_size(), "large")
        (self.tmp / "cable-out").touch()
        self.assertEqual(there.gpus(), [])      # asked while the teacher works: don't wait for it
        with mock.patch.object(remote.time, "sleep", lambda s: (self.tmp / "cable-out").unlink(missing_ok=True)):      # back while we wait
            self.assertEqual(there.free_gpu(None, print, "large")[0], 0)
            (self.tmp / "cable-out").touch()
            self.assertEqual(there.best_size(), "large")


if __name__ == "__main__":
    unittest.main()
