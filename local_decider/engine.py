"""The engine runs the small model. It lives in its own environment and is only ever started as a separate program."""
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .engine_worker import BASE, BASE_REVISION, MAX_INPUT
from .store import home

WORKER = str(Path(__file__).with_name("engine_worker.py"))
KEV_URL = "https://github.com/jaredpalmer/kev"
KEV_COMMIT = "c81e69a95987f5bc66e42914492c4e1da675b98e"
START = f"{BASE}@{BASE_REVISION}"     # the untrained model
SMALL_GB, FAST_GB = 6, 15             # free GPU memory needed to train at all, and to train without the slower memory saving


class EngineError(RuntimeError):
    pass


class OutOfMemory(EngineError):
    pass


# --- setup --------------------------------------------------------------------------------------------------------------

def engine_python():
    given = os.environ.get("LOCAL_DECIDER_ENGINE")
    return Path(given).expanduser() if given else home() / "engine" / "kev" / ".venv" / "bin" / "python"


def setup(log=print):
    """Install the pinned engine if it isn't there. Needs git and uv."""
    python = engine_python()
    if python.exists() and (os.environ.get("LOCAL_DECIDER_ENGINE") or (home() / "engine" / "ready").exists()):
        return
    if os.environ.get("LOCAL_DECIDER_ENGINE"):
        raise SystemExit(f"LOCAL_DECIDER_ENGINE points to {python}, which doesn't exist.")
    for tool in ("git", "uv"):
        if not shutil.which(tool):
            raise SystemExit(f"Installing the engine needs {tool}, which isn't installed.")
    folder = home() / "engine"
    folder.mkdir(parents=True, exist_ok=True)
    log("installing the engine (once; several GB)")
    steps = [] if (folder / "kev" / ".git").exists() else [["git", "clone", "-q", "--filter=blob:limit=300k", KEV_URL, str(folder / "kev")]]
    steps += [["git", "-C", str(folder / "kev"), "checkout", "-q", KEV_COMMIT], ["uv", "sync", "-q", "--directory", str(folder / "kev"), "--extra", "serve"]]
    for step in steps:
        if subprocess.run(step).returncode:
            raise SystemExit(f"Installing the engine failed at: {' '.join(step[:4])}")
    if gpus():   # optional: trains about a third faster. ziglang brings the C compiler that it needs.
        if subprocess.run(["uv", "pip", "install", "-q", "--python", str(python), "flash-linear-attention==0.5.2", "triton==3.7.1", "ziglang"]).returncode == 0:
            compiler = python.with_name("gcc")
            compiler.write_text('#!/bin/sh\nexec "$(dirname "$0")/python" -m ziglang cc "$@"\n')
            compiler.chmod(0o755)
        else:
            log("the speed-up package didn't install; training will be slower")
    (folder / "ready").touch()


# --- the GPU --------------------------------------------------------------------------------------------------------------

def gpus():
    """[(index, free GB, busy %)] for NVIDIA GPUs, most free memory first."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode:
        return []
    rows = [[int(re.sub(r"\D", "", x) or 0) for x in line.split(",")] for line in out.stdout.splitlines() if line.strip()]
    only = os.environ.get("LOCAL_DECIDER_GPU")
    return sorted(((i, free / 1024, busy) for i, free, busy in rows if only is None or str(i) == only), key=lambda g: -g[1])


def free_gpu(teacher, log, wait=1800):
    """Make room for training. Only ever unloads Ollama models, and only once the GPU is idle."""
    if not gpus():
        return None
    deadline = time.time() + wait
    while True:
        index, free, _ = gpus()[0]
        loaded = teacher.loaded() if teacher and teacher.is_local else []
        if free >= FAST_GB or not loaded and free >= SMALL_GB:
            return index, free
        ours = [m["name"] for m in loaded if m["name"].split(":latest")[0] == teacher.model.split(":latest")[0]] if loaded else []
        others = [m["name"] for m in loaded if m["name"] not in ours]
        if others and all(max((g[2] for g in gpus()), default=0) < 10 for _ in range(5) if not time.sleep(1)):
            ours += others
        for name in ours:
            log(f"unloading {name} to free the GPU")
            teacher.unload(name)
        if time.time() > deadline:
            raise SystemExit(f"The GPU has only {free:.1f} GB free and training needs {SMALL_GB} GB. Free some memory and run the same command to continue.")
        time.sleep(4 if ours else 20)


# --- running it ------------------------------------------------------------------------------------------------------------

def _die_with_parent():
    """Linux: if this program is killed, its training process ends too, so a resumed run never competes with an old one."""
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)


def _environment(gpu):
    python = engine_python()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)}
    if gpu is None:    # more threads than this slow each other down, and other programs need cores too
        env.setdefault("OMP_NUM_THREADS", str(max(1, min(8, (os.cpu_count() or 2) // 2))))
    if python.with_name("gcc").exists():
        env.update(CC=str(python.with_name("gcc")), PATH=f"{python.parent}{os.pathsep}{env.get('PATH', '')}")
    return env


def _run(args, gpu, logfile, on_line=lambda line: None):
    with open(logfile, "a", encoding="utf-8") as out:
        process = subprocess.Popen([str(engine_python()), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                   env=_environment(gpu), preexec_fn=_die_with_parent if os.name == "posix" else None)
        tail = []
        for line in process.stdout:
            out.write(line)
            out.flush()
            tail = (tail + [line])[-200:]
            on_line(line)
    if process.wait():
        text = "".join(tail)
        if "out of memory" in text.lower():
            raise OutOfMemory("out of GPU memory")
        reason = [line.strip() for line in tail if line.strip()]
        raise EngineError(f"{reason[-1][:300] if reason else 'the engine stopped'} (details in {logfile})")


def score(run, pairs, gpu, logfile):
    """pairs: [(examples file, scores file)]. All are scored with the model loaded once."""
    _run([WORKER, "score", str(run), "cpu" if gpu is None else "cuda", *[str(x) for pair in pairs for x in pair]], gpu, logfile)


def set_temperature(run, value, logfile):
    _run([WORKER, "temperature", str(run), str(value)], None, logfile)


def train(data, out, gpu, free, epochs, rate, seed, logfile, log):
    """Train to a side folder, then rename, so a finished-looking folder is always finished."""
    side = out.with_name(out.name + ".part")
    shown = [0.0]

    def progress(line):
        m = re.search(r"step (\d+)/(\d+).*?loss ([\d.]+)", line)
        if m and time.time() - shown[0] > 60:
            shown[0] = time.time()
            log(f"  training {100 * int(m[1]) // int(m[2])}%")

    # (examples at once, memory saving); each is slower and smaller than the one before
    settings = [(2, 0), (2, 1), (1, 1)] if free >= FAST_GB else [(2, 1), (1, 1)]
    for batch, saving in settings:
        shutil.rmtree(side, ignore_errors=True)
        try:
            _run(["-m", "kev.train", "--data", str(data), "--base", "Qwen/Qwen3.5-0.8B-Base", "--init_from", START, "--epochs", str(epochs), "--lr", str(rate),
                  "--batch", str(batch), "--accum", str(8 // batch), "--checkpointing", str(saving), "--max_state", str(MAX_INPUT), "--dtype", "fp32", "--device", "cuda", "--seed", str(seed), "--out", str(side)], gpu, logfile, progress)
            break
        except OutOfMemory:
            if (batch, saving) == settings[-1]:
                raise
            log("  not enough GPU memory; trying again with slower, smaller settings")
    shutil.rmtree(out, ignore_errors=True)
    side.rename(out)


class Decider:
    """A loaded model that answers one input after another."""

    def __init__(self, run, gpu, logfile):
        self.err = open(logfile, "a", encoding="utf-8")
        self.process = subprocess.Popen([str(engine_python()), WORKER, "decide", str(run), "cpu" if gpu is None else "cuda"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.err, text=True, env={**_environment(gpu), "HF_HUB_OFFLINE": "1"}, preexec_fn=_die_with_parent if os.name == "posix" else None)
        self._read(logfile)

    def _read(self, logfile=""):
        for line in self.process.stdout:
            if line.startswith("{"):
                return json.loads(line)
        raise EngineError(f"the model stopped (details in {logfile or self.err.name})")

    def ask(self, record):
        self.process.stdin.write(json.dumps(record) + "\n")
        self.process.stdin.flush()
        answer = self._read()
        if "error" in answer:
            raise EngineError(answer["error"])
        return answer

    def close(self):
        self.process.stdin.close()
        self.process.wait()
        self.err.close()
