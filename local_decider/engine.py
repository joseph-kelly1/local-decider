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

from .engine_worker import SIZES
from .store import home, read_json, write_json

WORKER = str(Path(__file__).with_name("engine_worker.py"))
PACKAGES = ["torch==2.8.0", "transformers==5.17.0", "tokenizers==0.23.2", "safetensors==0.8.0", "numpy"]
# GB of graphics memory needed to train at all, and to train without the slower memory saving (measured, see experiments/deberta)
NEEDS = {"large": (6, 10), "base": (3, 5)}
RATE = {"large": 2e-5, "base": 3e-5}
MOST_OPTIONS = 10       # with more, an example practises on its answer and some of the others, different ones each round: a third faster and just as good


class EngineError(RuntimeError):
    pass


class OutOfMemory(EngineError):
    pass


# --- setup --------------------------------------------------------------------------------------------------------------

def engine_python():
    given = os.environ.get("LOCAL_DECIDER_ENGINE")
    return Path(given).expanduser() if given else home() / "engine" / PACKAGES[0].replace("==", "-") / "bin" / "python"


def setup(log=print):
    """Install the engine's own Python, PyTorch and transformers if they aren't there. Needs uv."""
    python = engine_python()
    if os.environ.get("LOCAL_DECIDER_ENGINE"):
        if not python.exists():
            raise SystemExit(f"LOCAL_DECIDER_ENGINE points to {python}, which doesn't exist.")
        return
    folder = python.parents[1]
    if (folder / "ready").exists():
        return
    if not shutil.which("uv"):
        raise SystemExit("Installing the engine needs uv, which isn't installed. See https://docs.astral.sh/uv/")
    log(f"installing the engine (once; {'about 7 GB' if gpus() else 'about 1 GB'})")
    # without a graphics card the ordinary Linux package would bring gigabytes that can't be used
    plain = ["--index", "https://download.pytorch.org/whl/cpu", "--index-strategy", "unsafe-best-match"] if sys.platform == "linux" and not gpus() else []
    for step in (["uv", "venv", "-q", "--clear", "--python", "3.12", str(folder)], ["uv", "pip", "install", "-q", "--python", str(python), *PACKAGES, *plain]):
        if subprocess.run(step).returncode:
            raise SystemExit(f"Installing the engine failed at: {' '.join(step[:3])}")
    (folder / "ready").touch()


# --- the GPU --------------------------------------------------------------------------------------------------------------

def gpus():
    """[(index, free GB, busy %, total GB)] for NVIDIA GPUs, most free memory first."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode:
        return []
    rows = [[int(re.sub(r"\D", "", x) or 0) for x in line.split(",")] for line in out.stdout.splitlines() if line.strip()]
    only = os.environ.get("LOCAL_DECIDER_GPU")
    return sorted(((i, free / 1024, busy, total / 1024) for i, free, busy, total in rows if only is None or str(i) == only), key=lambda g: -g[1])


def best_size():
    """The larger model if a graphics card here can train it, otherwise the smaller one."""
    return "large" if max((g[3] for g in gpus()), default=0) >= NEEDS["large"][0] - .3 else "base"       # an "8 GB" card reports a little less


def free_gpu(teacher, log, size, wait=1800):
    """Make room for training. Only ever unloads Ollama models, and only once the GPU is idle. None if no card is big enough."""
    least, plenty = NEEDS[size]
    if max((g[3] for g in gpus()), default=0) < least - .3:
        return None
    deadline = time.time() + wait
    while True:
        index, free = gpus()[0][:2]
        loaded = teacher.loaded() if teacher and teacher.is_local else []
        if free >= plenty or not loaded and free >= least - .5:
            return index, free
        ours = [m["name"] for m in loaded if m["name"].split(":latest")[0] == teacher.model.split(":latest")[0]] if loaded else []
        others = [m["name"] for m in loaded if m["name"] not in ours]
        if others and all(max((g[2] for g in gpus()), default=0) < 10 for _ in range(5) if not time.sleep(1)):
            ours += others
        for name in ours:
            log(f"unloading {name} to free the GPU")
            teacher.unload(name)
        if time.time() > deadline:
            raise SystemExit(f"The GPU has only {free:.1f} GB free and training needs {least} GB. Free some memory and run the same command to continue.")
        time.sleep(4 if ours else 20)


# --- running it ------------------------------------------------------------------------------------------------------------

def _die_with_parent():
    """Linux: if this program is killed, its training process ends too, so a resumed run never competes with an old one."""
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)


def _environment(gpu):
    python = engine_python()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)}
    if gpu is None:    # more threads than this slow each other down, and other programs need cores too
        env.setdefault("OMP_NUM_THREADS", str(max(1, min(8, (os.cpu_count() or 2) // 2))))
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


def score(model, pairs, gpu, logfile):
    """pairs: [(examples file, scores file)]. All are scored with the model loaded once."""
    _run([WORKER, "score", str(model), "cpu" if gpu is None else "cuda", *[str(x) for pair in pairs for x in pair]], gpu, logfile)


def set_temperature(model, value):
    """Keep the confidence setting with the model, so the folder can be used on its own."""
    write_json(model / "decider.json", {**read_json(model / "decider.json", {}), "temperature": value})


def epochs(examples):
    """How often to go through the examples. Many examples already give enough practice in fewer rounds."""
    return 4 if examples > 600 else 8


def train(data, out, gpu, free, size, rounds, seed, logfile, log):
    """Train in a side folder, then rename, so a finished-looking folder is always finished. A stopped training goes on from
    its last safety copy, which long ones make every ten minutes."""
    side, shown = out.with_name(out.name + ".part"), [time.time()]
    side.mkdir(exist_ok=True)

    def progress(line):
        m = re.search(r"step (\d+)/(\d+)", line)
        if m and time.time() - shown[0] > 60:
            shown[0] = time.time()
            log(f"  training {100 * int(m[1]) // int(m[2])}%")

    lean = gpu is not None and free < NEEDS[size][1]
    settings = {"data": str(data), "out": str(side), "model": size, "device": "cpu" if gpu is None else "cuda", "epochs": rounds, "rate": RATE[size], "seed": seed,
                "lean": lean, "room": 2048 if lean or gpu is None else 8192, "freeze": True, "cap_gb": 0, "most_options": MOST_OPTIONS, "save_every": 600}
    _run([WORKER, "train", json.dumps(settings)], gpu, logfile, progress)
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
