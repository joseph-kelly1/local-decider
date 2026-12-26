"""The engine runs the small model. It lives in its own environment and is only ever started as a separate program."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import system
from .engine_worker import SIZES
from .machine import usual_cores
from .store import home, read_json, write_json

WORKER = str(Path(__file__).with_name("engine_worker.py"))
PACKAGES = ["torch==2.8.0", "transformers==5.17.0", "tokenizers==0.23.2", "safetensors==0.8.0", "numpy"]
# GB of graphics memory needed to train at all, and to train without the slower memory saving (measured, see experiments/deberta)
NEEDS = {"large": (6, 10), "base": (3, 5)}
SCORING = {"large": 3.5, "base": 2}
RAM = 3, 7              # the same for ordinary memory when the processor does the training. With a graphics card it is always about the same
RATE = {"large": 2e-5, "base": 3e-5}
BUSY = []               # work that saves something when it is stopped
MOST_OPTIONS = 10       # with more, an example practises on its answer and some of the others, different ones each round: a third faster and just as good


# the fast way (experiments/speed). cut: how many tokens of a long text it practises on; it answers from the whole text
ROTATION = {"folds": 3, "epochs": 3, "batch": 32, "rate": 5e-5, "most_options": 4, "cut": 96}

# what the person lets training use on this computer; 0 means everything
LIMITS = {"gpu_gb": 0, "ram_gb": 0, "cores": 0}


class EngineError(RuntimeError):
    pass


class OutOfMemory(EngineError):
    pass


# --- setup --------------------------------------------------------------------------------------------------------------

def engine_python():
    given = os.environ.get("LOCAL_DECIDER_ENGINE")
    return Path(given).expanduser() if given else home() / "engine" / PACKAGES[0].replace("==", "-") / ("Scripts/python.exe" if system.WINDOWS else "bin/python")


def find_uv():
    """The program that installs the engine. It comes along as a dependency; one that is already there is used first."""
    if shutil.which("uv"):
        return shutil.which("uv")
    try:
        from uv import find_uv_bin
        return find_uv_bin()
    except (ImportError, FileNotFoundError):
        return None


def installed():
    return engine_python().exists() and (bool(os.environ.get("LOCAL_DECIDER_ENGINE")) or (engine_python().parents[1] / "ready").exists())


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
    uv = find_uv()
    if not uv:
        raise SystemExit("Installing the engine needs uv, which isn't installed. See https://docs.astral.sh/uv/")
    log(f"installing the engine (once; {'about 7 GB' if gpus() else 'about 1 GB'})")
    # the ordinary package brings gigabytes for graphics cards on Linux, needed or not, and never brings them on Windows
    kind = "cpu" if sys.platform == "linux" and not gpus() else "cu128" if system.WINDOWS and gpus() else ""
    plain = ["--index", f"https://download.pytorch.org/whl/{kind}", "--index-strategy", "unsafe-best-match"] if kind else []
    for step in ([uv, "venv", "-q", "--clear", "--python", "3.12", str(folder)], [uv, "pip", "install", "-q", "--python", str(python), *PACKAGES, *plain]):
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


def allowed(gb):
    """That many GB of a card, or less if the person set a limit."""
    return min(gb, LIMITS["gpu_gb"] or gb)


def best_size(cards=None):
    """The larger model if a graphics card here can train it, otherwise the smaller one."""
    return "large" if max((allowed(g[3]) for g in (cards or gpus)()), default=0) >= NEEDS["large"][0] - .3 else "base"       # an "8 GB" card reports a little less


def room_to_load(size):
    """(card, GB) if the model fits next to whatever is there now and the card is big enough to train it once that is gone."""
    fits = [g for g in gpus() if g[1] >= SCORING[size] and allowed(g[3]) >= NEEDS[size][1] - .3]
    return (fits[0][0], allowed(fits[0][3])) if fits else None


def free_gpu(teacher, log, size, wait=1800, cards=None, scoring=False):
    """Make room for training, or only for scoring, which often fits next to the teacher. Only ever unloads Ollama models, and only once the GPU is idle. None if no card is big enough."""
    (least, plenty), cards = (SCORING[size],) * 2 if scoring else NEEDS[size], cards or gpus
    plenty = max(least, allowed(plenty))
    if max((allowed(g[3]) for g in cards()), default=0) < least - .3:
        return None
    deadline = time.time() + wait
    while True:
        index, free = cards()[0][:2]
        loaded = teacher.loaded() if teacher and teacher.is_local else []
        if free >= plenty or not loaded and free >= least - .5:
            return index, allowed(free)
        ours = [m["name"] for m in loaded if m["name"].split(":latest")[0] == teacher.model.split(":latest")[0]] if loaded else []
        others = [m["name"] for m in loaded if m["name"] not in ours]
        if others and all(max((g[2] for g in cards()), default=0) < 10 for _ in range(5) if not time.sleep(1)):
            ours += others
        for name in ours:
            log(f"unloading {name} to free the GPU")
            teacher.unload(name)
        if time.time() > deadline:
            raise SystemExit(f"The GPU has only {free:.1f} GB free and training needs {least} GB. Free some memory and run the same command to continue.")
        for _ in range(40 if ours else 1):      # it takes Ollama a moment
            time.sleep(.2 if ours else 20)
            if ours and cards()[0][1] >= plenty:
                break


# --- running it ------------------------------------------------------------------------------------------------------------

def _environment(gpu):
    # another Python's settings would mix two Pythons up
    env = {**{k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}, **system.utf8(), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           **({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"} if sys.platform == "linux" else {}), "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)}
    if gpu is None:
        env.setdefault("OMP_NUM_THREADS", str(LIMITS["cores"] or usual_cores(os.cpu_count() or 2)))
    return env


def _run(args, gpu, logfile, on_line=lambda line: None):
    """The worker stops when its input closes, which also happens when this program is killed. So a resumed run never competes with an old one."""
    with open(logfile, "a", encoding="utf-8") as out:
        process = subprocess.Popen([str(engine_python()), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                   env={**_environment(gpu), "LOCAL_DECIDER_TIED": "1"})
        tail = []
        BUSY.append(process)
        try:
            for line in process.stdout:
                out.write(line)
                out.flush()
                tail = (tail + [line])[-200:]
                on_line(line)
        except BaseException:       # paused: let it save where it is, and don't leave it running alone
            process.stdin.close()
            try:
                process.wait(60)
            except subprocess.TimeoutExpired:
                process.kill()
            raise
        finally:
            BUSY.remove(process)
    code = process.wait()
    process.stdin.close()
    process.stdout.close()
    if code:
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


def settings(data, side, gpu, free, size, rounds, seed, before=(), after=(), held=()):
    lean = gpu is not None and free < NEEDS[size][1]
    if gpu is None:     # what is worked on at once decides how much ordinary memory it takes; see RAM
        ram = LIMITS["ram_gb"] or RAM[1]
        room = {"room": 2048 if ram >= RAM[1] else 1024, "redo": ram < 4}
    else:
        room = {"room": 2048 if lean else 8192}
    return {"data": str(data), "out": str(side), "model": size, "device": "cpu" if gpu is None else "cuda", "epochs": rounds, "rate": RATE[size], "seed": seed,
            "lean": lean, **room, "freeze": True, "cap_gb": LIMITS["gpu_gb"] if gpu is not None else 0, "most_options": MOST_OPTIONS, "save_every": 600,
            "before": [[str(x) for x in pair] for pair in before], "after": [[str(x) for x in pair] for pair in after],
            **({"held": [[str(x) for x in files] for files in held], **ROTATION, "room": 6144 if room["room"] == 8192 else room["room"]} if held else {})}


def progress(log, on_step):
    """What to do with every line the training prints."""
    shown = [time.time()]

    def read(line):
        m = re.search(r"step (\d+)/(\d+)", line)
        if m:
            on_step(int(m[1]), int(m[2]))
            if time.time() - shown[0] > 60:
                shown[0] = time.time()
                log(f"  training {100 * int(m[1]) // int(m[2])}%")
    return read


def train(data, out, gpu, free, size, rounds, seed, logfile, log, on_step=lambda done, of: None, before=(), after=(), held=()):
    """before and after: [(examples file, scores file)] for the model as it is before and after the training, which saves loading it again.
    held: train in rotation instead; see rotate() in engine_worker.py.
    Train in a side folder, then rename, so a finished-looking folder is always finished. A stopped training goes on from
    its last safety copy, which long ones make every ten minutes."""
    side = out.with_name(out.name + ".part")
    side.mkdir(exist_ok=True)
    _run([WORKER, "train", json.dumps(settings(data, side, gpu, free, size, rounds, seed, before, after, held))], gpu, logfile, progress(log, on_step))
    shutil.rmtree(out, ignore_errors=True)
    system.patiently(lambda: side.rename(out))


class Decider:
    """A loaded model that answers one input after another."""

    def __init__(self, run, gpu, logfile, offline=True):
        self.err = open(logfile, "a", encoding="utf-8")
        self.process = subprocess.Popen([str(engine_python()), WORKER, "decide", str(run), "cpu" if gpu is None else "cuda"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.err, encoding="utf-8", env={**_environment(gpu), **({"HF_HUB_OFFLINE": "1"} if offline else {})})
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
