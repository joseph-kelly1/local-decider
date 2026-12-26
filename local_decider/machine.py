"""What a computer has, and whether that is enough. The first half is also run on another computer over SSH, by its own Python,
so it uses nothing but the standard library and nothing newer than Python 3.6."""
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys


def _said(*command):
    try:
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20).stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _first(pattern, text):
    found = re.search(pattern, text, re.M)
    return found.group(1).strip() if found else ""


def _windows():
    """(memory, free memory, processor, "AMD" if there is such a card)"""
    import ctypes
    import winreg
    memory = (ctypes.c_ulonglong * 8)()         # MEMORYSTATUSEX: two 4-byte numbers, then total and free
    ctypes.cast(memory, ctypes.POINTER(ctypes.c_ulong))[0] = ctypes.sizeof(memory)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(memory)
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
        cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0]
    cards = _said("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name")
    return memory[1] / 2**30, memory[2] / 2**30, cpu, "AMD" if re.search(r"AMD|Radeon", cards) else ""


def _mac():
    pages = _said("/usr/bin/vm_stat")
    size = int(_first(r"page size of (\d+)", pages) or 4096)
    free = sum(int(_first(r"^Pages %s:\s+(\d+)" % k, pages) or 0) for k in ("free", "inactive", "speculative", "purgeable"))
    return int(_said("/usr/sbin/sysctl", "-n", "hw.memsize") or 0) / 2**30, free * size / 2**30, _said("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"), "Apple" if platform.machine() == "arm64" else ""


def look(folder):
    """The plain facts. Sizes are in GB."""
    system, there = platform.system(), folder
    while not os.path.isdir(there) and os.path.dirname(there) != there:
        there = os.path.dirname(there)
    cards = []
    for line in _said("nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits").splitlines():
        part = [x.strip() for x in line.rsplit(",", 2)]
        if len(part) == 3 and part[1].isdigit() and part[2].isdigit():
            cards.append({"name": part[0].replace("NVIDIA ", "").replace("GeForce ", ""), "total": int(part[1]) / 1024, "free": int(part[2]) / 1024})
    other = ""
    if system == "Darwin":
        total, free, cpu, other = _mac()
    elif system == "Windows":
        total, free, cpu, other = _windows()
    else:
        memory = open("/proc/meminfo").read() if os.path.exists("/proc/meminfo") else ""
        total, free = (int(_first(r"^%s:\s+(\d+)" % k, memory) or 0) / 2**20 for k in ("MemTotal", "MemAvailable"))
        cpu = _first(r"^model name\s*:\s*(.+)$", open("/proc/cpuinfo").read()) if os.path.exists("/proc/cpuinfo") else ""
        if not cards:
            other = "AMD" if re.search(r"(VGA|3D|Display).*(AMD|ATI)", _said("lspci")) else ""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    return {"name": re.sub(r"\.(local|lan|home)$", "", socket.gethostname()), "system": system, "chip": platform.machine().lower(), "cards": cards, "other_card": other, "memory": total, "memory_free": free,
            "cpu": re.sub(r"\((R|TM)\)|\bCPU\b|@.*|\d+-Core Processor|Processor", "", cpu).strip(), "cores": cores, "disk_free": shutil.disk_usage(there).free / 1e9,
            "engine": any(os.path.exists(os.path.join(folder, "engine", e, "ready")) for e in (os.listdir(os.path.join(folder, "engine")) if os.path.isdir(os.path.join(folder, "engine")) else []))}


# --- is it enough? ---------------------------------------------------------------------------------------------------------------

# there is no PyTorch for these any more, or not yet
UNSUPPORTED = {("Darwin", "x86_64"): "Training needs a Mac with an Apple chip (M1 or newer), and this one has an Intel chip.",
               ("Windows", "arm64"): "Training doesn't work yet on Windows computers with an ARM chip."}


def judge(found, limits=None):
    """{"level": "good", "slow" or "no", "title", "text", "rows": [{"name", "text", "level"}], "size", "minutes" of training, and what the sliders need}"""
    from .engine import NEEDS, RAM
    limits = limits or {}
    best = max(found["cards"], key=lambda c: c["total"], default=None)
    may_use = min(best["total"], limits.get("gpu_gb") or best["total"]) if best else 0
    size, card = ("large" if may_use >= NEEDS["large"][0] - .3 else "base"), may_use >= NEEDS["base"][0] - .3
    cores = min(found["cores"], limits.get("cores") or found["cores"])
    many = [c for c in found["cards"] if c["name"] == best["name"]] if best else []
    minutes = training_minutes(size, may_use if card else 0, cores)
    need = (0 if found["engine"] else 9 if best else 2) + ((6 if minutes < 10 else 12) if size == "large" else 5)       # long trainings keep a safety copy, and replace it
    rows = [{"name": "Graphics card", "level": "good" if card and size == "large" else "ok",
             "text": f"{f'{len(many)} × ' if len(many) > 1 else ''}{best['name']}, {best['total']:.0f} GB{' each' if len(many) > 1 else ''}" if best else f"{found['other_card']} graphics can't be used for this yet" if found["other_card"] else "None that can be used"},
            {"name": "Memory", "level": "good" if found["memory"] >= 7.5 else "ok" if found["memory"] >= 3.7 or not found["memory"] else "no",
             "text": f"{found['memory']:.0f} GB, {found['memory_free']:.0f} GB free" if found["memory"] else "Couldn't be measured. Training needs at least 4 GB"},
            {"name": "Processor", "level": "good" if card or found["cores"] >= 8 else "ok", "text": (f"{found['cpu']}, " if found["cpu"] else "") + f"{found['cores']} cores"},
            {"name": "Disk", "level": "good" if found["disk_free"] >= need else "no", "text": f"{found['disk_free']:.0f} GB free, needs about {need} GB"}]
    wrong = [r for r in rows if r["level"] == "no"]
    if (found["system"], found["chip"]) in UNSUPPORTED:
        level, title, text = "no", "This computer can't do the training", UNSUPPORTED[found["system"], found["chip"]] + " You can still use another computer for it."
    elif wrong:
        level, title = "no", "This computer isn't enough"
        text = " ".join({"Disk": f"Free up some disk space first: about {need} GB are needed.", "Memory": "Training needs at least 4 GB of memory."}[r["name"]] for r in wrong)
    elif card:
        level, title = "good", "This computer is ready"
        text = ("It can train the larger, more accurate model. " if size == "large" else "It can train the smaller model, which is a little less accurate. ") + f"The training itself should take {about(minutes)}."
    else:
        level, title, text = "slow", "This computer can do it, slowly", f"Without a graphics card it can use, the processor trains the smaller, slightly less accurate model. That should take {about(minutes)}."
    return {"level": level, "title": title, "text": text, "rows": rows, "size": size, "minutes": minutes, "name": found["name"], "cores": found["cores"], "usual_cores": found["cores"] if card else usual_cores(found["cores"]),
            "ram": None if card or not found["memory"] else {"least": RAM[0], "plenty": min(RAM[1], max(RAM[0], int(found["memory"]))), "total": round(found["memory"])},
            "gpu": {"total": round(best["total"]), "least": NEEDS[size][0], "plenty": NEEDS[size][1]} if card else None}


def usual_cores(cores):
    """More threads than this slow each other down, and other programs need cores too."""
    return max(1, min(8, (cores + 1) // 2))


def training_minutes(size, gpu_gb, cores, examples=300):
    """A first guess, from our own runs (experiments/deberta): it is replaced by the measured speed as soon as training starts."""
    from .engine import NEEDS
    if gpu_gb:
        return (5 if size == "large" else 2) * (3 if gpu_gb < NEEDS[size][1] - .3 else 1) * examples / 300
    return 20 * max(1, 8 / cores) * examples / 300


def about(minutes):
    if minutes < 1.5:
        return "about a minute"
    if minutes < 55:
        return f"about {round(minutes) if minutes < 12 else 5 * round(minutes / 5)} minutes"
    return "about an hour" if minutes < 80 else f"about {round(minutes / 60)} hours"


if __name__ == "__main__":
    print(json.dumps(look(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~"))))


def memory_gb():
    """This computer's memory. 8 if it won't say, as on Windows, where asking takes longer."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, ValueError, OSError):
        return 8
