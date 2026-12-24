"""The teacher: a larger model that plans, writes and labels. This version talks to Ollama."""
import ipaddress
import json
import os
import subprocess
import urllib.error
import urllib.request
from urllib.parse import urlparse

PREFERRED = ["gemma4:26b-a4b", "gemma4:31b", "qwen3.8:27b", "gpt-oss:120b", "qwen4:35b-a3b", "qwen3.5:9b"]
CONTEXT = 8192


class TeacherError(RuntimeError):
    pass


class Unreachable(TeacherError):
    """No answer at all, as opposed to a bad one."""


def _call(url, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise TeacherError(f"Ollama answered {error.code}: {error.read()[:300].decode(errors='replace')}") from None
    except (OSError, ValueError) as error:
        raise Unreachable(f"Ollama request failed: {error!r}") from None


def _container_addresses():
    """Addresses of Ollama containers whose port isn't published. Reachable from the host on Linux."""
    try:
        rows = subprocess.run(["docker", "ps", "--format", "{{.ID}} {{.Image}}"], capture_output=True, text=True, timeout=10).stdout.splitlines()
        ids = [r.split()[0] for r in rows if "ollama/ollama" in r]
        if not ids:
            return []
        out = subprocess.run(["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}", *ids],
                             capture_output=True, text=True, timeout=10).stdout
        return [f"http://{ip}:11434" for ip in out.split()]
    except (OSError, subprocess.SubprocessError):
        return []


def _normal(address):
    address = address.strip().rstrip("/")
    if "://" not in address:
        address = "http://" + address
    parts = urlparse(address)
    host = "127.0.0.1" if parts.hostname in ("0.0.0.0", None) else parts.hostname
    return f"{parts.scheme}://{host}:{parts.port or (443 if parts.scheme == 'https' else 11434)}"


def find_ollama(address=None):
    given = address or os.environ.get("OLLAMA_HOST")
    tries = [_normal(given)] if given else ["http://127.0.0.1:11434"]
    for url in tries:
        try:
            _call(url, "/api/version", timeout=5)
            return url
        except TeacherError:
            pass
    if not given:
        for url in _container_addresses():
            try:
                _call(url, "/api/version", timeout=5)
                return url
            except TeacherError:
                pass
    raise SystemExit(f"Can't reach Ollama at {tries[0]}. Start it, or pass its address with --ollama.")


class Ollama:
    def __init__(self, model=None, address=None):
        self.url = find_ollama(address)
        installed = [m["name"] for m in _call(self.url, "/api/tags", timeout=30)["models"]]
        if model:
            if model not in installed and model + ":latest" not in installed:
                raise SystemExit(f"Ollama doesn't have {model}. Install it with: ollama pull {model}")
        else:
            model = next((m for m in PREFERRED if m in installed), None)
            if not model:
                raise SystemExit(f"No recommended teacher is installed. Install one with: ollama pull {PREFERRED[0]}")
        self.model = model
        self.tokens = 0

    @property
    def is_local(self):
        """Is it on this machine, and so possibly holding GPU memory that training needs?"""
        host = urlparse(self.url).hostname
        if host == "localhost" or host in " ".join(_container_addresses()):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def ask(self, prompt, schema, seed=0, temperature=0.5):
        reply = _call(self.url, "/api/generate", {
            "model": self.model, "prompt": prompt, "format": schema, "stream": False, "think": False, "keep_alive": "10m",
            "options": {"num_ctx": CONTEXT, "num_thread": max(1, (os.cpu_count() or 2) // 2), "temperature": temperature, "seed": seed}})
        self.tokens += reply.get("eval_count", 0)
        if reply.get("done_reason") == "length":
            raise TeacherError("the answer was cut off")
        try:
            return json.loads(reply["response"])
        except ValueError:
            raise TeacherError("the answer wasn't valid JSON") from None

    def loaded(self):
        return _call(self.url, "/api/ps", timeout=30)["models"]

    def unload(self, name):
        _call(self.url, "/api/generate", {"model": name, "keep_alive": 0}, timeout=120)

    def load(self, name, context, forever):
        _call(self.url, "/api/generate", {"model": name, "keep_alive": -1 if forever else "5m", "options": {"num_ctx": context} if context else {}}, timeout=1800)


def ask_checked(teacher, prompt, schema, check, seed, temperature, log=print, tries=5, otherwise=None):
    """Ask until the answer passes `check`, which returns the cleaned value or raises ValueError. `otherwise`: what to
    settle for when no answer passes, for requests that the run can do without."""
    offline = False
    for attempt in range(tries):
        try:
            return check(teacher.ask(prompt, schema, seed + 1_000_003 * attempt, temperature))
        except (TeacherError, ValueError, KeyError, TypeError) as error:
            offline = isinstance(error, Unreachable)
            log(f"  unusable answer ({attempt + 1}/{tries}): {str(error)[:160]}")
    if offline:
        raise SystemExit("The teacher stopped responding. Everything so far is saved; run the same command to continue.")
    if otherwise is not None:
        return otherwise
    raise SystemExit("The teacher kept giving unusable answers. Everything so far is saved; run the same command to continue.")
