"""The teacher: a larger model that plans, writes and labels. This file talks to Ollama; accounts.py to a person's AI account."""
import http.client
import ipaddress
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from urllib.parse import urlparse

from .store import home, read_json, write_json

PREFERRED = ["gemma4:26b-a4b-it-qat", "gemma4:26b-a4b", "gemma4:31b", "qwen3.8:27b", "gpt-oss:120b", "qwen4:35b-a3b", "qwen3.5:9b"]
CONTEXT = 8192
MOST_AT_ONCE = 16         # requests at the same time
LIMIT_WAIT, LIMIT_TRIES = 600, 7 * 24 * 6      # an account whose plan is used up is tried again every 10 minutes, for a week at most


class TeacherError(RuntimeError):
    pass


class Unreachable(TeacherError):
    """No answer at all, as opposed to a bad one."""


class NotNeeded(BaseException):
    """Nobody waits for this work any more. Not an ordinary error, so that nothing tries it again."""


class LimitReached(TeacherError):
    """The account's plan has nothing left for now. It comes back by itself."""


class SignedOut(TeacherError):
    """The account isn't connected any more."""


def _call(url, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise TeacherError(f"Ollama answered {error.code}: {error.read()[:300].decode(errors='replace')}") from None
    except (OSError, ValueError, http.client.HTTPException) as error:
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
    host = "127.0.0.1" if parts.hostname in ("0.0.0.0", "::", None) else parts.hostname      # who listens on "::" listens there too
    host = f"[{host}]" if ":" in host else host      # an IPv6 address
    return f"{parts.scheme}://{host}:{parts.port or (443 if parts.scheme == 'https' else 11434)}"


def find_ollama(address=None):
    given = address or os.environ.get("OLLAMA_HOST")
    first = _normal(given) if given else "http://127.0.0.1:11434"

    def places():
        yield first
        if not given:
            yield from _container_addresses()
    for url in places():
        try:
            _call(url, "/api/version", timeout=5)
            return url
        except TeacherError:
            pass
    raise SystemExit(f"Can't reach Ollama at {first}. Start it, or pass its address with --ollama.")


class Server:
    """A running Ollama, whichever models it has."""
    model = ""

    def __init__(self, address=None):
        self.url = find_ollama(address)

    @property
    def is_local(self):
        """Is it on this machine, and so possibly holding GPU memory that training needs?"""
        host = urlparse(self.url).hostname
        if host == "localhost" or f"http://{host}:11434" in _container_addresses():
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def loaded(self):
        return _call(self.url, "/api/ps", timeout=30)["models"]

    def unload(self, name):
        _call(self.url, "/api/generate", {"model": name, "keep_alive": 0}, timeout=120)

    def load(self, name, context, forever):
        _call(self.url, "/api/generate", {"model": name, "keep_alive": -1 if forever else "5m", "options": {"num_ctx": context} if context else {}}, timeout=1800)


class Ollama(Server):
    waited = False    # has a request ever had to wait for another one?
    at_once = 2       # requests at the same time; paced() finds out what this Ollama really does

    def __init__(self, model=None, address=None):
        super().__init__(address)
        installed = [m["name"] for m in _call(self.url, "/api/tags", timeout=30)["models"]]
        if model:
            if model not in installed and model + ":latest" not in installed:
                raise SystemExit(f"Ollama doesn't have {model}. Install it with: ollama pull {model}")
        else:
            model = next((m for m in PREFERRED if m in installed), None)
            if not model:
                raise SystemExit(f"No recommended teacher is installed. Install one with: ollama pull {PREFERRED[0]}")
        self.model = model
        self.at_once = max(self.at_once, min(MOST_AT_ONCE, read_json(home() / "at-once.json", {}).get(f"{self.url} {model}", 0)))
        self.tokens = self.open = 0
        self.lock, self.times = threading.Condition(), []
        there = self.already_there()
        self.context = max(CONTEXT, there.get("context_length", 0))     # another size makes Ollama load the model again
        self.keep = -1 if there.get("expires_at", "") > "2100" else "10m"     # every request sets this anew, and would end what the user pinned
        # With other options than these Ollama loads the model again, which takes many seconds. So they stay the same, and are few
        self.loading = {"num_ctx": self.context, **({"draft_num_predict": 0} if self.drafts() else {})}

    def loaded(self):
        """Ollama calls "mine" "mine:latest". Here this model keeps the name it was given, so that everybody can find it in the list."""
        return [{**m, "name": self.model} if m["name"] == self.model + ":latest" else m for m in super().loaded()]

    def drafts(self):
        """Some models come with a smaller one that guesses ahead. That helps one request alone and makes many at once four times slower."""
        try:
            return "draft_num_predict" in (_call(self.url, "/api/show", {"model": self.model}, timeout=30).get("parameters") or "")
        except (TeacherError, AttributeError):
            return False

    def already_there(self):
        """What Ollama says about this model if it is loaded now."""
        try:
            return next((m for m in self.loaded() if m["name"] == self.model), {})
        except (TeacherError, KeyError, TypeError):
            return {}

    def paced(self, reply, sent, under_way):
        """Ollama works on as many requests at once as it was set to, usually one, and lets the others wait. Its replies give away how
        long that was: the time they don't account for. Send twice as many if nothing waits and half as many if something does. One reply
        proves little, because reading another request in holds this one up too, and neither do the first ones after a change, which find
        Ollama idle. If it can only do half as many, a request that finds all others under way waits about
        as long as it is worked on, and one that finds fewer waits less.
        sent: how many were allowed when this one was sent. under_way: how many there were then, with this one."""
        crowd = 2 * under_way / sent - 1
        if sent < 2 or crowd <= 0 or sent != self.at_once or not reply.get("total_duration"):
            return
        load, read, write = (reply.get(k) or 0 for k in ("load_duration", "prompt_eval_duration", "eval_duration"))
        self.times.append((reply["total_duration"] - load - read - write, crowd * (read + write)))
        if len(self.times) < sent + max(4, sent):
            return
        waits = sum(t[0] for t in self.times[sent:]) > .7 * sum(t[1] for t in self.times[sent:])
        self.times = []
        if waits:
            self.at_once, self.waited = sent // 2, True
        elif not self.waited:
            self.at_once = min(MOST_AT_ONCE, 2 * sent)
        if self.at_once != sent:        # the next run begins with that
            home().mkdir(parents=True, exist_ok=True)
            write_json(home() / "at-once.json", {**read_json(home() / "at-once.json", {}), f"{self.url} {self.model}": self.at_once})

    def _reply(self, prompt, seed, temperature, more, options):
        """Different parts of a run can ask at the same time; together they never send more than Ollama can do at once."""
        with self.lock:
            self.lock.wait_for(lambda: self.open < self.at_once)
            if getattr(HERE, "dropped", None) and HERE.dropped.is_set():       # it would make Ollama load the teacher again, in the middle of the training
                raise NotNeeded
            self.open += 1
            sent, under_way = self.at_once, self.open
        try:
            reply = _call(self.url, "/api/generate", {
                "model": self.model, "prompt": prompt, "stream": False, "think": False, "keep_alive": self.keep, **more,
                "options": {**self.loading, "temperature": temperature, "seed": seed, **options}}, timeout=900 * under_way)
        finally:
            with self.lock:
                self.open -= 1
                self.lock.notify_all()
        with self.lock:
            self.tokens += reply.get("eval_count", 0)
            self.paced(reply, sent, under_way)
            self.lock.notify_all()
        return reply

    def plain(self, prompt, most, seed=0, temperature=0.5):
        """Ordinary text of at most that many tokens. Ollama checks a strict format word by word on the processor, which takes it two to
        five times longer than writing without one (experiments/speed). So whoever asks checks the answer."""
        return self._reply(prompt, seed, temperature, {}, {"num_predict": most})["response"]

    def ask(self, prompt, schema, seed=0, temperature=0.5):
        reply = self._reply(prompt, seed, temperature, {"format": schema}, {})
        if reply.get("done_reason") == "length":
            raise TeacherError("the answer was cut off")
        try:
            return json.loads(reply["response"])
        except ValueError:
            raise TeacherError("the answer wasn't valid JSON") from None


def ask_checked(teacher, prompt, schema, check, seed, temperature, log=print, tries=5, otherwise=None):
    """Ask until the answer passes `check`, which returns the cleaned value or raises ValueError. `otherwise`: what to
    settle for when no answer passes, for requests that the run can do without."""
    offline, attempt, waits = False, 0, 0
    while attempt < tries:
        try:
            return check(teacher.ask(prompt, schema, seed + 1_000_003 * attempt, temperature))
        except LimitReached as error:
            if waits == LIMIT_TRIES:
                raise SystemExit(f"{error}. Everything so far is saved; run the same command later to continue.") from None
            if not waits:
                log(f"  the plan's limit is reached, so this waits and carries on by itself ({str(error)[:160]})")
            waits += 1
            time.sleep(LIMIT_WAIT)
        except SignedOut as error:
            raise SystemExit(f"{error}. Connect the account again; everything so far is saved.") from None
        except (TeacherError, ValueError, KeyError, TypeError) as error:
            offline = isinstance(error, Unreachable)
            attempt += 1
            log(f"  unusable answer ({attempt}/{tries}): {str(error)[:160]}")
    if offline:
        raise SystemExit("The teacher stopped responding. Everything so far is saved; run the same command to continue.")
    if otherwise is not None:
        return otherwise
    raise SystemExit("The teacher kept giving unusable answers. Everything so far is saved; run the same command to continue.")


def tried(teacher, *request):
    """A plain answer, or nothing if that went wrong. The strict request that follows then deals with it."""
    try:
        return teacher.plain(*request)
    except TeacherError:
        return ""


def connect(name, address=None):
    """The teacher with this name: "claude:opus" is an account, anything else a model in Ollama."""
    from . import accounts
    return accounts.Account(name) if accounts.is_account(name) else Ollama(name, address)


class Aside:
    """Work that goes on next to something else. result() waits for it and passes on what went wrong. It never holds up the end of the program."""

    def __init__(self, work, *args):
        self.work, self.args, self.got, self.error = work, args, None, None
        self.thread = threading.Thread(target=self._go, daemon=True)
        self.thread.start()

    def _go(self):
        try:
            self.got = self.work(*self.args)
        except BaseException as error:      # a run that has to end says so with SystemExit
            self.error = error

    def result(self):
        self.thread.join()
        if self.error:
            raise self.error
        return self.got


HERE = threading.local()      # .dropped: set once nobody waits for what this thread is doing


def ahead(teacher, work, items, wanted=lambda: MOST_AT_ONCE, in_order=True):
    """(item, work(item)) in order, a few at the same time if the teacher can do that. Whoever stops listening early wastes the
    ones already under way; `wanted` says how many more will probably be needed, so that few are. Without `in_order`
    the first one to be ready comes first, so a slow one holds up nothing."""
    if getattr(teacher, "at_once", 1) < 2:
        for item in items:
            yield item, work(item)
        return
    pool, waiting, items, dropped = ThreadPoolExecutor(MOST_AT_ONCE), deque(), iter(items), threading.Event()

    def go(item):
        HERE.dropped = dropped
        return work(item)
    try:
        while True:
            while len(waiting) < max(1, min(teacher.at_once, wanted())) and (item := next(items, waiting)) is not waiting:
                waiting.append((item, pool.submit(go, item)))
            if not waiting:
                return
            if not in_order:
                wait([job for _, job in waiting], return_when=FIRST_COMPLETED)
            item, job = first = next((x for x in waiting if in_order or x[1].done()))
            waiting.remove(first)
            yield item, job.result()
    finally:
        dropped.set()
        pool.shutdown(wait=False, cancel_futures=True)
