"""The app in the browser: a small server on this computer only. The pages are in pages/, the work is done by jobs.py.

Whoever can open it can start programs here, so every request needs the key from the link that the app prints (kept in a cookie
after that), and requests sent by other websites are refused."""
import getpass
import hmac
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import accounts, engine, jobs, machine, pick, remote, system, timing, use
from .run import projects_dir, start
from .store import home, read_json, slug, write_json
from .teacher import PREFERRED, Server, TeacherError, _call

PORTS, PAGES = range(4870, 4890), Path(__file__).with_name("pages")
KINDS = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".woff2": "font/woff2", ".svg": "image/svg+xml"}
IDLE = 300          # a model that nobody tries for this long is put away again
MOST_TEXTS = 200    # answered per request; the page sends a long list in parts
DEFAULTS = {"remote": None, "limits": {}, "teacher": None, "lead": None, "ollama_there": False, "search": True}


class Refused(Exception):
    """Something the person can put right. The page shows the text."""

    def __init__(self, text, code=400, **more):
        super().__init__(text)
        self.code, self.more = code, more


# --- settings and computers ---------------------------------------------------------------------------------------------------------

def settings():
    return {**DEFAULTS, **read_json(home() / "settings.json", {})}


def change_settings(q):
    new = {k: q[k] for k in DEFAULTS if k in q}
    if new.get("remote"):
        try:
            remote.address(new["remote"])
        except ValueError as error:
            raise Refused(str(error)) from None
    if "limits" in new:
        new["limits"] = {k: max(0, int(new["limits"].get(k) or 0)) for k in engine.LIMITS}
    home().mkdir(parents=True, exist_ok=True)
    write_json(home() / "settings.json", {**settings(), **new})
    return settings()


_others, _found, _lock = {}, {}, threading.Lock()


def other(host):
    with _lock:
        if host not in _others:
            _others[host] = remote.Remote(host)
        return _others[host]


def check_machine(q):
    """Look at this computer, or at the other one. A password is used once and forgotten."""
    host = (q.get("remote") or "").strip()
    if not host:
        found = machine.look(str(home()))
        found["engine"] = found["engine"] or engine.installed()
    else:
        try:
            there = other(host)
            if q.get("password"):
                there.let_in(q["password"])
            found = there.look()
        except ValueError as error:
            raise Refused(str(error)) from None
        except remote.NeedsPassword as error:
            raise Refused(str(error), password=True) from None
        except engine.EngineError as error:
            raise Refused(str(error)) from None
    _found[host] = found
    return machine.judge(found, q.get("limits"))


def facts(host):
    if (host or "") not in _found:
        check_machine({"remote": host})
    return _found[host or ""]


# --- teachers ---------------------------------------------------------------------------------------------------------------------------

_pull = {}


def ollama(host=None):
    """The models in the Ollama here, or in the other computer's."""
    try:
        if host:
            there = other(host)
            where = there.ollama()
            tags = json.loads(there.sh(f"curl -s -m 20 http://{where}/api/tags || true") or "null") if where else None
        else:
            tags = _call(Server().url, "/api/tags", timeout=20)
    except (SystemExit, TeacherError, engine.EngineError, ValueError):
        tags = None
    if not tags:
        return {"running": False, "models": []}
    models = [{"id": m["name"], "name": m["name"].removesuffix(":latest"), "gb": round(m.get("size", 0) / 1e9, 1), "good": m["name"] in PREFERRED} for m in tags["models"] if "embed" not in m["name"]]
    order = {n: i for i, n in enumerate(PREFERRED)}
    return {"running": True, "models": sorted(models, key=lambda m: (order.get(m["id"], 99), m["id"]))}


def suggestion(host):
    """Which teacher to download, for a computer that has none: the one we know best, or a smaller one if that won't fit."""
    f = facts(host)
    big = sum(c["total"] for c in f["cards"]) >= 15 or f["memory"] >= 30
    return {"id": "gemma4:26b-a4b-it-qat", "name": "Gemma 4", "gb": 16, "note": ""} if big else {"id": "qwen3.5:9b", "name": "Qwen 3.5", "gb": 7, "note": "It fits this computer, but we haven't tested it much."}


def teachers(q):
    s = settings()
    with ThreadPoolExecutor(5) as pool:
        here, there = pool.submit(ollama), pool.submit(ollama, s["remote"]) if s["remote"] else None
        states = {k: pool.submit(p.status) for k, p in accounts.PROVIDERS.items()}
        out = {"here": here.result(), "there": there.result() if there else None, "accounts": [{"id": k, "name": p.name, "about": p.about, **states[k].result()} for k, p in accounts.PROVIDERS.items()]}
    return {**out, "suggestion": suggestion(None), "suggestion_there": suggestion(s["remote"]) if s["remote"] else None, "pull": dict(_pull), "host": s["remote"], "settings": s}


def models(q):
    p = provider(q)
    try:
        found = p.models()
    except (TeacherError, OSError) as error:
        raise Refused(str(error)) from None
    return {"models": [{**m, "id": f"{p.key}:{m['id']}"} for m in found]}


def pull(q):
    """Download a teacher into Ollama, in the background."""
    name, host = str(q["model"]), settings()["remote"] if q.get("there") else None
    if not re.fullmatch(r"[\w.:/-]+", name):
        raise Refused("That isn't the name of a model.")
    if _pull.get("busy"):
        return dict(_pull)
    _pull.clear()
    _pull.update(busy=True, model=name, there=bool(host), share=0, problem=None)

    def go():
        try:
            if host:
                there = other(host)
                there.sh(f"curl -sS -N -X POST http://{there.ollama()}/api/pull -d '{json.dumps({'model': name, 'stream': False})}' | tail -c 300", timeout=6 * 3600)
                if not any(m["id"] == name for m in ollama(host)["models"]):
                    raise TeacherError("the download failed")
            else:
                request = urllib.request.Request(Server().url + "/api/pull", json.dumps({"model": name}).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=600) as answer:
                    parts = {}
                    for line in answer:
                        said = json.loads(line)
                        if said.get("error"):
                            raise TeacherError(said["error"])
                        if said.get("total"):
                            parts[said.get("digest")] = said.get("completed", 0), said["total"]
                            _pull["share"] = sum(a for a, _ in parts.values()) / sum(b for _, b in parts.values())
            _pull.update(busy=False, share=1)
        except (Exception, SystemExit) as error:
            _pull.update(busy=False, problem=f"The download stopped: {str(error)[:200]}")
    threading.Thread(target=go, daemon=True).start()
    return dict(_pull)


_signing = {"account": None, "attempt": None, "installing": False, "problem": None}


def provider(q):
    if q.get("account") not in accounts.PROVIDERS:
        raise Refused("There is no such account.", 404)
    return accounts.PROVIDERS[q["account"]]


def connection(q):
    """What the sign-in page has to show now."""
    p, mine = provider(q), _signing["account"] == q["account"]
    attempt = _signing["attempt"] if mine else None
    return {"name": p.name, "note": p.note, "here": accounts.has_browser(), **p.status(),
            "installing": mine and _signing["installing"], "problem": _signing["problem"] if mine else None, "sign_in": attempt.state if attempt else None}


def install(q):
    p = provider(q)
    if not _signing["installing"]:
        _signing.update(account=p.key, attempt=None, installing=True, problem=None)

        def go():
            try:
                p.add_program()
            except (TeacherError, OSError) as error:
                _signing["problem"] = str(error)
            _signing["installing"] = False
        threading.Thread(target=go, daemon=True).start()
    return connection(q)


def sign_in(q):
    p = provider(q)
    stop_sign_in(q)
    _signing.update(account=p.key, problem=None, attempt=accounts.SignIn(p, here=bool(q.get("here"))))
    return connection(q)


def stop_sign_in(q):
    if _signing["attempt"]:
        _signing["attempt"].stop()
        _signing["attempt"] = None
    return {}


def give_code(q):
    attempt = _signing["attempt"]
    if not attempt:
        raise Refused("Start the sign-in again.")
    try:
        attempt.answer(str(q.get("code", "")))
    except (ValueError, OSError) as error:
        raise Refused(str(error)) from None
    return connection(q)


def sign_out(q):
    p = provider(q)
    p.sign_out()
    p.status(fresh=True)
    return connection(q)


# --- projects ------------------------------------------------------------------------------------------------------------------------------

def folder_of(name):
    """Only a name that is in the projects folder, letter for letter. So no name can lead out of it, and every name that --name made works."""
    if name not in os.listdir(projects_dir()) or not (projects_dir() / name / "run.json").exists():
        raise Refused("There is no such model.", 404)
    return projects_dir() / name


def phase(folder, state, job):
    if (folder / "scorecard.json").exists():
        return "finished"
    return "training" if "plan" in state["done"] or state.get("answers") or job.get("want") == "train" or job.get("started") else "questions"


def score(card):
    return min(card["exam"].values(), key=lambda m: m["accuracy"])


def everything(_):
    rows = []
    for path in sorted(projects_dir().glob("*/run.json"), key=lambda p: -p.stat().st_mtime):
        folder, state = path.parent, read_json(path)
        job, card = read_json(folder / "job.json", {}), read_json(folder / "scorecard.json")
        rows.append({"id": folder.name, "sentence": state["sentence"], "title": (card or {}).get("task", {}).get("title") or (read_json(folder / "task.json") or {}).get("title"),
                     "phase": phase(folder, state, job), "running": jobs.running(folder), "problem": job.get("problem"), "accuracy": score(card)["accuracy"] if card else None})
    return {"projects": rows, "settings": settings(), "ready": (home() / "settings.json").exists()}


def project(name):
    folder = folder_of(name)
    state, job, running = read_json(folder / "run.json"), read_json(folder / "job.json", {}), jobs.running(folder)
    out = {"id": name, "sentence": state["sentence"], "phase": phase(folder, state, job), "running": running, "problem": job.get("problem"), "wanted": job.get("want")}
    if out["phase"] == "questions":
        out.update(questions=read_json(folder / "questions.json") if "questions" in state["done"] else None, answers=read_json(folder / "drafts.json", []))
    if out["phase"] == "training":
        now = read_json(folder / "progress.json", {})
        ready = now.get("step") != "install" if state.get("remote") else engine.installed()
        out["steps"], out["left"] = timing.steps(state, now, running, state.get("training_guess", 300), ready)
        out["waiting"] = running and not jobs.locked(folder) and jobs.locked(home(), "training.lock")
    if out["phase"] == "finished":
        out["card"], out["path"] = read_json(folder / "scorecard.json"), str(folder / "model" if (folder / "model").exists() else folder)
        out["card"]["measured"] = score(out["card"])
        out["changing"] = pick.is_pick(out["card"]["task"])
    return out


def make(q):
    """A new project from the person's sentence. It begins by thinking of questions."""
    sentence, s = " ".join(str(q.get("sentence", "")).split()), settings()
    if len(sentence) < 8:
        raise Refused("Describe in a sentence what it should decide.")
    if not s["teacher"]:
        raise Refused("Choose a teacher first.")
    if q.get("instead"):        # the person went back and changed the sentence: the first try isn't needed any more
        old = projects_dir() / str(q["instead"])
        if q["instead"] in os.listdir(projects_dir()) and (old / "run.json").exists():
            state = read_json(old / "run.json")
            if "plan" not in state["done"] and not state.get("answers"):
                if state["sentence"] == sentence and state.get("no_search") == (not q.get("search", True)) and (state["teacher"], state["lead"]) == (s["teacher"], s["lead"]):
                    return project(old.name)
                jobs.stop(old)
                shutil.rmtree(old, ignore_errors=True)
    name = base = slug(sentence)
    n = 1
    while (projects_dir() / name).exists():
        n += 1
        name = f"{base}-{n}"
    judged = machine.judge(facts(s["remote"]), s["limits"])
    change_settings({"search": bool(q.get("search", True))})
    folder = start(sentence, "fast", name, s["teacher"], no_search=not q.get("search", True), lead=s["lead"], limits=s["limits"], remote=s["remote"],
                   ollama_there=bool(s["remote"] and s["ollama_there"]), training_guess=60 * judged["minutes"], size=judged["size"])
    jobs.begin(folder, "questions")
    return project(name)


def answer(name, q):
    """One answer. After the last one the training begins and needs nobody."""
    folder = folder_of(name)
    questions, drafts, n = read_json(folder / "questions.json", []), read_json(folder / "drafts.json", []), int(q.get("number", -1))
    if phase(folder, read_json(folder / "run.json"), read_json(folder / "job.json", {})) != "questions":
        raise Refused("The training has already begun, so answers can't be changed any more.")
    if questions:
        if not 0 <= n < len(questions):
            raise Refused("There is no such question.")
        listed = questions[n]["answers"]
        said = listed[q["choice"]] if isinstance(q.get("choice"), int) and 0 <= q["choice"] < len(listed) else " ".join(str(q.get("text", "")).split())
        if not said:
            raise Refused("Choose an answer, or type your own.")
        drafts += [None] * (len(questions) - len(drafts))
        drafts[n] = {"question": questions[n]["question"], "answer": said[:1000]}
        write_json(folder / "drafts.json", drafts)
        if not all(drafts) or n < len(questions) - 1:
            return project(name)
    jobs.begin(folder, "train")
    return project(name)


def pause(name, q):
    folder = folder_of(name)
    if not jobs.stop(folder):
        raise Refused("It is still saving. Try again in a minute.")
    return project(name)


def go_on(name, q):
    folder = folder_of(name)
    if not jobs.running(folder):
        state = read_json(folder / "run.json")
        jobs.begin(folder, "questions" if phase(folder, state, read_json(folder / "job.json", {})) == "questions" else "train")
    return project(name)


def remove(name, q):
    folder = folder_of(name)
    jobs.stop(folder)
    _model.put_away(name)
    shutil.rmtree(folder)
    return {}


# --- trying a finished model ----------------------------------------------------------------------------------------------------------------

class _Loaded:
    """At most one model stays loaded between questions. One thread does all of it: Linux ends the model's process when the
    thread that started it ends, and a request's own thread is gone as soon as the page closes its connection."""

    def __init__(self):
        self.worker = ThreadPoolExecutor(1)
        self.lock, self.model, self.used = threading.Lock(), None, 0

    def ask(self, name, texts, options):
        return self.worker.submit(self._ask, name, texts, options).result()

    def _ask(self, name, texts, options):
        with self.lock:
            if not self.model or self.model.name != name:
                self._close()
                try:
                    self.model = use.Model(name)
                except (SystemExit, engine.EngineError) as error:
                    raise Refused(str(error)) from None
                threading.Thread(target=self._watch, daemon=True).start()
            out = []
            for text in texts:
                try:
                    out.append({"answers": self.model.decide(text, options)})
                except ValueError as error:
                    out.append({"problem": str(error)})
                except (engine.EngineError, OSError) as error:
                    if self.model.model.process.poll() is not None:
                        self._close()
                        raise Refused("The model stopped. Please try again.") from None
                    out.append({"problem": "Too long: at most about 750 words." if "token" in str(error) else str(error)})
            self.used = time.time()
            return out

    def _watch(self):
        mine = self.model
        while self.model is mine:
            time.sleep(10)
            with self.lock:
                if self.model is mine and self.used and time.time() - self.used > IDLE:
                    self._close()

    def _close(self):
        if self.model:
            try:
                self.model.close()
            except OSError:
                pass
        self.model, self.used = None, 0

    def put_away(self, name=None):
        with self.lock:
            if self.model and name in (None, self.model.name):
                self._close()


_model = _Loaded()


def decide(name, q):
    folder_of(name)
    texts = [str(t) for t in q.get("texts") or []][:MOST_TEXTS]
    if not texts:
        raise Refused("Type a text first.")
    return {"results": _model.ask(name, texts, [str(o) for o in q["options"]] if q.get("options") else None)}


# --- the server --------------------------------------------------------------------------------------------------------------------------------

LOOK = {"everything": everything, "teachers": teachers, "models": models, "connection": connection}
DO = {"settings": change_settings, "machine": check_machine, "pull": pull, "install": install, "sign-in": sign_in, "stop-sign-in": stop_sign_in, "code": give_code, "sign-out": sign_out, "make": make}
WITH = {"answer": answer, "pause": pause, "go-on": go_on, "remove": remove, "decide": decide}


class Handler(BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version, key = "HTTP/1.1", "local-decider", "", ""

    def log_message(self, *_):
        pass

    def send(self, code, body, kind="application/json; charset=utf-8", **headers):
        body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                     "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'", **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    @property
    def cookie(self):       # cookies are shared between ports, so the port is part of the name
        return f"local-decider-{self.server.server_address[1]}"

    def known(self):
        given = re.search(rf"(?:^|; ){self.cookie}=([\w-]+)", self.headers.get("Cookie", ""))
        return bool(given) and hmac.compare_digest(given[1], self.key)

    def from_here(self):
        """Did the person who started the app open this page, on this computer and at the app's own address? Another name for it means that a strange page led the browser here."""
        return self.client_address[0] == self.connection.getsockname()[0] == self.headers.get("Host", "").split(":")[0] and same_person(self.server.server_address[1], self.client_address[1])

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/hello":
            return self.send(200, {"app": "local-decider", "proof": proof(self.key, q.get("ask", ""), self.server.server_address[1])})
        if url.path == "/" and "key" in q:
            given = q["key"].encode()
            if not hmac.compare_digest(given, self.key.encode()) and not (hmac.compare_digest(given, browser_key(self.key).encode()) and self.from_here()):
                return self.closed()
            return self.send(303, b"", Location="/", Set_Cookie=f"{self.cookie}={self.key}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000")
        if not self.known():
            return self.closed()
        if url.path.startswith("/api/"):
            return self.answer(url.path[5:], q, LOOK)
        file = PAGES / ("index.html" if url.path == "/" else url.path[1:])
        if file.parent != PAGES or file.suffix not in KINDS or not file.is_file():
            return self.send(404, {"problem": "There is no such page."})
        self.send(200, file.read_bytes(), KINDS[file.suffix])

    def do_POST(self):
        origin = self.headers.get("Origin")
        size = int(self.headers.get("Content-Length") or 0)
        if not self.known() or origin and urlparse(origin).netloc != self.headers.get("Host") or self.headers.get("Content-Type", "").split(";")[0] != "application/json" or size > 5_000_000:
            self.close_connection = True
            return self.send(403, {"problem": "Open the link that the app printed when it started."})
        try:
            q = json.loads(self.rfile.read(size) or b"{}")
            assert isinstance(q, dict)
        except (ValueError, AssertionError):
            return self.send(400, {"problem": "That request couldn't be read."})
        self.answer(urlparse(self.path).path[5:], q, DO)

    def answer(self, what, q, table):
        try:
            part = [unquote(p) for p in what.split("/")]       # after the split, so that %2F stays inside a name
            if part[0] == "project" and len(part) == 2 and table is LOOK:
                return self.send(200, project(part[1]))
            if part[0] == "project" and len(part) == 3 and table is DO and part[2] in WITH:
                return self.send(200, WITH[part[2]](part[1], q))
            if what not in table:
                raise Refused("There is no such page.", 404)
            self.send(200, table[what](q))
        except Refused as error:
            self.send(error.code, {"problem": str(error), **error.more})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (Exception, SystemExit) as error:
            print(f"{time.strftime('%H:%M:%S')} {what}: {type(error).__name__}: {error}", flush=True)
            self.send(500, {"problem": f"Something went wrong: {str(error)[:300] or type(error).__name__}"})

    def closed(self):
        self.send(403, b"<!doctype html><meta name=viewport content='width=device-width'><title>Local Decider</title><p style='font:16px system-ui;max-width:32em;margin:20vh auto;padding:0 1em'>"
                       b"To open Local Decider, use the link that the app printed when it started.", "text/html; charset=utf-8")


def the_key():
    path = home() / "web-key"
    if not path.exists():
        home().mkdir(parents=True, exist_ok=True)
        with open(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w") as f:
            f.write(secrets.token_urlsafe(24))
    return path.read_text().strip()


def proof(key, ask, port):
    """Shows that an app knows the key without giving it away. With the port, so that a program can't pass the question on to an app at another one."""
    return hmac.new(key.encode(), f"{port} {ask}".encode(), "sha256").hexdigest()


def browser_key(key):
    """Stands for the key in the link that starts the browser. On Linux every user can read a browser's command line, so this one works only for the person who started the app."""
    return hmac.new(key.encode(), b"browser", "sha256").hexdigest()


def same_person(port, theirs):
    """Did this person, or root, open the connection from port `theirs` of this computer? Where the system doesn't tell, other users can't read the command line either."""
    tables = [t.read_text() for t in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")) if os.access(t, os.R_OK)]
    if not tables or os.environ.get("WSL_DISTRO_NAME"):      # there the browser runs in Windows
        return True
    rows = [line.split() for table in tables for line in table.splitlines()[1:]]
    owners = {int(r[7]) for r in rows if [int(end.rsplit(":", 1)[1], 16) for end in r[1:3]] == [theirs, port]}
    return bool(owners) and owners <= {0, os.getuid()}


def already_open(ports):
    """The port of our app if it is open. Whatever else answers there, such as another user's app, never gets our link, because the key is in it."""
    for port in ports:
        ask = secrets.token_urlsafe(16)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/hello?ask={ask}", timeout=2) as answer:
                if hmac.compare_digest(str(json.loads(answer.read(10_000))["proof"]).encode(), proof(the_key(), ask, port).encode()):
                    return port
        except urllib.error.HTTPError:
            pass
        except urllib.error.URLError:       # nobody there, so our app would have taken this port
            return None
        except (OSError, ValueError, LookupError, TypeError, http.client.HTTPException):
            pass
    return None


class Listener(ThreadingHTTPServer):
    allow_reuse_address = not system.WINDOWS        # there it would let two apps listen at the same address

    def server_bind(self):      # the usual one also looks up this computer's full name, which can take half a minute on a Mac
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def server(address="127.0.0.1", port=0):
    kind = type("Handler", (Handler,), {"key": the_key()})
    for p in [port] if port else PORTS:
        try:
            made = Listener((address, p), kind)
            made.daemon_threads = True
            return made
        except OSError as error:
            problem = error
    raise SystemExit(f"Can't open port {port or PORTS[0]}: {problem}")


def serve(address="127.0.0.1", port=0, browser=True):
    projects_dir().mkdir(parents=True, exist_ok=True)
    open_it = lambda link: browser and accounts.has_browser() and webbrowser.open(link.replace(the_key(), browser_key(the_key())))
    there = already_open([port] if port else PORTS)
    if there:
        link = f"http://127.0.0.1:{there}/?key={the_key()}"
        print(f"Local Decider is already open: {link}")
        open_it(link)
        return
    s = server(address, port)
    port = s.server_address[1]
    link = f"http://{'127.0.0.1' if address == '0.0.0.0' else s.server_address[0]}:{port}/?key={the_key()}"
    jobs.carry_on()
    print(f"Local Decider is open in your browser:\n\n  {link}\n\nKeep that link to yourself: whoever has it can use the app.", flush=True)
    if address not in ("127.0.0.1", "localhost"):
        print(f"Other computers can reach it as http://{socket.gethostname()}:{port}/?key=... The connection isn't encrypted, so only do this on a network you trust.", flush=True)
    elif not accounts.has_browser():
        print(f"Is your browser on another computer? Run this there, then open the same link:\n  ssh -L {port}:127.0.0.1:{port} {getpass.getuser()}@{socket.gethostname()}", flush=True)
    print("Press Ctrl+C to close the app. A training that is running carries on.", flush=True)
    open_it(link)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed. Open it again with: local-decider")
    finally:
        _model.put_away()
        s.server_close()
