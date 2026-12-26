"""Train on another computer over SSH. It offers the same functions as engine.py, so a run doesn't notice the difference.

Everything there lives in one folder, ~/.cache/local-decider. A training goes on when the connection drops: it is started on its
own, writes a log, and this side only looks at that log. The finished model is copied back and the project's files there are removed."""
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

from . import engine, machine, system
from .engine import PACKAGES, SIZES, EngineError
from .store import home

HOME = ".cache/local-decider"       # inside the other computer's home folder
PATIENCE = 3600                     # seconds without contact before giving up
LOOK = 10 if system.WINDOWS else 3   # seconds between two looks at the log. ssh on Windows can't share one connection, so each look is a new one


def address(text):
    """("sam@gaming-pc", port or None). Only what can't be mistaken for an option or a command."""
    found = re.fullmatch(r"((?:[A-Za-z0-9_][\w.-]*@)?(?:[A-Za-z0-9][\w.-]*|\[[0-9A-Fa-f:]+\]))(?::(\d{1,5}))?", text.strip())
    if not found:
        raise ValueError("That doesn't look like a computer's name or address. It should look like sam@gaming-pc.")
    return found[1].replace("[", "").replace("]", ""), found[2]


def key():
    """This app's own login key, made on first use. It never leaves this computer."""
    path = home() / "login-key"
    if not path.exists():
        home().mkdir(parents=True, exist_ok=True)
        made = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "local-decider", "-f", str(path)], capture_output=True, stdin=subprocess.DEVNULL)
        if made.returncode:
            raise EngineError("Couldn't make a login key: " + made.stderr.decode(errors="replace").strip()[-200:])
    return path


def asker(folder, password):
    """ssh takes a password only from a person or from a helper program like this one. These are the settings that make ssh use it."""
    if system.WINDOWS:      # a batch file can't print every character safely, so it lets Python do it
        ask = Path(folder, "ask.cmd")
        ask.write_text(f'@"{sys.executable}" -I -c "import os,sys; sys.stdout.buffer.write((os.environ[\'LOCAL_DECIDER_PASSWORD\'] + chr(10)).encode())"\r\n', encoding="utf-8", newline="")
    else:
        ask = Path(folder, "ask")
        ask.write_text("#!/bin/sh\nprintf '%s\\n' \"$LOCAL_DECIDER_PASSWORD\"\n")
        ask.chmod(0o700)
    return {"SSH_ASKPASS": str(ask), "SSH_ASKPASS_REQUIRE": "force", "DISPLAY": os.environ.get("DISPLAY") or ":0", "LOCAL_DECIDER_PASSWORD": password}


class Lost(EngineError):
    """No contact with the other computer."""


class NeedsPassword(EngineError):
    """It is there, but doesn't let us in."""


class Remote:
    SIZES, epochs, set_temperature = SIZES, staticmethod(engine.epochs), staticmethod(engine.set_temperature)

    def __init__(self, host, project="check"):
        self.host, self.port = address(host)
        self.work, self._sockets, self._tunnel = f"{HOME}/work/{project}", tempfile.mkdtemp(prefix="ld-", dir=None if system.WINDOWS else "/tmp"), None       # a short path: ssh allows about 100 characters
        self.common = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "StrictHostKeyChecking=accept-new",
                       *([] if system.WINDOWS else ["-o", "ControlMaster=auto", "-o", f"ControlPath={self._sockets}/%C", "-o", "ControlPersist=60"]), *(["-p", self.port] if self.port else [])]
        if (home() / "login-key").exists():
            self.common += ["-i", str(home() / "login-key")]

    # --- getting in

    def let_in(self, password):
        """Use a password once, to add this app's login key over there. The password is handed to ssh and then forgotten: it is
        never written down, logged or put in a command."""
        if not password or "\n" in password or "\0" in password:
            raise NeedsPassword("Type the password you use to log in to that computer.")
        line = "restrict,port-forwarding " + key().with_name("login-key.pub").read_text().strip()
        command = f"umask 077; mkdir -p ~/.ssh && touch ~/.ssh/authorized_keys && (grep -qF {shlex.quote(line.split()[2])} ~/.ssh/authorized_keys || printf '\\n%s\\n' {shlex.quote(line)} >> ~/.ssh/authorized_keys)"
        try:
            done = subprocess.run(["ssh", "-o", "PreferredAuthentications=password,keyboard-interactive", "-o", "PubkeyAuthentication=no", "-o", "NumberOfPasswordPrompts=1", "-o", "ConnectTimeout=10",
                                   "-o", "StrictHostKeyChecking=accept-new", *([] if system.WINDOWS else ["-o", "ControlPath=none"]), *(["-p", self.port] if self.port else []), self.host, command],
                                  env={**os.environ, **asker(self._sockets, password)}, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, **system.alone())
        except subprocess.TimeoutExpired:
            raise Lost(f"{self.host} didn't answer in time") from None
        except OSError:
            raise EngineError("The ssh program isn't installed on this computer.") from None
        said = done.stderr.decode(errors="replace")
        if done.returncode == 255 and "permission denied" in said.lower():
            asks = re.search(r"Permission denied \(([^)]*)\)", said)
            if asks and "password" not in asks[1] and "keyboard" not in asks[1]:
                raise NeedsPassword(f"{self.host} doesn't accept passwords at all, only login keys. Add this line to ~/.ssh/authorized_keys there, then leave the password empty: {line}")
            raise NeedsPassword("That name and password weren't accepted.")
        if done.returncode == 255:
            raise Lost(self.explain(said))
        if done.returncode:
            raise EngineError(f"{self.host} let us in, but the login key couldn't be saved there: {said.strip()[-200:]}")
        if "-i" not in self.common:
            self.common += ["-i", str(key())]
        try:
            self.sh("true")
        except NeedsPassword:
            raise EngineError(f"The password was right, but {self.host} doesn't accept login keys, so this app couldn't reconnect by itself later.") from None

    def forget(self):
        """Take our login key away again over there."""
        if (home() / "login-key.pub").exists():
            mine = (home() / "login-key.pub").read_text().split()[1]
            self.sh(f"grep -vF {shlex.quote(mine)} ~/.ssh/authorized_keys > ~/.ssh/authorized_keys.ld; cat ~/.ssh/authorized_keys.ld > ~/.ssh/authorized_keys; rm -f ~/.ssh/authorized_keys.ld")

    # --- talking to it

    def sh(self, command, feed=None, timeout=60):
        """What a command there prints. The command must already be safe for a shell."""
        try:
            done = subprocess.run(["ssh", *self.common, self.host, "exec /bin/sh -c " + shlex.quote(command)], input=feed if feed is not None else b"", capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise Lost(f"{self.host} didn't answer in time") from None
        except OSError:
            raise EngineError("The ssh program isn't installed on this computer.") from None
        if done.returncode == 255:
            said = done.stderr.decode(errors="replace")
            raise (NeedsPassword if "permission denied" in said.lower() else Lost)(self.explain(said))
        if done.returncode:
            raise EngineError(f"{self.host}: {done.stderr.decode(errors='replace').strip()[-300:] or 'a command failed'}")
        return done.stdout.decode(errors="replace")

    def explain(self, said):
        name = self.host.split("@")[-1]
        name = f'"[{name}]:{self.port}"' if self.port else name
        for sign, meaning in (("Permission denied", f"{self.host} asks for a password. Type it below."),
                              ("Could not resolve", f"There is no computer called {self.host.split('@')[-1]} on your network."),
                              ("HOST IDENTIFICATION HAS CHANGED", f"{self.host} isn't the same computer as last time, so the connection was refused. If you reinstalled it, remove its old entry with: ssh-keygen -R {name}"),
                              ("Connection refused", f"{self.host} is on, but doesn't accept logins. Turn on its SSH server."),
                              ("timed out", f"{self.host} doesn't answer. Is it on?"), ("No route", f"{self.host} can't be reached. Is it on?")):
            if sign.lower() in said.lower():
                return meaning
        return f"Can't connect to {self.host}: {said.strip()[-200:] or 'no reason given'}"

    def patiently(self, work):
        """Try again while there is no contact, for an hour. Training over there goes on meanwhile."""
        since = None
        while True:
            try:
                return work()
            except Lost as error:
                since = since or time.time()
                if time.time() - since > PATIENCE:
                    raise SystemExit(f"{error} Everything so far is saved; continue when it can be reached again.") from None
                time.sleep(10)

    def look(self):
        """The same facts as for this computer."""
        program = Path(machine.__file__).read_bytes()
        try:
            out = self.sh(f"cat > /tmp/local-decider-look.$$ && python3 -I /tmp/local-decider-look.$$ ~/{HOME}; code=$?; rm -f /tmp/local-decider-look.$$; exit $code", program, 90)
        except EngineError as error:
            if "is not recognized" in str(error) or "ParserError" in str(error):
                raise EngineError(f"{self.host} runs Windows. Only a computer with Linux or macOS can do the training for another one. You can start this app on {self.host} itself instead.") from None
            raise
        return json.loads(out.strip().splitlines()[-1])

    def hang_up(self):
        if self._tunnel:
            self._tunnel.set()
        if not system.WINDOWS:
            subprocess.run(["ssh", *self.common, "-O", "exit", self.host], capture_output=True)
        shutil.rmtree(self._sockets, ignore_errors=True)

    def ollama(self):
        """Where Ollama answers over there, as seen from there. Like here, it may live in a Docker container that has no port outside."""
        return self.sh("""in_docker=$(ids=$(docker ps --format '{{.ID}} {{.Image}}' 2>/dev/null | awk '/ollama\\/ollama/{print $1}'); test -n "$ids" && docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}' $ids 2>/dev/null)
for a in 127.0.0.1 $in_docker; do curl -sf -m 5 -o /dev/null http://$a:11434/api/version && echo $a:11434 && break; done; true""").strip() or None

    def tunnel(self):
        """Make the other computer's Ollama reachable from here, and keep it that way."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            here = s.getsockname()[1]
        self._tunnel = stop = threading.Event()

        def hold():
            while not stop.is_set():
                try:
                    to = self.ollama() or "127.0.0.1:11434"     # looked up again every time: a container can get another address
                except EngineError:
                    stop.wait(3)
                    continue
                # "cat" ends when its input closes, so the tunnel never outlives this program
                process = subprocess.Popen(["ssh", *self.common, *([] if system.WINDOWS else ["-o", "ControlMaster=no", "-o", "ControlPath=none"]), "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{here}:{to}", self.host, "cat"],
                                           stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                while process.poll() is None and not stop.wait(1):
                    pass
                if process.poll() is None:
                    process.terminate()
                process.stdin.close()
                stop.wait(3)
        threading.Thread(target=hold, daemon=True).start()
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", here)) == 0:
                    break
            time.sleep(.2)
        return f"http://127.0.0.1:{here}"

    # --- the same functions as engine.py

    @property
    def python(self):
        return f"~/{HOME}/engine/{PACKAGES[0].replace('==', '-')}/bin/python"

    def installed(self):
        return self.sh(f"test -e {self.python.replace('bin/python', 'ready')} && echo yes || true").strip() == "yes"

    def setup(self, log=print):
        if self.installed():
            return
        gpu = bool(self.cards())
        log(f"installing the training program on {self.host} (once; {'about 7 GB' if gpu else 'about 1 GB'})")
        folder = self.python.replace("/bin/python", "")
        plain = "" if gpu else " $(test $(uname) = Linux && echo --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)"
        # uv goes into our own folder there, so nothing else on that computer changes
        self.sh(f"""set -e; mkdir -p ~/{HOME}; export UV_CACHE_DIR=~/{HOME}/uv-cache UV_PYTHON_INSTALL_DIR=~/{HOME}/python
if command -v uv >/dev/null; then uv=uv; else uv=~/{HOME}/uv/uv; test -x $uv || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$HOME/{HOME}/uv UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh >/dev/null 2>&1; fi
$uv venv -q --clear --python 3.12 {folder}
$uv pip install -q --python {folder}/bin/python {' '.join(PACKAGES)}{plain}
rm -rf ~/{HOME}/uv-cache; touch {folder}/ready""", timeout=3600)

    def gpus(self):
        try:
            return self._cards()
        except Lost:
            return []

    def cards(self):
        """The same for a decision that lasts: no contact doesn't mean no graphics card, so wait for it."""
        return self.patiently(self._cards)

    def _cards(self):
        out = self.sh("nvidia-smi --query-gpu=index,memory.free,utilization.gpu,memory.total --format=csv,noheader,nounits 2>/dev/null || true")
        rows = [[int(re.sub(r"\D", "", x) or 0) for x in line.split(",")] for line in out.splitlines() if line.count(",") == 3]
        return sorted(((i, free / 1024, busy, total / 1024) for i, free, busy, total in rows), key=lambda g: -g[1])

    def best_size(self):
        return engine.best_size(self.cards)

    def free_gpu(self, teacher, log, size, scoring=False):
        return engine.free_gpu(teacher if self._tunnel else None, log, size, cards=self.cards, scoring=scoring)       # an Ollama here holds no memory over there

    def score(self, model, pairs, gpu, logfile):
        there = str(model)
        if isinstance(model, Path):
            there = f"{self.work}/{model.name}"
            if not self.patiently(lambda: self.sh(f"test -e ~/{there}/decider.json && echo yes || true")).strip():
                self.push(model, there)
            there = f"$HOME/{there}"
        sent = self.files([a for a, _ in pairs])
        names = " ".join(f"$HOME/{self.work}/{Path(x).name}" for pair in pairs for x in pair)
        self.job(f"score {there} {'cpu' if gpu is None else 'cuda'} {names}", gpu, logfile, (sent, there, names))
        self.fetch_scores(pairs)

    def fetch_scores(self, pairs):
        for _, out in pairs:
            text = self.patiently(lambda: self.sh(f"cat ~/{self.work}/{shlex.quote(Path(out).name)}"))
            json.loads(text)
            Path(out).write_text(text, encoding="utf-8")

    def train(self, data, out, gpu, free, size, rounds, seed, logfile, log, on_step=lambda done, of: None, after=(), held=()):
        sent = self.files([data, *[a for a, *_ in (*after, *held)]])
        there = lambda pairs: [[f"HERE/{Path(x).name}" for x in pair] for pair in pairs]
        said = engine.settings(f"HERE/{data.name}", f"HERE/{out.name}.part", gpu, free, size, rounds, seed, there(after), there(held))
        said = json.dumps(said).replace("HERE/", f"$HOME/{self.work}/").replace('"', '\\"')
        self.job(f'train "{said}"', gpu, logfile, (sent, data.name, out.name, size, rounds, seed, there(after), there(held)), engine.progress(log, on_step), f"rm -rf {out.name} && mv {out.name}.part {out.name}")
        log("  copying the model back")
        self.pull(f"{self.work}/{out.name}", out)
        self.fetch_scores([*after, *((a, x) for a, *out in held for x in out)])

    def files(self, paths):
        """Copy the worker and these files there. Returns what was in them, as one short code."""
        self.patiently(lambda: self.sh(f"mkdir -p ~/{self.work}"))
        paths = [Path(engine.WORKER), *map(Path, paths)]
        for p in paths:
            self.patiently(lambda: self.sh(f"cat > ~/{self.work}/{shlex.quote(p.name)}", p.read_bytes(), 600))
        return hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in paths)).hexdigest()

    def job(self, words, gpu, logfile, what, on_line=lambda line: None, then=""):
        """Start the worker there and follow its log until it ends. If the same job is already running there, only follow it.
        what: all that decides the result. If the last job there had the same and finished while we had no contact, its result is used."""
        mark = "# " + hashlib.sha256(json.dumps(what).encode()).hexdigest()
        env = " ".join([f"CUDA_VISIBLE_DEVICES={'' if gpu is None else gpu}", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "TOKENIZERS_PARALLELISM=false", "PYTHONUNBUFFERED=1", f"HF_HOME=$HOME/{HOME}/models",
                        *([f"OMP_NUM_THREADS={engine.LIMITS['cores'] or '$(n=$(( ($(getconf _NPROCESSORS_ONLN) + 1) / 2 )); echo $(( n > 8 ? 8 : n )))'}"] if gpu is None else [])])
        script = f"{mark}\ncd ~/{self.work} || exit 1\necho $$ > pid\n{env} {self.python} engine_worker.py {words} > log 2>&1 & child=$!\ntrap 'kill -TERM $child' TERM\nwait $child; code=$?\nwhile kill -0 $child 2>/dev/null; do wait $child; code=$?; done\n" + (f"if [ $code = 0 ]; then {then}; code=$?; fi\n" if then else "") + "echo $code > code\n"
        same = self.patiently(lambda: self.sh(f"cd ~/{self.work}; if test -e code; then test \"$(cat code)\" = 0 && grep -qxF '{mark}' job.sh; else kill -0 $(cat pid 2>/dev/null) 2>/dev/null && cmp -s - job.sh; fi && echo yes || true", script.encode())).strip() == "yes"
        if not same:
            self.patiently(lambda: self.sh(f"cd ~/{self.work}; kill $(cat pid 2>/dev/null) 2>/dev/null && sleep 5; rm -f code log pid; cat > job.sh; (trap '' HUP; exec $(command -v setsid) sh job.sh > job.out 2>&1 < /dev/null &)", script.encode()))
        seen, tail = 0, []
        engine.BUSY.append(self)
        try:
            with open(logfile, "a", encoding="utf-8") as kept:
                while True:
                    # the state first and the log after it, so that nothing written in between is missed
                    got = self.patiently(lambda: self.sh(f"cd ~/{self.work}; if test -e code; then cat code; elif kill -0 $(cat pid 2>/dev/null || echo x) 2>/dev/null; then echo on; else sleep 2; cat code 2>/dev/null || echo gone; fi; tail -c +{seen + 1} log 2>/dev/null || true"))
                    state, _, new = got.partition("\n")
                    whole = new if state != "on" else new[:new.rfind("\n") + 1]
                    seen += len(whole.encode())
                    kept.write(whole)
                    kept.flush()
                    for line in whole.splitlines():
                        tail = (tail + [line])[-200:]
                        on_line(line)
                    if state != "on":
                        break
                    time.sleep(LOOK)
        except (KeyboardInterrupt, SystemExit):
            try:
                self.sh(f"kill -TERM $(cat ~/{self.work}/pid) 2>/dev/null; for i in $(seq 60); do test -e ~/{self.work}/code && break; sleep 1; done", timeout=90)
            except EngineError:
                pass
            raise
        finally:
            engine.BUSY.remove(self)
        if state == "0":
            return
        text = "\n".join(tail)
        if "out of memory" in text.lower():
            raise EngineError("out of GPU memory")
        reason = [line.strip() for line in tail if line.strip()] or self.sh(f"tail -n 3 ~/{self.work}/job.out 2>/dev/null || true").split("\n")[:-1]
        raise EngineError(f"{reason[-1][:300] if any(reason) else 'the training on ' + self.host + ' stopped'} (details in {logfile})")

    def push(self, folder, there):
        def send():
            with tempfile.TemporaryFile() as pack:
                with tarfile.open(fileobj=pack, mode="w") as tar:
                    tar.add(folder, arcname=".")
                pack.seek(0)
                self.sh(f"mkdir -p ~/{there} && tar xf - -C ~/{there}", pack.read(), 3600)
        self.patiently(send)

    def pull(self, there, folder):
        side = folder.with_name(folder.name + ".part")

        def fetch():
            shutil.rmtree(side, ignore_errors=True)
            side.mkdir()
            with subprocess.Popen(["ssh", *self.common, self.host, f"tar cf - -C ~/{there} ."], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL) as process:
                try:
                    with tarfile.open(fileobj=process.stdout, mode="r|") as tar:
                        for member in tar:      # only plain files, straight into our folder, whatever the other computer sends
                            if member.isfile() and re.fullmatch(r"(\./)?[\w.-]+", member.name):
                                with tar.extractfile(member) as source, open(side / Path(member.name).name, "wb") as target:
                                    shutil.copyfileobj(source, target)
                except tarfile.TarError:
                    raise Lost(f"The copy from {self.host} was cut off.") from None
                finally:
                    process.stdout.close()
            if process.returncode or not (side / "decider.json").exists():
                raise Lost(f"The copy from {self.host} was cut off.")
        self.patiently(fetch)
        shutil.rmtree(folder, ignore_errors=True)
        system.patiently(lambda: side.rename(folder))

    def tidy(self):
        """Remove this project's files over there. The installed training program stays for the next time."""
        try:
            self.sh(f"rm -rf ~/{self.work}")
        except EngineError:
            pass
