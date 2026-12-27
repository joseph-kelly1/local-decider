"""Teachers that run on somebody's own AI account: Claude, ChatGPT or Google.

Each one is the provider's official program, unmodified, with its own sign-in. This app never sees, reads or keeps a password
or a login token. It starts the sign-in, shows the link that the program prints, passes on the one-time code if there is one, and
later asks the program for answers without a window. The way of working follows T3 Code (https://github.com/pingdotgg/t3code, MIT)."""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import system
from .machine import memory_gb
from .teacher import MOST_AT_ONCE, LimitReached, SignedOut, TeacherError

ORDER = "Write only what is asked for, from the request alone. Don't use tools, files or the web, and don't ask questions."
ASK_TIMEOUT = 900
LIMIT = re.compile(r"(usage|rate|session|weekly|hourly|5-hour|daily|plan|quota)\W+(?:\w+\W+)?limit|hit your (?:\w+ )?limit|limit (?:was |is |has been )?(?:reached|exceeded)|quota (?:was |is |has been )?(?:reached|exceeded|exhausted)|too many requests|resource.?exhausted|\b429\b", re.I)
SIGNED_OUT = re.compile(r"not (?:logged|signed) in|please (?:run /login|sign in|log ?in)|login expired|sign.?in (?:is )?required|unauthori[sz]ed|\b401\b|authentication.?(?:error|failed)", re.I)
TERMINAL = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-9;?]*[ -/]*[@-~])")


# --- running a provider's program -------------------------------------------------------------------------------------------

def _environment(extra=None):
    """The person's own settings, minus keys that would quietly bill another account than the one they signed in with."""
    dropped = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "CLAUDECODE",
               "PSMODULEPATH"}       # from a newer PowerShell, it breaks the one that comes with Windows
    env = {k: v for k, v in os.environ.items() if k not in dropped and not k.startswith("CLAUDE_CODE_")}
    usual = [Path.home() / p for p in (".local/bin", ".claude/local", ".codex/bin")] + [Path(env.get("LOCALAPPDATA", ""), p) for p in ("Programs/OpenAI/Codex/bin", "agy/bin") if system.WINDOWS]
    env["PATH"] = os.pathsep.join([env.get("PATH", ""), *map(str, usual)])
    return {**env, **(extra or {})}


def _start(args, env=None, cwd=None, stderr=subprocess.PIPE):
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, encoding="utf-8", errors="replace",
                            env=_environment(env), cwd=cwd or tempfile.gettempdir(), **system.alone())


def _stop(process):
    for hard in (False, True):
        if process.poll() is not None:
            break
        system.end(process.pid, hard)
        try:
            process.wait(3)
        except subprocess.TimeoutExpired:
            pass
    try:
        process.stdin.close()
    except OSError:
        pass


def _run(args, feed="", timeout=30, cwd=None):
    """(exit code, output, errors) of a short command. No exit code: it didn't start or took too long."""
    try:
        process = _start(args, cwd=cwd)
    except OSError as error:
        return None, "", str(error)
    try:
        out, err = process.communicate(feed, timeout)
        return process.returncode, out, err
    except subprocess.TimeoutExpired:
        _stop(process)
        return None, "", f"no answer within {timeout} seconds"


def _links(text, hosts):
    """Web addresses in a program's output that really belong to the provider: nothing but a port may stand between its name and the page."""
    for found in re.findall(r"https://[!-~]+", TERMINAL.sub("", text)):      # plain characters only, so that a link leads where it seems to
        found = found.rstrip(".,;:!?)>]\"'")
        host = re.match(r"https://([\w.-]+)(?::\d+)?(?=[/?]|$)", found)
        if host and any(host[1] == h or host[1].endswith("." + h) for h in hosts):
            yield found


def has_browser():
    """Can a web browser open on this very computer? Not over SSH, and not on a server without a screen."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    return sys.platform in ("darwin", "win32") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.environ.get("WSL_DISTRO_NAME"))


# --- signing in -----------------------------------------------------------------------------------------------------------------

class SignIn:
    """One attempt to sign in, in the background. `state` always tells what to show:
    phase: starting, waiting, checking, done, failed or stopped
    url: the provider's page to open; code: what to type there; wants_code: that page shows a code to bring back here."""

    def __init__(self, provider, here=True):
        """here: the browser is on this computer, so the provider's page can send its answer straight back."""
        self.provider, self.here, self.process = provider, here, None
        self.state = {"phase": "starting", "url": None, "code": None, "wants_code": False, "message": ""}
        self.thread = threading.Thread(target=self._go, daemon=True)
        self.thread.start()

    def _go(self):
        try:
            self.provider.sign_in(self)
            self.show("checking")
            if not self.provider.status(fresh=True)["signed_in"]:
                raise TeacherError(f"{self.provider.name} says that nobody is signed in. Please try again.")
            self.show("done")
        except (TeacherError, OSError, ValueError, KeyError) as error:
            if self.state["phase"] != "stopped":
                self.show("failed", wants_code=False, message=str(error)[:300])
        finally:
            if self.process:
                _stop(self.process)

    def show(self, phase, **more):
        if self.state["phase"] != "stopped":
            self.state = {**self.state, "phase": phase, **more}

    def began(self, process):
        """The provider's program is there. The person may have stopped just before that."""
        self.process = process
        if self.state["phase"] == "stopped":
            _stop(process)
        return process

    def answer(self, code):
        """Hand the one-time code to the provider's program. It is not kept or logged."""
        code = code.strip()
        if not self.state["wants_code"] or not code or len(code) > 4096 or re.search(r"\s", code):
            raise ValueError("That doesn't look like the code. Copy the whole code from the provider's page.")
        self.process.stdin.write(code + "\n")
        self.process.stdin.flush()
        self.show("checking", wants_code=False)

    def stop(self):
        self.show("stopped")
        if self.process:
            _stop(self.process)

    def wait(self, process, seconds=600):
        """Until the program ends. The person may take their time on the provider's page."""
        try:
            return process.wait(seconds)
        except subprocess.TimeoutExpired:
            raise TeacherError("Nobody finished the sign-in within 10 minutes. Please try again.") from None


def _printed_link(sign_in, process, hosts, seconds=60):
    """The first address of the provider that its program prints."""
    found, lines = threading.Event(), []

    def read():
        with process.stdout as printed:
            for line in printed:
                lines.append(line)
                if any(True for _ in _links(line, hosts)):
                    found.set()
        found.set()
    threading.Thread(target=read, daemon=True).start()
    found.wait(seconds)
    link = next(_links("".join(lines), hosts), None)
    if not link:
        raise TeacherError(f"{sign_in.provider.name} didn't show a sign-in page. Please try again.")
    return link


# --- the providers -----------------------------------------------------------------------------------------------------------------

class Provider:
    """What the three have in common."""
    key = name = program = install = install_windows = about = note = ""
    hosts = ()

    def __init__(self):
        self._status, self._models = None, []

    def path(self):
        """Only a real program on Windows: a script there can't be handed every character safely."""
        return shutil.which(self.program + (".exe" if system.WINDOWS else ""), path=_environment()["PATH"])

    def status(self, fresh=False):
        """{"installed", "signed_in", "plan"}, remembered for a minute because asking takes a second or two."""
        if fresh or not self._status or time.time() - self._status[0] > 60:
            where = self.path()
            signed_in, plan = self.check(where) if where else (False, "")
            self._status = time.time(), {"installed": bool(where), "signed_in": signed_in, "plan": plan}
        return self._status[1]

    def models(self):
        """[{"id", "name", "about", "role"}]: role is "lead" or "helper" for the ones we suggest."""
        if not self._models:
            self._models = self.find_models()
        return self._models

    def suggested(self, role):
        found = self.models()
        return next((m["id"] for m in found if m.get("role") == role), found[0]["id"] if found else None)

    def add_program(self, log=lambda line: None):
        """Install the official program with the provider's own installer, for this user only."""
        code, out, err = _run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", f"$ErrorActionPreference = 'Stop'; $env:CODEX_NON_INTERACTIVE = '1'; irm {self.install_windows} | iex"]
                              if system.WINDOWS else ["bash", "-c", "set -o pipefail; " + self.install], timeout=900)
        for line in (out + err).splitlines()[-5:]:
            log("  " + TERMINAL.sub("", line)[:200])
        self._status = None
        if not self.path():
            raise TeacherError(f"Installing {self.name}'s program failed. See {self.name}'s website for how to install it.")

    def failed(self, text):
        """Turn a program's complaint into the right kind of error."""
        text = " ".join(TERMINAL.sub("", text).split())[-300:]
        kind = LimitReached if LIMIT.search(text) else SignedOut if SIGNED_OUT.search(text) else TeacherError
        return kind(f"{self.name}: {text or 'no answer'}")


def plain_names(schema):
    """The same schema with field names that Claude accepts (no spaces, at most 64 characters), and a function that puts the real names
    back into an answer. The app's own names say what belongs in a field, such as "3. bank account", so they stay readable."""
    kind = schema.get("type")
    if kind == "array":
        items, back = plain_names(schema["items"])
        return {**schema, "items": items}, lambda a: [back(x) for x in a] if isinstance(a, list) else a
    if kind != "object":
        return schema, lambda a: a
    names, parts, backs = {}, {}, {}
    for name, part in schema["properties"].items():
        plain = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)[:60] or "field"
        while plain in parts:
            plain = f"{plain[:56]}_{len(parts)}"
        names[name] = plain
        parts[plain], backs[plain] = plain_names(part)
    real = {plain: name for name, plain in names.items()}
    return ({**schema, "properties": parts, "required": [names[n] for n in schema.get("required", [])]},
            lambda a: {real.get(k, k): backs[k](v) if k in backs else v for k, v in a.items()} if isinstance(a, dict) else a)


class Claude(Provider):
    key, name, program = "claude", "Claude", "claude"
    about = "Uses your Claude plan through Anthropic's Claude Code program."
    install, install_windows = "curl -fsSL https://claude.ai/install.sh | bash", "https://claude.ai/install.ps1"
    hosts = ("claude.ai", "claude.com", "anthropic.com")
    note = "Anthropic's rules limit using answers to train AI models. Its help page allows small sorting models like these, but its newer usage policy asks for permission first. It's your account, so check that you're comfortable with that."

    def check(self, where):
        code, out, _ = _run([where, "auth", "status", "--json"])
        try:
            said = json.loads(out)
            return code == 0 and said["loggedIn"] is True, str(said.get("subscriptionType") or "")
        except (ValueError, KeyError, TypeError):
            return False, ""

    def find_models(self):
        return [{"id": "opus", "name": "Opus", "about": "Most capable. Uses up a plan fastest.", "role": "lead"},
                {"id": "sonnet", "name": "Sonnet", "about": "Good balance of quality and use.", "role": "helper"},
                {"id": "haiku", "name": "Haiku", "about": "Fastest and lightest. Less careful."}]

    def sign_in(self, attempt):
        with tempfile.TemporaryDirectory(prefix="local-decider-") as folder:
            # stands in for the web browser: it notes down the page that the program wants to open, and our own page shows it
            # (On Windows it opens the page by itself.)
            link, helper = Path(folder, "link"), Path(folder, "browser")
            if not system.WINDOWS:
                helper.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {shlex.quote(str(link))}.part && mv {shlex.quote(str(link))}.part {shlex.quote(str(link))}\n")
                helper.chmod(0o700)
            process = attempt.began(_start([self.path(), "auth", "login", "--claudeai"], {} if system.WINDOWS else {"BROWSER": str(helper)}, folder, subprocess.STDOUT))
            printed, opened = _printed_link(attempt, process, self.hosts), None
            for _ in range(20 if attempt.here and not system.WINDOWS else 0):
                opened = opened or next(_links(link.read_text() if link.exists() else "", self.hosts), None)
                if opened:
                    break
                time.sleep(.1)
            straight_back = bool(opened) and "redirect_uri=http%3A%2F%2Flocalhost" in opened
            attempt.show("waiting", url=opened or printed, wants_code=not straight_back)
            if attempt.wait(process):
                raise TeacherError("The sign-in wasn't accepted. Please try again.")

    def sign_out(self):
        _run([self.path(), "auth", "logout"])

    def ask(self, model, prompt, schema):
        schema, real_names = plain_names(schema)
        with tempfile.TemporaryDirectory(prefix="local-decider-") as folder:
            code, out, err = _run([self.path(), "-p", "--output-format", "json", "--json-schema", json.dumps(schema), "--model", model, "--tools", "", "--system-prompt", ORDER,
                                   "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence", "--permission-mode", "dontAsk"], prompt, ASK_TIMEOUT, folder)
        try:
            said = json.loads(out)
        except ValueError:
            raise self.failed(err or out) from None
        if code or said.get("is_error") or not isinstance(said.get("structured_output"), dict):
            raise self.failed(str(said.get("result") or said.get("errors") or err))
        return real_names(said["structured_output"]), (said.get("usage") or {}).get("output_tokens", 0)


class ChatGPT(Provider):
    key, name, program = "chatgpt", "ChatGPT", "codex"
    about = "Uses your ChatGPT plan through OpenAI's Codex program."
    install, install_windows = "curl -fsSL https://chatgpt.com/codex/install.sh | CODEX_NON_INTERACTIVE=1 sh", "https://chatgpt.com/codex/install.ps1"
    hosts = ("openai.com", "chatgpt.com")
    note = "OpenAI's rules for personal plans don't allow training models that compete with OpenAI, and don't mention small sorting models like these. It's your account, so check that you're comfortable with that."
    OFF = ("shell_tool", "unified_exec", "apps", "plugins", "hooks", "image_generation", "view_image", "browser_use", "computer_use", "goals", "multi_agent")

    def check(self, where):
        try:
            with _Codex(where) as codex:
                account = codex.ask("account/read", {"refreshToken": False}).get("account")
            return bool(account), str((account or {}).get("planType") or "")
        except (TeacherError, OSError):
            return False, ""

    def find_models(self):
        with _Codex(self.path()) as codex:
            found = [m for m in codex.ask("model/list", {}).get("data", []) if not m.get("hidden")]
        small = next((m for m in found if re.search(r"mini|nano|small|fast", m["id"], re.I)), None)
        return [{"id": m["model"], "name": m["displayName"], "about": m["description"], "role": "lead" if m.get("isDefault") else "helper" if m is small else None} for m in found]

    def sign_in(self, attempt):
        with _Codex(self.path()) as codex:
            attempt.began(codex.process)
            told = codex.ask("account/login/start", {"type": "chatgpt" if attempt.here else "chatgptDeviceCode"})
            link = next(_links(told.get("authUrl") or told.get("verificationUrl") or "", self.hosts), None)
            if not link:
                raise TeacherError("ChatGPT didn't show a sign-in page. Please try again.")
            attempt.show("waiting", url=link, code=told.get("userCode"))
            done = codex.hear("account/login/completed", 600)
            if not done.get("success"):
                raise TeacherError("ChatGPT didn't accept the sign-in. Please try again." + (" If you use a code, first allow device codes in ChatGPT's security settings." if told.get("userCode") else ""))

    def sign_out(self):
        with _Codex(self.path()) as codex:
            codex.ask("account/logout", None)

    def ask(self, model, prompt, schema):
        with tempfile.TemporaryDirectory(prefix="local-decider-") as folder:
            rules, answer = Path(folder, "schema.json"), Path(folder, "answer.json")
            rules.write_text(json.dumps(strict(schema)))
            off = [x for f in self.OFF for x in ("--disable", f)]
            code, out, err = _run([self.path(), "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "-s", "read-only", "--web-search", "disabled", *off,
                                   "--model", model, "--config", 'model_reasoning_effort="low"', "--output-schema", str(rules), "--output-last-message", str(answer), "--json", "-"], f"{ORDER}\n\n{prompt}", ASK_TIMEOUT, folder)
            if code or not answer.exists():
                raise self.failed(" ".join(re.findall(r'"message":\s*"((?:[^"\\]|\\.)*)"', out)) or err)
            used = re.findall(r'"output_tokens":\s*(\d+)', out)
            return json.loads(answer.read_text(encoding="utf-8")), int(used[-1]) if used else 0


class Google(Provider):
    key, name, program = "google", "Google", "agy"
    about = "Uses your Google AI plan through Google's Antigravity program."
    install, install_windows = "curl -fsSL https://antigravity.google/cli/install.sh | bash", "https://antigravity.google/cli/install.ps1"
    hosts = ("accounts.google.com",)
    note = "Google's rules don't allow using its answers to develop AI models, and Google may use what is sent to improve its products. It's your account, so check that you're comfortable with that."

    def check(self, where):
        return _run([where, "login", "--status"])[0] == 0, ""

    def find_models(self):
        code, out, err = _run([self.path(), "models"], timeout=60)
        if code != 0:
            raise self.failed(err or out)
        names = [m[1] for line in TERMINAL.sub("", out).splitlines() if (m := re.match(r"\s*[-*•]?\s*([a-z][\w.-]*\d[\w.-]*)\b", line))]
        helper = next((n for n in names if "flash" in n), None)
        lead = next((n for n in names if "pro" in n), None)
        return [{"id": n, "name": n, "about": "", "role": "lead" if n == lead else "helper" if n == helper else None} for n in dict.fromkeys(names)]

    def sign_in(self, attempt):
        process = attempt.began(_start([self.path(), "login", "--no-browser"], stderr=subprocess.STDOUT))
        attempt.show("waiting", url=_printed_link(attempt, process, self.hosts), wants_code=True)
        if attempt.wait(process):
            raise TeacherError("Google didn't accept the code. Please try again.")

    def sign_out(self):
        _run([self.path(), "logout"])

    def ask(self, model, prompt, schema):
        if system.WINDOWS and len(prompt) + len(json.dumps(schema)) > 30000:
            raise TeacherError("This request is too long for Google's program on Windows. Please use another teacher.")
        with tempfile.TemporaryDirectory(prefix="local-decider-") as folder:
            code, out, err = _run([self.path(), "--output-format", "json", "--json-schema", json.dumps(schema), "--model", model, "--mode", "plan", "--sandbox", "--disable-slash-commands",
                                   "--print", f"{ORDER}\n\n{prompt}"], timeout=ASK_TIMEOUT, cwd=folder)
        try:
            said = json.loads(out)
        except ValueError:
            raise self.failed(err or out) from None
        if code or not isinstance(said.get("structured_output"), dict):
            raise self.failed(str(said.get("error") or said.get("response") or err))
        return said["structured_output"], (said.get("usage") or {}).get("output_tokens", 0)


class _Codex:
    """A short conversation with `codex app-server`: one JSON message per line."""

    def __init__(self, where):
        self.process, self.heard, self.news, self.last = _start([where, "app-server"], stderr=subprocess.DEVNULL), {}, threading.Condition(), 0
        threading.Thread(target=self._read, daemon=True).start()

    def __enter__(self):
        try:
            self.ask("initialize", {"clientInfo": {"name": "local-decider", "title": "Local Decider", "version": "1"}})
            self._send({"method": "initialized"})
        except BaseException:
            _stop(self.process)
            raise
        return self

    def __exit__(self, *_):
        _stop(self.process)

    def _send(self, message):
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except OSError:
            raise TeacherError("ChatGPT's program stopped. Please try again.") from None

    def _read(self):
        for line in self._lines():
            try:
                message = json.loads(line)
            except ValueError:
                continue
            with self.news:
                if "method" not in message:
                    self.heard["answer", message.get("id")] = message
                elif "id" not in message:
                    self.heard["news", message["method"]] = message.get("params") or {}
                self.news.notify_all()
        with self.news:
            self.heard["end"] = True
            self.news.notify_all()

    def _lines(self):
        with self.process.stdout as lines:
            yield from lines

    def _wait(self, key, seconds):
        with self.news:
            self.news.wait_for(lambda: key in self.heard or "end" in self.heard, seconds)
            if key not in self.heard:
                raise TeacherError("ChatGPT's program didn't answer. Please try again.")
            return self.heard.pop(key)

    def ask(self, method, params, seconds=40):
        self.last += 1
        self._send({"id": self.last, "method": method, **({} if params is None else {"params": params})})
        got = self._wait(("answer", self.last), seconds)
        if "error" in got:
            raise TeacherError(f"ChatGPT: {str(got['error'].get('message'))[:200]}")
        return got.get("result") or {}

    def hear(self, method, seconds):
        return self._wait(("news", method), seconds)


def strict(schema):
    """The form of a schema that OpenAI accepts: closed objects, and no limits on the length of a text."""
    if isinstance(schema, list):
        return [strict(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: ({n: strict(s) for n, s in v.items()} if k == "properties" else strict(v)) for k, v in schema.items() if k not in ("maxLength", "minLength")}
    return {**out, "additionalProperties": False} if schema.get("type") == "object" else out


PROVIDERS = {p.key: p for p in (Claude(), ChatGPT(), Google())}


# --- as a teacher ------------------------------------------------------------------------------------------------------------------

class Account:
    """Answers requests the way the Ollama teacher does. Nothing of it runs on this computer's graphics card."""
    is_local = False

    def __init__(self, name):
        key, _, model = name.partition(":")
        self.provider, self.tokens, self.at_once = PROVIDERS[key], 0, MOST_AT_ONCE if memory_gb() >= 16 else 4      # each request starts the program anew, which takes a few seconds and some memory
        status = self.provider.status()
        if not status["signed_in"]:
            raise SystemExit(f"{self.provider.name} isn't connected. Connect it with: local-decider connect {key}")
        self.id = model or self.provider.suggested("lead")
        if not self.id:
            raise SystemExit(f"{self.provider.name} lists no models for this account.")
        self.model = f"{key}:{self.id}"

    def ask(self, prompt, schema, seed=0, temperature=0.5):
        """The programs have no setting for chance, so a number in the request keeps repeated requests from being the same."""
        got, used = self.provider.ask(self.id, f"{prompt}\n\n(Request {seed}.)", schema)
        self.tokens += used
        return got


def is_account(name):
    return bool(name) and name.partition(":")[0] in PROVIDERS
