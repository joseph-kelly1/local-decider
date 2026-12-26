"""Checks training on another computer against a throw-away Docker container with a password login. Not part of the ordinary tests:
it needs Docker, downloads about 1.5 GB into the container and takes some minutes.    python -m tests.ssh_check [keep]
"gpu <Docker network> <host:port of an Ollama on it> <sentence> [a project to take the plan from]" makes a whole model there with the graphics cards and that Ollama (about 25 minutes, 15 GB).
"docker <Docker network>" only checks that an Ollama in a Docker container over there is found (it gets this computer's Docker).
"here" instead uses this very computer over SSH; only for a machine that nobody uses."""
import getpass, json, os, subprocess, sys, tempfile, threading, time      # noqa: E401
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="ld-ssh-")
os.environ["LOCAL_DECIDER_HOME"] = HOME
from local_decider import engine, machine, remote, store          # noqa: E402

NAME, PORT, WORD = "local-decider-ssh-check", "2299", "correct horse"
sh = lambda *a, **k: subprocess.run(a, check=True, capture_output=True, text=True, **k).stdout
began = time.time()
say = lambda *a: print(f"{time.time() - began:5.0f}s", *a, flush=True)
Q = {"q": {"ask": "What is it about?", "options": {"billing": "money", "delivery": "parcels", "returns": None}}}
TEXTS = [("I was charged twice.", "billing"), ("Where is my parcel?", "delivery"), ("I want to send these back.", "returns")]
ROWS = [{"text": t, "questions": {"q": {**Q["q"], "answer": a}}} for t, a in TEXTS * 8]


def refused(work, kind, words):
    try:
        work()
    except kind as error:
        assert words in str(error), error
        return
    raise AssertionError(f"should have been refused: {words}")


def container(more=(), also=""):
    """A computer with a password login that has never seen us."""
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    subprocess.run(["ssh-keygen", "-R", f"[127.0.0.1]:{PORT}"], capture_output=True)       # the container of an earlier check
    sh("docker", "run", "-d", "--name", NAME, "--cpus", "8", *more, "-p", f"127.0.0.1:{PORT}:22", "python:3.12-slim-bookworm", "sh", "-c",
       "apt-get update -qq && apt-get install -qq -y openssh-server socat curl procps >/dev/null && useradd -m -s /bin/bash sam && echo 'sam:" + WORD + "' | chpasswd && mkdir -p /run/sshd && " + also + "exec /usr/sbin/sshd -D")
    there = remote.Remote(f"sam@127.0.0.1:{PORT}", "try")
    there.common += ["-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR"]
    for _ in range(90):
        try:
            there.sh("true")
        except remote.NeedsPassword:
            break
        except remote.Lost:
            time.sleep(1)
    say("asks for a password")
    refused(lambda: there.let_in("wrong"), remote.NeedsPassword, "weren't accepted")
    there.let_in(WORD)
    there.let_in(WORD)      # twice must not add the key twice
    assert there.sh("grep -c local-decider ~/.ssh/authorized_keys").strip() == "1"
    assert not any(WORD.encode() in p.read_bytes() for p in Path(HOME).rglob("*") if p.is_file()), "the password was written down"
    return there


def this_one():
    """The computer that runs the check, reached over SSH like any other. For GitHub's Macs: it adds a login key."""
    keys = Path.home() / ".ssh/authorized_keys"
    keys.parent.mkdir(mode=0o700, exist_ok=True)
    with open(keys, "a") as f:
        f.write("\n" + remote.key().with_name("login-key.pub").read_text())
    keys.chmod(0o600)
    return remote.Remote(f"{getpass.getuser()}@127.0.0.1:{PORT}", "try")


def whole(network, ollama, sentence, like=None):
    """A stranger's computer with a graphics card and Ollama: everything happens there, reached through the tunnel."""
    from local_decider import run
    begin = remote.Remote.__init__

    def init(self, *a, **k):
        begin(self, *a, **k)
        self.common += ["-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR"]
    remote.Remote.__init__ = init
    there = container(["--gpus", "all", "--network", network], f"(socat TCP-LISTEN:11434,bind=127.0.0.1,fork,reuseaddr TCP:{ollama} &) && ")
    judged = machine.judge(there.look())
    say("let in; it says:", judged["title"], judged["text"], [r["text"] for r in judged["rows"]])
    folder = run.start(sentence, no_search=True, always_train=True, teacher="gemma4:26b-a4b", remote=there.host + ":" + PORT, ollama_there=True)
    if like:
        task = next(p for p in (Path(like, "task.v0.json"), Path(like, "task.json")) if p.exists())
        store.write_json(folder / "task.json", store.read_json(task))
        store.write_json(folder / "run.json", {**store.read_json(folder / "run.json"), "options_change": False, "done": {"plan": {"seconds": 0}}})
    card = run.Run(folder, restore=False).go()
    say("made there:", {k: card[k] for k in ("model", "verdict", "minutes")}, {k: round(m["accuracy"], 3) for k, m in card["exam"].items()})
    say("left behind there:", there.sh(f"ls ~/{remote.HOME} ~/{remote.HOME}/work; du -sh ~/{remote.HOME}"))
    say("the project is in", folder)


def in_docker(network):
    """Another computer whose Ollama runs in a Docker container without a published port."""
    from local_decider.teacher import _call
    sock = "/var/run/docker.sock"
    there = container(["--network", network, "-v", f"{sock}:{sock}", "-v", f"{sh('which', 'docker').strip()}:/usr/local/bin/docker:ro"], f"groupadd -g {os.stat(sock).st_gid} dock; usermod -aG dock sam && ")
    say("Ollama found there at", there.ollama())
    url = there.tunnel()
    say("through the tunnel:", [m["name"] for m in _call(url, "/api/tags", timeout=20)["models"]][:3])
    there.hang_up()


def main():
    if "docker" in sys.argv:
        return in_docker(sys.argv[sys.argv.index("docker") + 1])
    if "gpu" in sys.argv:
        return whole(*sys.argv[sys.argv.index("gpu") + 1:][:4])
    here = "here" in sys.argv
    there = this_one() if here else container()
    judged = machine.judge(there.look())
    say("let in; it says:", judged["title"], [r["text"] for r in judged["rows"]])
    there.setup(say)
    say("installed")
    assert there.installed()
    d = Path(HOME)
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    steps, log = [], d / "engine.log"
    # the connection drops while it trains, and the first run here is stopped and started again
    def drop():
        while len(steps) < 2:
            time.sleep(.2)
        there.sh("true")
        sh("docker", "network", "disconnect", "bridge", NAME)
        say("cable pulled at step", steps[-1])
        time.sleep(25)
        sh("docker", "network", "connect", "bridge", NAME)
        say("cable back")
    if not here:
        threading.Thread(target=drop, daemon=True).start()
    there.train(d / "rows.jsonl", d / "model", None, 0, "base", 3, 1, log, say, lambda n, of: steps.append((n, of)))
    assert steps[-1][0] == steps[-1][1] and [s[0] for s in steps] == sorted({s[0] for s in steps}), steps
    say("trained and copied back", sorted(p.name for p in (d / "model").iterdir()))

    class Pause(KeyboardInterrupt):
        pass
    seen = []

    def stop(n, of):
        seen.append(n)
        if n == 3 and len(seen) == 3:
            raise Pause
    try:
        there.train(d / "rows.jsonl", d / "again", None, 0, "base", 3, 2, log, say, stop)
    except Pause:
        say("paused; still running there:", there.sh("pgrep -fc 'engine_worker.py trai[n]' || true").strip())
    there.train(d / "rows.jsonl", d / "again", None, 0, "base", 3, 2, log, say, stop)
    assert "continuing at step" in log.read_text() and seen[3] > 3, seen
    say("carried on at step", seen[3])
    there.score(d / "model", [(d / "rows.jsonl", d / "scores.json")], None, log)
    right = [max(r["q"], key=r["q"].get) == x["questions"]["q"]["answer"] for r, x in zip(store.read_json(d / "scores.json")["rows"], ROWS)]
    say(f"scored there: {sum(right)} of {len(right)} right")
    assert sum(right) > 20
    held = [(d / "rows.jsonl", d / "untrained.json", d / "own.json")]
    there.train(d / "rows.jsonl", d / "turns", None, 0, "base", 3, 1, log, say, held=held)
    assert all(len(store.read_json(x)["rows"]) == len(ROWS) for x in held[0][1:]) and any((d / "turns").iterdir())
    say("trained in turns there, and its answers came back")
    there.tidy()
    assert there.sh(f"ls ~/{remote.HOME}/work").strip() == ""
    there.forget()
    there.hang_up()
    refused(lambda: remote.Remote(there.host + (f":{there.port}" if there.port else "")).sh("true"), engine.EngineError, "")
    say("tidied up and the key removed. All good")


try:
    main()
finally:
    if not {"keep", "here"} & set(sys.argv):
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
        if "gpu" not in sys.argv:       # its model is worth measuring
            subprocess.run(["rm", "-rf", HOME])
