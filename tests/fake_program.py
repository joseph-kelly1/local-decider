#!/usr/bin/env python3
"""Stands in for claude, codex and agy in the tests: same commands and same shape of answers, without an account. Its name decides
which one it is. A file called "in" next to it means signed in; "limit" means that the plan is used up."""
import json, os, re, sys
from pathlib import Path
name, args, here = Path(sys.argv[0]).stem, sys.argv[1:], Path(sys.argv[0]).parent
signed_in, limit = here / f"{name}.in", here / f"{name}.limit"


def say(*x):
    print(*x, flush=True)


def value(schema):
    """The first thing that fits a schema."""
    if "enum" in schema: return schema["enum"][0]
    kind = schema["type"]
    if kind == "object": return {k: value(v) for k, v in schema["properties"].items()}
    if kind == "array": return [value(schema["items"]) for _ in range(schema.get("minItems", 1))]
    return {"string": "some text", "integer": 1, "number": 1.0, "boolean": True}[kind]


def proper(schema):
    """Claude refuses field names with spaces."""
    good = all(re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", k) and proper(v) for k, v in schema.get("properties", {}).items())
    return good and ("items" not in schema or proper(schema["items"]))


def option(flag): return args[args.index(flag) + 1]


with open(here / "calls.jsonl", "a") as f: f.write(json.dumps({"program": name, "args": args, "keys": [k for k in os.environ if k.endswith("_API_KEY")]}) + "\n")
if name == "claude":
    if args[:2] == ["auth", "status"]: say(json.dumps({"loggedIn": signed_in.exists(), "subscriptionType": "max" if signed_in.exists() else None})); sys.exit(not signed_in.exists())
    if args[:2] == ["auth", "logout"]: signed_in.unlink(); sys.exit()
    if args[:2] == ["auth", "login"]:
        if "BROWSER" in os.environ: os.system(f"\"$BROWSER\" 'https://claude.com/cai/oauth/authorize?code=true&redirect_uri=http%3A%2F%2Flocalhost%3A1%2Fcallback'")
        say("If the browser didn't open, visit:\nhttps://claude.ai/oauth/authorize?abc")
        if (here / "approve").exists() or sys.stdin.readline().strip() == "good": signed_in.touch(); sys.exit()
        sys.exit(1)
    prompt = sys.stdin.read()
    if limit.exists(): say(json.dumps({"is_error": True, "result": "You've hit your session limit · resets 3pm"})); sys.exit(1)
    if not proper(json.loads(option("--json-schema"))): say(json.dumps({"is_error": True, "result": "API Error: 400 Property keys should match pattern"})); sys.exit(1)
    say(json.dumps({"type": "result", "is_error": False, "structured_output": value(json.loads(option("--json-schema"))), "usage": {"output_tokens": 7}}))
elif name == "codex" and args[0] == "app-server":
    for line in sys.stdin:
        m = json.loads(line); how = m.get("method")
        if "id" not in m: continue
        if how == "account/login/start":
            say(json.dumps({"id": m["id"], "result": {"type": m["params"]["type"], "loginId": "1", **({"authUrl": "https://auth.openai.com/x"} if m["params"]["type"] == "chatgpt" else {"verificationUrl": "https://auth.openai.com/codex/device", "userCode": "AB-12"})}}))
            signed_in.touch(); say(json.dumps({"method": "account/login/completed", "params": {"loginId": "1", "success": True}})); continue
        if how == "account/logout": signed_in.unlink()
        say(json.dumps({"id": m["id"], "result": {"account/read": {"account": {"type": "chatgpt", "planType": "plus"} if signed_in.exists() else None},
                        "model/list": {"data": [{"id": "big", "model": "big", "displayName": "Big", "description": "Best", "hidden": False, "isDefault": True}, {"id": "big-mini", "model": "big-mini", "displayName": "Mini", "description": "Quick", "hidden": False, "isDefault": False}]}}.get(how, {})}))
elif name == "codex":
    sys.stdin.read(); schema = json.loads(Path(option("--output-schema")).read_text())
    if limit.exists(): say(json.dumps({"type": "error", "message": "You've hit your usage limit. Try again later."})); sys.exit(1)
    assert schema["additionalProperties"] is False and "maxLength" not in json.dumps(schema)
    Path(option("--output-last-message")).write_text(json.dumps(value(schema))); say(json.dumps({"type": "turn.completed", "usage": {"output_tokens": 7}}))
elif name == "agy":
    if args == ["login", "--status"]: sys.exit(not signed_in.exists())
    if args == ["logout"]: signed_in.unlink(); sys.exit()
    if args == ["models"] and (here / "offline").exists(): sys.stderr.write("network is unreachable\n"); sys.exit(1)
    if args == ["models"]: say("Available models:\n  gemini-9-pro\n  gemini-9-flash"); sys.exit()
    if args[0] == "login":
        say("Open this URL:\n\n  https://accounts.google.com/o/oauth2/auth?x=1\n\nPaste the authorization code:")
        if sys.stdin.readline().strip() == "good": signed_in.touch(); sys.exit()
        sys.exit(1)
    if limit.exists(): sys.stderr.write("RESOURCE_EXHAUSTED: quota exceeded\n"); sys.exit(1)
    say(json.dumps({"structured_output": value(json.loads(option("--json-schema")))}))
