"""Walks through every page like a person would, with stand-ins for the teacher and the training (demo.py), and keeps pictures.
    python tests/pages_check.py <webkit, firefox or chromium> <folder for the pictures>        needs: pip install playwright"""
import os, socket, subprocess, sys, tempfile, time, urllib.request      # noqa: E401
from pathlib import Path
from playwright.sync_api import sync_playwright

kind, out, home, root = sys.argv[1], Path(sys.argv[2]), Path(tempfile.mkdtemp()), Path(__file__).resolve().parent.parent
out.mkdir(parents=True, exist_ok=True)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
app = subprocess.Popen([sys.executable, "-m", "tests.demo", str(home), str(port)], cwd=root, env={**os.environ, "DEMO_SECONDS": ".04"}, stdout=subprocess.DEVNULL)
problems, n = [], 0
try:
    for _ in range(100):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/hello"); break
        except OSError: time.sleep(.1)
    with sync_playwright() as p:
        browser = getattr(p, kind).launch()
        for name, size, look in (("desk", (1280, 800), "light"), ("phone", (390, 844), "dark")):
            page = browser.new_context(viewport={"width": size[0], "height": size[1]}, color_scheme=look, has_touch=name == "phone").new_page()
            page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") else None); page.on("pageerror", lambda e: problems.append(str(e)))
            page.set_default_timeout(20000)

            def seen(words):
                global n
                page.get_by_text(words).first.wait_for(); page.wait_for_timeout(250); n += 1
                page.screenshot(path=str(out / f"{kind}-{name}-{n:02}.png"))
                wide = page.evaluate("document.documentElement.scrollWidth - innerWidth")
                if wide > 0: problems.append(f"{name}: '{words}' is {wide} pixels too wide")
            main = lambda: page.locator(".btn.main").click()
            page.goto(f"http://127.0.0.1:{port}/?key={(home / 'web-key').read_text()}")
            if name == "phone": seen("Your models"); page.get_by_text("Change computer or teacher").click()
            seen("Where should"); page.get_by_text("On another computer of mine").click(); main(); seen("Connect your other computer")
            page.locator("#password").press("Enter"); seen("Type its name or address."); page.locator(".back").click()       # Enter does what the button does
            seen("Where should"); main(); seen("Graphics card"); main(); seen("How much may it use"); main()
            seen("Who should teach"); main(); seen("One AI or two?"); main(); seen("What should it decide?")
            page.locator("textarea").fill("Sort messages from customers"); main()
            for i in range(3):
                seen(f"Question {i + 1} of 3")
                if i == 1: page.locator("#own").fill("In my own words")
                main()
            seen("Making your model"); page.get_by_text("right on examples").wait_for(timeout=90000); seen("right on examples")
            page.locator("#text").fill("my parcel is late"); main(); page.locator(".answer b").wait_for(); seen("delivery")
        browser.close()
finally:
    app.kill()
print(f"{n} pages;", "problems:" if problems else "no problems", *problems, sep="\n")
sys.exit(bool(problems))
