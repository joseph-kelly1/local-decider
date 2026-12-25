"""Everything that works differently on Linux, macOS and Windows: locks, replacing files, and starting and ending other programs."""
import os
import signal
import subprocess
import sys
import threading
import time

WINDOWS = sys.platform == "win32"
if WINDOWS:
    import msvcrt
else:
    import fcntl


def lock(file, wait=False):
    """Take an open file for this process alone. False: another process has it. It is given back when the file is closed or the process ends."""
    while True:
        try:
            if WINDOWS:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(file, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            return True
        except OSError:
            if not wait:
                return False
            time.sleep(.5)


def patiently(work):
    """Windows refuses to replace or open a file at the moment that somebody else has it open, such as the page that shows the progress."""
    for _ in range(100 if WINDOWS else 0):
        try:
            return work()
        except PermissionError:
            time.sleep(.03)
    return work()


def utf8():
    """For starting Python programs: Windows would otherwise use an old alphabet for what they print."""
    return {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8:replace"}


def alone():
    """How to start a program that goes on when this one, or its terminal window, is closed."""
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def interrupt(pid):
    """The same as Ctrl+C for a program started with alone(), and for what it started. Windows can't do that; see stop_when."""
    if not WINDOWS:
        try:
            os.killpg(pid, signal.SIGINT)
        except OSError:
            pass


def end(pid, hard=True):
    """End a program started with alone(), together with what it started."""
    try:
        if WINDOWS:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        else:
            os.killpg(pid, signal.SIGKILL if hard else signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass


def stop_when(asked, busy):
    """On Windows a background program looks for itself whether it should stop. It then gets Ctrl+C, and if it is stuck in a
    request it simply ends: everything is saved after every step. `busy()`: it is saving something, so give it more time."""
    def watch():
        while not asked():
            time.sleep(.3)
        signal.raise_signal(signal.SIGINT)
        until = time.time() + 5
        while time.time() < until or busy():
            time.sleep(.3)
        end(os.getpid())
    if WINDOWS:
        threading.Thread(target=watch, daemon=True).start()
