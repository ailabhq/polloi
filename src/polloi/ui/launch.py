import fcntl
import os
import signal
import socket
import sys
import webbrowser
from contextlib import closing
from pathlib import Path

import uvicorn

from polloi import config, runs, store
from polloi.engines import ENGINES
from polloi.ui import app
from polloi.words import plural

FOLDERS = ("seeds", "audiences", "logs")
MISSING = {"claude": "Claude runs will stop before any call"}
"""What a missing key means, for an engine that loads without it."""
REUSED = (
    "runs it starts use the keys of the shell that started it;"
    " to change keys, stop it and run polloi ui again"
)


def serve(home: Path, port: int, open_browser: bool) -> int:
    """Serve the UI for `home` on 127.0.0.1:`port` in the foreground until Ctrl-C, or point at
    the UI already serving `home`. Returns the exit code."""
    if not 1 <= port <= 65535:
        print("polloi: --port must be from 1 to 65535", file=sys.stderr)
        return 2
    try:
        config.load(home)
        store.migrate(home)
    except (config.ConfigError, store.StoreError) as e:
        print(f"polloi: {e}", file=sys.stderr)
        return 2
    for folder in (*FOLDERS, "locks"):
        (home / folder).mkdir(exist_ok=True)
    with open(home / "locks" / "ui.lock", "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            pid, _, held = lock.read().partition(" ")
            url = f"http://127.0.0.1:{held}/"
            print(f"already running at {url} (pid {pid})")
            print(REUSED)
            if open_browser:
                webbrowser.open(url)
            return 0
        lock.truncate(0)
        lock.write(f"{os.getpid()} {port}")
        lock.flush()
        listener = _listen(port)
        if listener is None:
            print(f"polloi: port {port} is in use; pass --port", file=sys.stderr)
            return 2
        url = f"http://127.0.0.1:{port}/"
        # The app has no startup or shutdown work. With lifespan on, a second Ctrl-C makes
        # uvicorn skip the lifespan shutdown, and the event loop cancels the waiting lifespan
        # task, which Starlette reports as a traceback.
        server = uvicorn.Server(
            uvicorn.Config(
                app.create(home, port),
                lifespan="off",
                log_level="warning",
                access_log=False,
                ws="none",
            )
        )
        # uvicorn takes Ctrl-C only once serving starts; before that a KeyboardInterrupt would
        # escape as a traceback, so its handler owns Ctrl-C from the URL line on.
        signal.signal(signal.SIGINT, server.handle_exit)
        print(_keys())
        print(f"polloi ui at {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        server.run(sockets=[listener])
    live = _live(home)
    if live:
        they = "it carries" if live == 1 else "they carry"
        print(f"\n{plural(live, 'run')} still running; {they} on. See polloi runs list")
    return 0


def _listen(port: int) -> socket.socket | None:
    """A socket listening on 127.0.0.1:`port`, or None when something else serves the port.
    SO_REUSEADDR lets a restart bind past the last server's closed connections, but on macOS it
    also binds past a server on 0.0.0.0, so a connection probes for one first."""
    with closing(socket.socket()) as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            return None
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
        sock.listen()
    except OSError:
        sock.close()
        return None
    return sock


def _keys() -> str:
    marks: list[str] = []
    for name, engine in ENGINES.items():
        if engine.key_env is None:
            continue
        if os.environ.get(engine.key_env):
            marks.append(f"{engine.key_env} ✓")
        else:
            why = f" ({MISSING[name]})" if name in MISSING else ""
            marks.append(f"{engine.key_env} ✗{why}")
    return "keys: " + "  ".join(marks)


def _live(home: Path) -> int:
    with closing(store.read_only(home)) as db:
        return sum(
            isinstance(runs.lock_holder(home, run.id), runs.Live)
            for run in runs.all_runs(db)
            if run.state != runs.RunState.DONE
        )
