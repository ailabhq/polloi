import os
import re
import secrets
import sqlite3
import sys
import threading
from collections.abc import Sequence
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx2
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import PlainTextResponse, RedirectResponse, Response
from starlette.routing import BaseRoute, Mount, Route
from starlette.staticfiles import PathLike, StaticFiles
from starlette.templating import Jinja2Templates
from starlette.types import ASGIApp, Receive, Scope, Send

from polloi import (
    budget,
    config,
    followup,
    followup_turns,
    forecast,
    next_step,
    panels,
    runs,
    store,
)
from polloi.budget import money
from polloi.cli import MARKS, unfinished_run
from polloi.create import PollInput, Refused, poll, simulation
from polloi.panels import draw, spreads
from polloi.panels.cards import Attr, ExpertsSource, Panel
from polloi.panels.draw import DrawRefusal
from polloi.refusal import Refusal
from polloi.ui import files, forms, report, start, vega
from polloi.ui.guard import READS, Guard
from polloi.words import ago

HERE = Path(__file__).parent
RESTART = "polloi was updated since this UI started; restart polloi ui"
CARDS = 100
"""Personas per page of a Panel's cards table."""
CHECK = "manifold"
"""The key of what Check Manifold said, which /forecasts shows as it shows what resolving a run
said, by run id."""


class Revalidated(StaticFiles):
    """Static files the browser asks about on every load, so a pull that changes app.js or
    app.css shows on the next page, not after the browser's guess at how long they stay fresh."""

    def file_response(
        self, full_path: PathLike, stat_result: os.stat_result, scope: Scope, status_code: int = 200
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["cache-control"] = "no-cache"
        return response


def create(home: Path, port: int, transport: httpx2.AsyncBaseTransport | None = None) -> ASGIApp:
    """The UI for `home`, served at 127.0.0.1:`port`. Pages read `home` afresh on every request,
    so they show what the CLI and other runs wrote since. `transport` carries its calls to
    Manifold, which tests replace and everything else leaves as the network."""
    shipped = frozenset(f.name for f in store.MIGRATIONS.iterdir())

    def updated() -> bool:
        """A run started by a newer polloi, such as after a pull into an editable install, may have
        migrated the store past what this server's code reads."""
        with closing(store.read_only(home)) as db:
            return bool(store.unknown_migrations(db, shipped))

    def banners(_request: Request) -> dict[str, Any]:
        try:
            config.load(home)
            config_error = None
        except config.ConfigError as e:
            config_error = str(e)
        with closing(store.read_only(home)) as db:
            overdue = _overdue(db, date.today())
        return {
            "config_error": config_error,
            "restart": RESTART if updated() else None,
            "overdue_forecasts": overdue,
        }

    templates = Jinja2Templates(HERE / "templates", context_processors=[banners])
    templates.env.filters["money"] = money
    templates.env.filters["ago"] = ago
    templates.env.filters["batch"] = start.batch_line
    templates.env.filters["phase"] = start.PHASES.__getitem__
    templates.env.filters["mark"] = _mark
    templates.env.filters["pct"] = forecast._pct
    templates.env.filters["allowance"] = start.named
    starter = start.Starter(home)
    made: dict[str, forms.Made] = {}
    """The runs this polloi ui planned from a form, by id."""
    reopened: dict[str, forms.Made] = {}
    """The forms Discard and edit reopened, by the run it discarded, so a reload of the form
    it lands on shows the same values."""
    outcomes: dict[str, tuple[forecast.Line, ...]] = {}
    """What recording an outcome through each run said, which the page it lands on shows."""
    unsent: dict[str, str] = {}
    """The last message this polloi ui sent each Follow-up, which goes back in the box when the
    turn stops before storing it."""
    begun: dict[tuple[str, int, int | None, str], str] = {}
    """Where each first-message form's one Send went, by the run, Persona, Replicate and token of
    the form, so a second POST of that form lands there instead of making another Follow-up,
    and a token posted for anyone else does not."""
    beginning = threading.Lock()

    def following(request: Request, run_id: str) -> start.Starting | None:
        """The child a Start left starting, which the page follows until it takes the run or
        ends; a pid in the URL that is not that child's follows nothing."""
        try:
            pid = int(request.query_params["starting"])
        except (KeyError, ValueError):
            return None
        return starter.attempt(run_id, pid)

    def followed(
        request: Request, run: runs.Run, watch: runs.Progress, failed: start.DidNotStart | None
    ) -> tuple[start.Starting | None, start.DidNotStart | None]:
        """The child a Start or Send left still starting, and how the one followed ended when
        it ended without starting."""
        follow = following(request, run.id)
        if follow and not watch.alive:
            if follow.still_starting(run):
                return follow, failed
            if failed is None and isinstance(ended := follow.ended(home), start.DidNotStart):
                return None, ended
        return None, failed

    async def run_list(request: Request) -> Response:
        with closing(store.read_only(home)) as db:
            costs = runs.costs(db)
            rows = [
                (run, costs.get(run.id, 0.0), _live(db, home, run)) for run in runs.all_runs(db)
            ]
        return templates.TemplateResponse(request, "runs.html", {"rows": rows})

    def shown(
        request: Request,
        run_id: str,
        notice: str | None = None,
        failed: start.DidNotStart | None = None,
        refused: forms.Resolving | None = None,
    ) -> Response:
        """The run's page; its Start panel counts tokens with asyncio.run, so this runs off the
        event loop."""
        with closing(store.read_only(home)) as db:
            try:
                run = runs.load(db, run_id)
            except KeyError:
                return PlainTextResponse(f"no run {run_id}", 404)
            if run.kind == followup_turns.KIND:
                return talk(request, db, run, notice, failed)
            step = next_step.of(db, home, run)
            page = report.page(db, home, run, step)
            resolving = refused or forms.resolving(db, run.id)
            watch = runs.progress(db, home, run)
            offer = start.offer(step)
        starting, failed = followed(request, run, watch, failed)
        if starting:
            offer = None
        panel = None
        if offer:
            try:
                cfg = config.load(home)
            except config.ConfigError:
                cfg = None
            if cfg:
                with closing(store.connect(home)) as db:
                    panel = start.panel(db, cfg, home, run, offer)
        return templates.TemplateResponse(
            request,
            "run.html",
            {
                "page": page,
                "vega": vega.spec,
                "watch": watch,
                "starting": starting,
                "panel": panel,
                "notice": notice,
                "failed": failed,
                "made": made.get(run.id),
                "audiences": forms.AUDIENCES,
                "drafted": _drafted(home, page.body),
                "resolving": resolving,
                "lines": outcomes.get(request.query_params.get("resolved", "")),
                "today": date.today(),
            },
            status_code=400 if refused else 200,
        )

    def talk(
        request: Request,
        db: sqlite3.Connection,
        run: runs.Run,
        notice: str | None = None,
        failed: start.DidNotStart | None = None,
        typed: str | None = None,
        refusals: Sequence[Refusal] = (),
    ) -> Response:
        """A Follow-up's page. `typed` is a message refused before it was sent."""
        step = next_step.of(db, home, run)
        page = report.page(db, home, run, step)
        conversation = page.body
        assert isinstance(conversation, report.Conversation)
        watch = runs.progress(db, home, run)
        starting, failed = followed(request, run, watch, failed)
        try:
            cfg = config.load(home)
        except config.ConfigError:
            cfg = None
        room = budget.left(db, cfg.allowances, conversation.model.engine) if cfg else None
        lost = run.stop_cause is not runs.StopCause.NONE or failed or notice
        back = typed if typed is not None else unsent.get(run.id) if lost else None
        context = {
            "page": page,
            "talk": conversation,
            "box": report.box(conversation, run, step, starting is not None, back),
            "starting": starting,
            "watch": watch,
            "room": room,
            "notice": notice,
            "failed": failed,
            "faults": forms.faults(refusals),
            "follow_up": report.follow_up,
        }
        status = 400 if refusals else 200
        return templates.TemplateResponse(request, "followup.html", context, status_code=status)

    def sent(request: Request, run_id: str, message: str) -> Response:
        """Ask the Follow-up `message` in a detached polloi, then land on its page, which shows the
        Persona replying until the reply is stored."""
        unsent[run_id] = message
        try:
            started = starter.send(run_id, message)
        except OSError as e:
            print(f"{run_id} not sent: {_why(e)}", flush=True)
            with closing(store.read_only(home)) as db:
                return talk(request, db, runs.load(db, run_id), f"cannot send: {_why(e)}")
        to = f"/runs/{run_id}"
        match started:
            case start.Starting(pid=pid) | start.Held(pid=pid, starting=True):
                print(f"sending to {run_id} (pid {pid})", flush=True)
                to += f"?starting={pid}"
            case start.Held(pid=pid):
                print(f"{run_id} is already replying in process {pid}", flush=True)
            case start.DidNotStart(log=log, code=code):
                print(f"{run_id} did not start (exit {code}); see {log}", flush=True)
                with closing(store.read_only(home)) as db:
                    return talk(request, db, runs.load(db, run_id), failed=started)
            case _:
                print(f"sent {run_id} a message", flush=True)
        return RedirectResponse(to, 303)

    def pick(
        request: Request,
        run_id: str,
        typed: forms.Typed | None = None,
        refusals: Sequence[Refusal] = (),
    ) -> Response:
        """Who in the run can be followed up, in the Replicate picked; with a Persona picked,
        what it knows and the box for the first message. `typed` is a refused first message's
        form, which the page shows again."""
        asked = request.query_params if typed is None else typed
        refused = list(refusals)
        replicate = _replicate(asked.get("replicate", ""), refused)
        with closing(store.read_only(home)) as db:
            try:
                run = runs.load(db, run_id)
            except KeyError:
                return PlainTextResponse(f"no run {run_id}", 404)
            found = followup.qualifiers(db, home, run.id, replicate)
            known = None
            if isinstance(found, Refused):
                refused += found.refusals
            elif "persona" in asked:
                persona = followup.parse_persona(asked["persona"])
                if not isinstance(persona, Refused):
                    persona = followup.knows(db, home, run.id, persona, replicate)
                if isinstance(persona, Refused):
                    refused += persona.refusals
                else:
                    known = persona
        context = {
            "run": run,
            "replicates": run.params["replicates"] if run.kind == "simulation" else None,
            "replicate": replicate,
            "rows": found if isinstance(found, list) else [],
            "known": known,
            "message": asked.get("message", ""),
            "once": (typed.get("once") if typed else None) or secrets.token_urlsafe(16),
            "faults": forms.faults(refused),
            "follow_up": report.follow_up,
        }
        status = 400 if refused else 200
        return templates.TemplateResponse(
            request, "followup_pick.html", context, status_code=status
        )

    async def pick_page(request: Request) -> Response:
        return await run_in_threadpool(pick, request, request.path_params["run"])

    async def begin_followup(request: Request) -> Response:
        run_id = request.path_params["run"]
        return await run_in_threadpool(begin, request, run_id, await _typed(request))

    def begin(request: Request, run_id: str, typed: forms.Typed) -> Response:
        """Make the Follow-up and send it its first message. A refused field stores nothing,
        and its form shows again with the refusal under that field."""
        persona = followup.parse_persona(typed.get("persona", ""))
        refused: list[Refusal] = []
        replicate = _replicate(typed.get("replicate", ""), refused)
        if isinstance(persona, Refused) or refused:
            return pick(request, run_id, typed)
        message = typed.get("message", "")
        if unfit := _unsendable(message, persona):
            return pick(request, run_id, typed, unfit.refusals)
        once = typed.get("once", "")
        form = (run_id, persona, replicate, once)
        with beginning:
            if earlier := begun.get(form):
                print(f"{once} was already sent; see {earlier}", flush=True)
                return RedirectResponse(earlier, 303)
            with closing(store.connect(home)) as db:
                made = followup.create(db, home, run_id, persona, replicate)
            if isinstance(made, Refused):
                return pick(request, run_id, typed)
            print(f"planned followup {made.run.id}", flush=True)
            response = sent(request, made.run.id, message)
            if once:
                begun[form] = response.headers.get("location", f"/runs/{made.run.id}")
            return response

    async def send_turn(request: Request) -> Response:
        run_id = request.path_params["run"]
        return await run_in_threadpool(sending, request, run_id, await _typed(request))

    def sending(request: Request, run_id: str, typed: forms.Typed) -> Response:
        message = typed.get("message", "")
        with closing(store.read_only(home)) as db:
            try:
                run = runs.load(db, run_id)
            except KeyError:
                return PlainTextResponse(f"no run {run_id}", 404)
            if run.kind != followup_turns.KIND:
                return PlainTextResponse(f"run {run_id} is not a Follow-up", 404)
            if unfit := _unsendable(message, run.params["persona"]):
                return talk(request, db, run, typed=message, refusals=unfit.refusals)
        return sent(request, run.id, message)

    async def run_page(request: Request) -> Response:
        return await run_in_threadpool(shown, request, request.path_params["run"])

    async def run_progress(request: Request) -> Response:
        run_id = request.path_params["run"]
        with closing(store.read_only(home)) as db:
            try:
                run = runs.load(db, run_id)
            except KeyError:
                return PlainTextResponse(f"no run {run_id}", 404)
            watch = runs.progress(db, home, run)
        follow = following(request, run.id)
        starting = follow if follow and not watch.alive and follow.still_starting(run) else None
        if not (watch.alive or starting) or watch.state != request.query_params.get("seen"):
            return Response(headers={"HX-Refresh": "true"})
        # The strip's calls and cost ride along out of band, so the header agrees with the box.
        return templates.TemplateResponse(
            request,
            "progress.html",
            {"run": run, "watch": watch, "starting": starting, "strip": True},
        )

    async def start_run(request: Request) -> Response:
        run_id = request.path_params["run"]
        allow_over = (await request.form()).get("allow_over") == "1"
        with closing(store.read_only(home)) as db:
            try:
                run = runs.load(db, run_id)
            except KeyError:
                return PlainTextResponse(f"no run {run_id}", 404)
            step = next_step.of(db, home, run)
        then = start.offer(step)
        if then is None:
            print(f"{run.id} {start.declined(step)}", flush=True)
            return RedirectResponse(f"/runs/{run.id}", 303)
        argv = start.command(then.button, run.id, allow_over=allow_over)
        try:
            started = await run_in_threadpool(starter.start, run.id, argv)
        except OSError as e:
            print(f"{run.id} not started: {_why(e)}", flush=True)
            return await run_in_threadpool(shown, request, run.id, f"cannot start: {_why(e)}")
        to = f"/runs/{run.id}"
        match started:
            case start.Calling():
                print(f"{start.VERBS[then.button]} {run.id}", flush=True)
            case start.Starting(pid=pid):
                print(f"starting {run.id} (pid {pid})", flush=True)
                to += f"?starting={pid}"
            case start.Held(pid=pid, starting=True):
                print(f"{run.id} is already starting in process {pid}", flush=True)
                to += f"?starting={pid}"
            case start.Held(pid=pid):
                print(f"{run.id} is already running in process {pid}", flush=True)
            case start.Ended(run=ended):
                print(f"{run.id} ran and ended {ended.state}", flush=True)
            case start.Refused(note=note):
                print(f"{run.id} {note}", flush=True)
            case start.DidNotStart(log=log, code=0):
                print(f"{run.id} finished without changing the run; see {log}", flush=True)
                return await run_in_threadpool(shown, request, run.id, None, started)
            case start.DidNotStart(log=log, code=code):
                print(f"{run.id} did not start (exit {code}); see {log}", flush=True)
                return await run_in_threadpool(shown, request, run.id, None, started)
        return RedirectResponse(to, 303)

    async def pause_run(request: Request) -> Response:
        run_id = request.path_params["run"]
        with closing(store.read_only(home)) as db:
            try:
                run = runs.load(db, run_id)
            except KeyError:
                return PlainTextResponse(f"no run {run_id}", 404)
            step = next_step.of(db, home, run)
        if isinstance(step, next_step.CannotTell):
            why = f"run {run.id} {start.unreadable(step)}"
            print(f"{run.id} not paused: {why}", flush=True)
            return await run_in_threadpool(shown, request, run.id, f"cannot pause: {why}")
        try:
            pid = await run_in_threadpool(start.paused, home, run.id)
        except OSError as e:
            print(f"{run.id} not paused: {_why(e)}", flush=True)
            return await run_in_threadpool(shown, request, run.id, f"cannot pause: {_why(e)}")
        if pid is None:
            print(f"{run.id} is not running, so there is nothing to pause", flush=True)
        else:
            print(f"paused {run.id} (pid {pid})", flush=True)
        return RedirectResponse(f"/runs/{run.id}", 303)

    async def discarded(request: Request, run_id: str) -> Response | None:
        """Discards the planned run; the page that says why when it cannot, else None."""
        try:
            await run_in_threadpool(_discard, home, run_id)
        except KeyError:
            return PlainTextResponse(f"no run {run_id}", 404)
        except (runs.Held, runs.Kept) as e:
            print(f"{run_id} not discarded: {e}", flush=True)
            return await run_in_threadpool(shown, request, run_id, str(e))
        except (runs.Unlockable, OSError) as e:
            error = e.error if isinstance(e, runs.Unlockable) else e
            print(f"{run_id} not discarded: {_why(error)}", flush=True)
            return await run_in_threadpool(shown, request, run_id, f"cannot discard: {_why(error)}")
        print(f"discarded {run_id}", flush=True)
        made.pop(run_id, None)
        return None

    async def discard_run(request: Request) -> Response:
        """A discarded Follow-up lands on its parent's page, where it was listed."""
        run_id = request.path_params["run"]
        with closing(store.read_only(home)) as db:
            try:
                run = runs.load(db, run_id)
            except KeyError:
                return PlainTextResponse(f"no run {run_id}", 404)
        back = f"/runs/{run.params['parent']}" if run.kind == followup_turns.KIND else "/"
        return await discarded(request, run_id) or RedirectResponse(back, 303)

    async def discard_and_edit(request: Request) -> Response:
        run_id = request.path_params["run"]
        kept = made.get(run_id)
        if kept is None:
            with closing(store.read_only(home)) as db:
                try:
                    run = runs.load(db, run_id)
                except KeyError:
                    return PlainTextResponse(f"no run {run_id}", 404)
            if run.state == runs.RunState.PLANNED:
                why = (
                    f"polloi ui keeps a form only until it restarts, so it has none for run {run_id};"
                    " Discard it and plan a new one"
                )
            else:
                why = f"run {run_id} is {run.state}, so it cannot be discarded or edited"
            return await run_in_threadpool(shown, request, run_id, why)
        if refused := await discarded(request, run_id):
            return refused
        reopened[run_id] = kept
        return RedirectResponse(f"{forms.PATHS[kept.form]}?edit={run_id}", 303)

    def form_page(
        request: Request,
        form: forms.Form,
        typed: forms.Typed | None,
        refusals: Sequence[Refusal] = (),
        note: str | None = None,
        status: int = 200,
    ) -> Response:
        """The form filled in with `typed`; None is a new form."""
        try:
            cfg = config.load(home)
        except config.ConfigError:
            cfg = None
        offer = None
        if cfg:
            with closing(store.read_only(home)) as db:
                offer = forms.offer(db, home, cfg, form)
            if typed is None:
                typed = forms.fresh(form, cfg, request.query_params)
        context = {
            "offer": offer,
            "typed": typed or forms.Typed(),
            "faults": forms.faults(
                refusals,
                forms.poll_under(typed or forms.Typed()) if form == "poll" else forms.UNDER,
            ),
            "note": note,
            "labels": forms.LABELS,
            "limits": forms.LIMITS,
            "local": forms.LOCAL,
            "forecasts": forms.FORECASTS,
        }
        page = "poll_form.html" if form == "poll" else "sim_form.html"
        return templates.TemplateResponse(request, page, context, status_code=status)

    def plan(request: Request, form: forms.Form, typed: forms.Typed) -> Response:
        try:
            cfg = config.load(home)
        except config.ConfigError:
            return form_page(request, form, typed, status=409)
        read = (
            forms.poll_input(typed, home) if form == "poll" else forms.simulation_input(typed, home)
        )
        given, refused = read
        with closing(store.connect(home)) as db:
            if isinstance(given, PollInput):
                result = poll(db, cfg, given, refused, transport)
            else:
                result = simulation(db, cfg, given, refused)
        if isinstance(result, Refused):
            return form_page(request, form, typed, result.refusals, status=400)
        run = result.run
        notes = [n.text for n in result.notes]
        if result.market is not None:
            notes.append(forms.market_note(result.market))
        made[run.id] = forms.record(form, typed, given, notes)
        print(f"planned {run.kind} {run.id}", flush=True)
        return RedirectResponse(f"/runs/{run.id}", 303)

    def form_routes(form: forms.Form) -> list[BaseRoute]:
        async def new(request: Request) -> Response:
            edit = request.query_params.get("edit")
            kept = reopened.get(edit or "")
            if kept is not None and kept.form == form:
                note = f"Run {edit} was discarded. Its form is below, to change and plan again."
                return await run_in_threadpool(form_page, request, form, kept.typed, (), note)
            note = None
            if edit is not None:
                run = f"run {edit}" if re.fullmatch(r"[0-9a-z]{1,32}", edit) else "that run"
                note = (
                    f"polloi ui holds no form for {run}; it keeps one only until it restarts."
                    " The values typed into it are gone, so this is a new form."
                )
            return await run_in_threadpool(form_page, request, form, None, (), note)

        async def submit(request: Request) -> Response:
            return await run_in_threadpool(plan, request, form, await _typed(request))

        path = forms.PATHS[form]
        return [Route(path, new), Route(path, submit, methods=["POST"])]

    def file_routes(folder: files.Folder) -> list[BaseRoute]:
        base = f"/{folder.dir}"

        def editor(request: Request, status: int = 200, **context: Any) -> Response:
            return templates.TemplateResponse(
                request, "editor.html", {"folder": folder, **context}, status_code=status
            )

        def listing(request: Request) -> Response:
            return listed(request, folder)

        async def new(request: Request) -> Response:
            source = request.query_params.get("from")
            if source is None:
                return editor(request, text=folder.template, name="")
            opened = files.find(home, folder, source)
            if opened is None:
                raise HTTPException(404)
            if opened.text is None:
                return editor(request, 400, refusal=opened.problem, text="", name="")
            return editor(request, text=opened.text, name=f"{source.removesuffix('.md')}-copy")

        async def create(request: Request) -> Response:
            form = await request.form()
            name, text = str(form.get("name", "")), _text(form.get("text"))
            made = files.create(home, folder, name, text)
            if isinstance(made, files.Refused):
                return editor(request, 400, refusal=made.text, text=text, name=name)
            print(f"created {folder.dir}/{made}", flush=True)
            return RedirectResponse(f"{folder.href(made)}?saved", 303)

        async def edit(request: Request) -> Response:
            name = request.path_params["name"]
            opened = files.find(home, folder, name)
            if opened is None:
                raise HTTPException(404)
            saved = "saved" in request.query_params
            return editor(request, file=name, opened=opened, saved=saved)

        async def save(request: Request) -> Response:
            name = request.path_params["name"]
            if not files.named(name):
                raise HTTPException(404)
            form = await request.form()
            text = _text(form.get("text"))
            try:
                loaded = int(str(form.get("modified")))
            except ValueError:
                return PlainTextResponse("a save needs the modified time the editor loaded", 400)
            result = files.save(home, folder, name, text, loaded)
            match result:
                case files.Refused():
                    typed = files.Opened(text, loaded, None, None)
                    return editor(request, 400, file=name, opened=typed, refusal=result.text)
                case files.Changed(current):
                    return editor(request, 409, file=name, opened=current, typed=text)
                case None:
                    print(f"saved {folder.dir}/{name}", flush=True)
                    return RedirectResponse(f"{folder.href(name)}?saved", 303)

        return [
            Route(base, listing),
            Route(f"{base}/new", new),
            Route(f"{base}/new", create, methods=["POST"]),
            Route(f"{base}/{{name}}", edit),
            Route(f"{base}/{{name}}", save, methods=["POST"]),
        ]

    def listed(
        request: Request,
        folder: files.Folder,
        typed: forms.Typed | None = None,
        refusals: Sequence[Refusal] = (),
        status: int = 200,
    ) -> Response:
        """A folder's file list; the Audiences' has the draft form, filled in with `typed`."""
        with closing(store.read_only(home)) as db:
            rows = files.listing(home, folder, db)
        context = {
            "folder": folder,
            "rows": rows,
            "where": home / folder.dir,
            "typed": typed or forms.Typed(),
            "faults": forms.faults(refusals),
        }
        return templates.TemplateResponse(request, "files.html", context, status_code=status)

    async def draft_audience(request: Request) -> Response:
        return await run_in_threadpool(drafting, request, await _typed(request))

    def drafting(request: Request, typed: forms.Typed) -> Response:
        try:
            cfg = config.load(home)
        except config.ConfigError:
            return listed(request, forms.AUDIENCES, typed, status=409)
        try:
            with closing(store.connect(home)) as db:
                result = forms.draft(db, cfg, home, typed)
        except sqlite3.Error as e:
            return unwritable(e)
        if isinstance(result, tuple):
            return listed(request, forms.AUDIENCES, typed, result, 400)
        print(f"planned draft {result.run.id}", flush=True)
        return RedirectResponse(f"/runs/{result.run.id}", 303)

    def panel_list(request: Request) -> Response:
        with closing(store.read_only(home)) as db:
            used = forms.used(db)
            rows = [
                (p, forms.audience_file(home, p.source), used.get(p.name, ()))
                for p in panels.all_panels(db)
            ]
        return templates.TemplateResponse(request, "panels.html", {"rows": rows})

    def panel_page(request: Request) -> Response:
        """A Panel's page. Loading and counting 2,000 cards takes tens of milliseconds, so this
        is a plain def, which Starlette runs in its thread pool, off the event loop."""
        name = request.path_params["name"].removesuffix("/")
        with closing(store.read_only(home)) as db:
            try:
                panel = panels.load(db, name)
            except KeyError:
                return PlainTextResponse(f"no Panel {name}", 404)
            used = forms.used(db).get(name, [])
        pages = max(1, -(-len(panel.cards) // CARDS))
        try:
            at = min(max(1, int(request.query_params.get("page", "1"))), pages)
        except ValueError:
            at = 1
        context = {
            **_drawn(panel),
            "file": forms.audience_file(home, panel.source),
            "used": used,
            "cards": panel.cards[(at - 1) * CARDS : at * CARDS],
            "at": at,
            "pages": pages,
        }
        return templates.TemplateResponse(request, "panel.html", context)

    def draw_page(
        request: Request,
        typed: forms.Typed | None,
        refusals: Sequence[Refusal] = (),
        status: int = 200,
    ) -> Response:
        """The draw form filled in with `typed`, None for a new one."""
        typed = typed or forms.fresh_draw(request.query_params)
        with closing(store.read_only(home)) as db:
            offer = forms.draw_offer(db, home)
        context = {
            "offer": offer,
            "typed": typed,
            "faults": forms.faults(refusals, forms.draw_under(typed)),
            "labels": forms.DRAW_LABELS,
            "folder": forms.AUDIENCES,
        }
        return templates.TemplateResponse(request, "draw.html", context, status_code=status)

    def preview_page(request: Request, typed: forms.Typed, drawn: draw.Draw) -> Response:
        """The preview of `drawn`, which shows what its Panel's page will, and keeps the form
        that drew it for Save Panel and Change."""
        context = {
            **_drawn(drawn.panel),
            "drawn": drawn,
            "typed": typed,
            "labels": forms.DRAW_LABELS,
            "digest": forms.digest(drawn.panel),
        }
        return templates.TemplateResponse(request, "panel.html", context)

    async def new_panel(request: Request) -> Response:
        return await run_in_threadpool(draw_page, request, None)

    async def draw_panel(request: Request) -> Response:
        return await run_in_threadpool(drawing, request, await _typed(request))

    def drawing(request: Request, typed: forms.Typed) -> Response:
        """Draw previews, Save Panel draws the preview again with its seed and saves it, and
        Change reopens the form as it was typed."""
        action = typed.get("do")
        if action == "change":
            return draw_page(request, typed)
        saving = action == "save"
        with closing(store.read_only(home)) as db:
            result = forms.preview(db, home, typed, "drawn" if saving else "seed")
        if saving:
            # A refused save reopens the form with the preview's seed, which draws it again.
            kept = [(k, v) for k, v in typed.multi_items() if k not in ("seed", "drawn")]
            typed = forms.Typed([*kept, ("seed", typed.get("drawn", ""))])
        if isinstance(result, tuple):
            return draw_page(request, typed, result, status=400)
        if not saving:
            return preview_page(request, typed, result)
        if typed.get("digest") != forms.digest(result.panel):
            changed = DrawRefusal(
                "source",
                "what this Panel was drawn from changed since the preview, so Save Panel would"
                " save a Panel you have not seen; click Draw to preview it again",
            )
            return draw_page(request, typed, (changed,), status=409)
        try:
            with closing(store.connect(home)) as db:
                refusal = draw.save(db, result)
        except sqlite3.Error as e:
            return unwritable(e)
        if refusal is not None:
            return draw_page(request, typed, (refusal,), status=409)
        name = result.panel.name
        print(f"saved Panel {name}", flush=True)
        return RedirectResponse(f"/panels/{quote(name, safe='')}", 303)

    def forecasts_page(request: Request, refused: forms.Resolving | None = None) -> Response:
        """The overdue Forecasts as cards with a Resolve form, oldest due first, then those
        awaiting their date, then the resolved, newest outcome first."""
        today = date.today()
        with closing(store.read_only(home)) as db:
            questions = forecast.questions(db)
            linked = len(forecast.unsettled(db))
        overdue = sorted((q for q in questions if q.overdue(today)), key=lambda q: q.first.resolves)
        cards = [
            (
                refused
                if refused and refused.run == q.first.run
                else forms.Resolving(q, q.first.run),
                (today - date.fromisoformat(q.first.resolves)).days,
            )
            for q in overdue
        ]
        resolved = sorted(
            ((q, r) for q in questions if (r := q.resolution)),
            key=lambda found: found[1].recorded_on,
            reverse=True,
        )
        context = {
            "cards": cards,
            "awaiting": [q for q in questions if q.resolution is None and not q.overdue(today)],
            "resolved": [(q, r, _scored(q.first, r)) for q, r in resolved],
            "linked": linked,
            "lines": outcomes.get(request.query_params.get("resolved", "")),
        }
        status = 400 if refused else 200
        return templates.TemplateResponse(request, "forecasts.html", context, status_code=status)

    async def check_manifold(_request: Request) -> Response:
        return await run_in_threadpool(checked)

    def checked() -> Response:
        """Ask Manifold about every linked Forecast with no outcome, then land on /forecasts,
        which says what became of each. What was recorded before Manifold stopped answering
        stays."""
        try:
            with closing(store.connect(home)) as db:
                fetched = forecast.fetch_linked(db, home, date.today(), transport)
        except sqlite3.Error as e:
            return unwritable(e)
        waiting = [
            forecast.Line(f"Run {run}: Manifold has not resolved {url} yet.")
            for run, url in fetched.waiting
        ]
        said = (*_worded(fetched.lines), *waiting)
        outcomes[CHECK] = said or (
            forecast.Line("No linked Forecast is awaiting an outcome, so Manifold was not asked."),
        )
        print(f"checked Manifold: {len(fetched.lines)} recorded or warned", flush=True)
        return RedirectResponse(f"/forecasts?resolved={CHECK}", 303)

    def scorecard_page(request: Request) -> Response:
        with closing(store.read_only(home)) as db:
            card = forecast.scorecard(db, date.today())
            text = forecast.render(card, lambda a: unfinished_run(db, home, a))
        blocks = report._placed(text.split("\n"), forecast.charts(card))
        context = {"blocks": blocks, "vega": vega.spec, "file": home / "scorecard.md"}
        return templates.TemplateResponse(request, "scorecard.html", context)

    async def resolve_run(request: Request) -> Response:
        run_id = request.path_params["run"]
        return await run_in_threadpool(record_outcome, request, run_id, await _typed(request))

    def record_outcome(request: Request, run_id: str, typed: forms.Typed) -> Response:
        """Records the outcome picked, then lands on the page the form was on, which shows what
        recording it said; a refused form shows there again with its refusals."""
        today = date.today()
        with closing(store.connect(home)) as db:
            form = forms.resolving(db, run_id)
            if form is None:
                return PlainTextResponse(f"no Forecast run {run_id}", 404)
            outcome, note, refused = forms.resolve_input(typed, form.outcomes)
            if refused:
                result = forecast.Refused(tuple(refused))
            else:
                try:
                    result = forecast.resolve(db, home, run_id, outcome, note, today)
                except sqlite3.Error as e:
                    return unwritable(e)
            if isinstance(result, forecast.Refused):
                form = form.refused(db, home, typed, result.refusals)
        listed = typed.get("back") == "forecasts"
        if isinstance(result, forecast.Refused):
            if listed and form.question.overdue(today) and form.question.first.run == run_id:
                return forecasts_page(request, form)
            return shown(request, run_id, refused=form)
        outcomes[run_id] = _worded(result.lines)
        print(f"resolved {run_id} {outcome}", flush=True)
        page = "/forecasts" if listed else f"/runs/{run_id}"
        return RedirectResponse(f"{page}?resolved={run_id}", 303)

    def unreadable(error: Exception) -> Response:
        text = f"polloi ui cannot read {home / 'polloi.db'}: {error}"
        print(text, file=sys.stderr)
        return PlainTextResponse(text, 503)

    def unwritable(error: sqlite3.Error) -> Response:
        text = f"polloi ui cannot write {home / 'polloi.db'}: {error}"
        print(text, file=sys.stderr)
        return PlainTextResponse(text, 503)

    async def store_failed(_request: Request, exc: Exception) -> Response:
        return unreadable(exc)

    async def crashed(_request: Request, _exc: Exception) -> Response:
        return PlainTextResponse("polloi ui hit a bug; the traceback is in its terminal", 500)

    app = Starlette(
        routes=[
            Route("/", run_list),
            Route("/runs/{run}", run_page),
            Route("/runs/{run}/progress", run_progress),
            Route("/runs/{run}/start", start_run, methods=["POST"]),
            Route("/runs/{run}/pause", pause_run, methods=["POST"]),
            Route("/runs/{run}/discard", discard_run, methods=["POST"]),
            Route("/runs/{run}/edit", discard_and_edit, methods=["POST"]),
            Route("/runs/{run}/resolve", resolve_run, methods=["POST"]),
            Route("/runs/{run}/followup", pick_page),
            Route("/runs/{run}/followup", begin_followup, methods=["POST"]),
            Route("/runs/{run}/send", send_turn, methods=["POST"]),
            Route("/forecasts", forecasts_page),
            Route("/forecasts/check", check_manifold, methods=["POST"]),
            Route("/scorecard", scorecard_page),
            *form_routes("poll"),
            *form_routes("simulation"),
            Route("/audiences/draft", draft_audience, methods=["POST"]),
            *(route for folder in files.FOLDERS.values() for route in file_routes(folder)),
            Route("/panels", panel_list),
            Route("/panels/new", new_panel),
            Route("/panels/new", draw_panel, methods=["POST"]),
            Route("/panels/{name:path}", panel_page),
            Mount("/static", Revalidated(directory=HERE / "static")),
        ],
        exception_handlers={
            sqlite3.Error: store_failed,
            store.StoreError: store_failed,
            500: crashed,
        },
    )

    async def refuse_writes_once_updated(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] not in READS:
            try:
                refused = updated()
            except (sqlite3.Error, store.StoreError) as e:
                await unreadable(e)(scope, receive, send)
                return
            if refused:
                await PlainTextResponse(RESTART, 409)(scope, receive, send)
                return
        await app(scope, receive, send)

    return Guard(refuse_writes_once_updated, port)


def _scored(a: forecast.Asked, resolution: forecast.Resolution) -> str:
    """A resolved Forecast's score with its name: Brier, or RPS for ranges; "-" for none."""
    if a.chances is not None:
        value = forecast.shares_score(a.chances.shares, a.ordered, resolution)
    else:
        value = forecast.score(a.probability, resolution)
    if value is None:
        return "-"
    return f"{'RPS' if a.ordered else 'Brier'} {forecast._num(value)}"


def _worded(lines: Sequence[forecast.Line]) -> tuple[forecast.Line, ...]:
    """The lines a page shows, each in the page's words."""
    return tuple(forecast.Line(line.labelled(start.words), line.level) for line in lines)


def _overdue(db: sqlite3.Connection, today: date) -> int:
    """How many Forecasts `forecast.scorecard(db, today).overdue` lists: questions with no
    outcome whose first run, the earliest created, resolves before `today`. It counts in SQL,
    as every page shows it and the scorecard loads every Estimate."""
    return db.execute(
        "SELECT count(*) FROM ("
        "  SELECT f.question, json_extract(r.params, '$.question.resolves') AS resolves,"
        "    row_number() OVER (PARTITION BY f.question ORDER BY r.created_at, r.rowid) AS nth"
        "  FROM forecasts f JOIN runs r ON r.id = f.run_id"
        ") WHERE nth = 1 AND resolves < ?"
        " AND question NOT IN (SELECT question FROM resolutions)",
        (today.isoformat(),),
    ).fetchone()[0]


def _live(db: sqlite3.Connection, home: Path, run: runs.Run) -> runs.Progress | None:
    """The run's progress while a process holds it; the list probes every run's lock, and
    tallies only the live ones."""
    held = isinstance(runs.lock_holder(home, run.id), runs.Live)
    return runs.progress(db, home, run) if held else None


def _mark(attr: Attr) -> str:
    return MARKS[attr.provenance]


def _drawn(panel: Panel) -> dict[str, Any]:
    """What a Panel's page and a draw's preview both show of it."""
    return {
        "panel": panel,
        "headline": panels.headline(panel),
        "sample": spreads.sample(panel),
        "spreads": spreads.of(panel),
        "experts": isinstance(panel.source, ExpertsSource),
        "core": spreads.carried(panel),
    }


def _drafted(home: Path, body: report.Body) -> str | None:
    """The name of the file in audiences/ a draft wrote, which the UI edits and draws from."""
    if not isinstance(body, report.Drafted) or body.file is None:
        return None
    name = body.file.name
    inside = body.file.parent == (home / forms.AUDIENCES.dir).resolve()
    return name if inside and files.named(name) else None


def _discard(home: Path, run_id: str) -> None:
    with closing(store.connect(home)) as db:
        runs.discard(db, home, run_id)


def _replicate(text: str, refused: list[Refusal]) -> int | None:
    """A Simulation's Replicate as a link or form gives it; empty asks the default."""
    text = text.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        why = "{replicate} must be a whole number, not {given}"
        refused.append(followup.FollowupRefusal("replicate", why, {"given": text}))
        return None


def _unsendable(message: str, persona: int) -> Refused | None:
    """Why `message` cannot be a turn: the core's refusal of an empty one, or a NUL character,
    which the argument that carries it to polloi cannot hold."""
    if "\x00" in message:
        why = "{message} cannot hold a NUL character"
        return Refused((followup.FollowupRefusal("message", why),))
    return followup.unsaid(message, persona)


def _why(error: OSError) -> str:
    return f"{error.strerror}: {error.filename}" if error.filename else str(error)


async def _typed(request: Request) -> forms.Typed:
    sent = await request.form()
    return forms.Typed([(name, _text(value)) for name, value in sent.multi_items()])


def _text(field: object) -> str:
    """A textarea's text with the CRLF line endings every browser submits read as \\n."""
    if not isinstance(field, str | None):
        raise HTTPException(400, "send the text as a form field, not a file upload")
    return (field or "").replace("\r\n", "\n")
