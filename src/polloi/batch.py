"""The life of a run's Claude Message Batch behind Caller.batch: send it, or find the one a
lost create reply hid, then collect it and settle every call it carried.

It sits apart from engines.py, which is engine-neutral, and from claude.py, which only speaks
HTTP: it needs both, and the ledger."""

import json
import secrets
import signal
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from polloi import claude, ledger
from polloi.engines import ENGINES, Caller, ModelRef, Prompt, strip_fences
from polloi.store import now


@dataclass(frozen=True)
class Offer[T]:
    """An ask the run may put in its Batch, booked at `price` if it goes in one."""

    item: str
    ref: ModelRef
    prompt: Prompt
    price: float
    parse: Callable[[Any], T]


class Carried[T]:
    """The offers the run's open Batch carries."""

    def __init__(
        self,
        caller: Caller,
        batch: ledger.Batch | None,
        offers: Sequence[Offer[T]],
        store: Callable[[str, T], None],
    ) -> None:
        self._caller = caller
        self._batch = batch
        self._offers = offers
        self._store = store
        self.items = frozenset(offer.item for offer in offers)
        """Never call these live before `collect` hands them back."""

    async def collect(self) -> tuple[str, ...]:
        """Wait for the Batch to end, then settle every carried call and store every answer in
        one transaction. Returns the items to retry live, in offer order: those the Batch
        brought no reply for, or a reply that failed the check."""
        if self._batch is None or not self._offers:
            return ()
        caller, db, batch_id = self._caller, self._caller.db, self._batch.id
        assert caller.claude
        gone = False
        try:
            outcomes = await caller.claude.outcomes(batch_id, ledger.custom_ids(db, batch_id))
        except claude.ResultsGone as e:
            caller.say(
                f"Claude {e}: its results are gone, so its {len(self._offers)} calls stay booked"
                " at their estimate and are retried live"
            )
            outcomes, gone = {offer.item: str(e) for offer in self._offers}, True
        rows = ledger.waiting(db, batch_id)
        retry: list[str] = []
        db.execute("BEGIN IMMEDIATE")
        try:
            for offer in self._offers:
                outcome, ref, row = outcomes[offer.item], offer.ref, rows[offer.item]
                version = caller.versions[ref]
                if isinstance(outcome, str):
                    cost = None if gone else 0.0
                    ledger.settle(db, row, version, "error", cost=cost, error=outcome)
                    retry.append(offer.item)
                    continue
                cost = outcome.cost(ref, offer.prompt.messages) * (
                    ENGINES[ref.engine].batch_discount or 1.0
                )
                try:
                    answer = offer.parse(json.loads(strip_fences(outcome.content)))
                except Exception as e:
                    ledger.settle(db, row, version, "invalid", outcome, cost, repr(e))
                    retry.append(offer.item)
                    continue
                ledger.settle(db, row, version, "ok", outcome, cost)
                self._store(offer.item, answer)
            ledger.mark_collected(db, batch_id)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        return tuple(retry)


async def send[T](
    caller: Caller, run_id: str, offers: Sequence[Offer[T]], store: Callable[[str, T], None]
) -> Carried[T]:
    """Caller.batch: wait on the run's open Batch, find the one an open send made, or send the
    offers no Batch of the run carried."""
    db = caller.db
    batch = ledger.open_batch(db, run_id)
    if batch:
        caller.say(f"Claude batch {batch.id} was sent at {batch.submitted_at[:19]} · waiting")
    elif lost := ledger.open_send(db, run_id):
        assert caller.claude
        caller.say(
            f"Claude batch sent at {lost.sent_at[:19]} got no reply · looking for the Batch"
            f" whose requests carry {lost.marker}"
        )
        found = await caller.claude.find(
            lost.marker, len(lost.items), lost.sent_at, ledger.known(db)
        )
        if found:
            batch = ledger.keep(db, run_id, claude.ENGINE, lost, found)
            caller.say(f"Claude batch {found} carries it · waiting")
        else:
            ledger.forget(db, lost)
            caller.say("No Claude batch carries it, so Anthropic never made one · sending it")
    sent = ledger.batched(db, run_id)
    fresh = [offer for offer in offers if offer.item not in sent]
    if batch is None and fresh:
        batch = await _submit(caller, run_id, fresh)
        sent |= {offer.item: batch.id for offer in fresh}
        caller.say(f"Claude batch {batch.id} submitted · waiting")
    carried = [offer for offer in offers if batch and sent.get(offer.item) == batch.id]
    return Carried(caller, batch, carried, store)


async def _submit(caller: Caller, run_id: str, offers: Sequence[Offer[Any]]) -> ledger.Batch:
    """Send one Batch of `offers`. The send is stored, with each call booked at its offer's
    price, before the create call, so a lost reply or a dead process leaves a Send that `find`
    can match."""
    assert caller.claude
    db = caller.db
    send = ledger.Send(f"{run_id}-{secrets.token_hex(4)}", now(), tuple(o.item for o in offers))
    requests = [
        claude.batch_request(send.custom_id(i), offer.ref, offer.prompt)
        for i, offer in enumerate(offers)
    ]
    calls = [(o.item, o.ref, caller.versions[o.ref], o.price) for o in offers]
    with _held_interrupts():
        ledger.book_send(db, run_id, claude.ENGINE, send, calls, caller.book)
        try:
            batch_id = await caller.claude.create(requests)
        except claude.BatchRefused:
            ledger.forget(db, send)
            raise
        return ledger.keep(db, run_id, claude.ENGINE, send, batch_id)


@contextmanager
def _held_interrupts() -> Generator[None]:
    """Hold Ctrl-C until the block ends, then deliver it."""
    caught: list[int] = []
    previous = signal.signal(signal.SIGINT, lambda signum, _frame: caught.append(signum))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous if previous is not None else signal.SIG_DFL)
        if caught:
            signal.raise_signal(signal.SIGINT)
