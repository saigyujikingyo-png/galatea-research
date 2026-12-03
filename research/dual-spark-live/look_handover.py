"""Owner-loop delivery of one admitted CP1 LOOK across the two booked residents."""

import asyncio
from copy import deepcopy
from threading import Event

from model.live_look import canonical, check_current, digest, look_identity
from model.payload import require


async def register_projected_look(scope, ref, record, current, *, admitted_record, tower, budgets,
                                  publish_edge_pin, capture_on_b, register_on_a):
    """Use with LiveTurn.see_async. Each resident resolves its own independent control pins.

    publish_edge_pin is the edge owner's separate control path. capture_on_b consumes
    that pin and returns published-control bytes after B's last grant check.
    register_on_a verifies B's outer pin independently and returns the installed EventRef.
    Callbacks own booking, timeouts, remote expiry and their local source checks.
    """
    from functools import partial
    from live_projection import edge_projection
    from resident_vision import LiveEdgeVision

    check_current(current)
    approved = deepcopy(admitted_record(scope, ref))
    identity = look_identity(scope, ref, approved)
    envelope = deepcopy(record)
    # The Core selector stays on its owner loop. The one admitted projection can run
    # while that loop receives a cancellation or withdrawal.
    loop = asyncio.get_running_loop()
    finished = Event()

    async def check_on_owner():
        return not finished.is_set() and current() is True

    def projection_current():
        if finished.is_set():
            return False
        return asyncio.run_coroutine_threadsafe(check_on_owner(), loop).result()

    try:
        project = tower.project if isinstance(tower, LiveEdgeVision) else partial(edge_projection, tower=tower)
        receipt, blob = await asyncio.to_thread(project, scope, ref, envelope, projection_current,
            admitted_record=lambda *_: approved, budgets=tuple(budgets))
    finally:
        finished.set()
    check_current(current)
    require(receipt["look"] == identity, "different LOOK returned from edge projection")
    edge_pin = digest(canonical(receipt))
    await publish_edge_pin(scope, ref, identity, edge_pin)
    check_current(current)
    control = await capture_on_b(scope, ref, identity, receipt, blob)
    check_current(current)
    installed = await register_on_a(scope, ref, identity, edge_pin, control)
    check_current(current)
    require(installed == ref, "A registered a different LOOK")
    return installed
