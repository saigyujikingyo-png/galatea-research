"""Publication on the existing host queues. Only the final put_nowait runs under Peer's fence."""
from dataclasses import dataclass, field
from functools import partial
from queue import Full
import time

from galatea_duplex.wire import BridgeError


@dataclass(slots=True)
class ScopedPublication:
    port: object
    current: object
    visibility: str = field(default="NOT_SENT", init=False)

    def commit_when_ready(self, checked):
        def offer(put_nowait):
            def accept():
                if self.visibility != "NOT_SENT" or self.current() is not True:
                    raise BridgeError("conversation consent or action expired at publication")
                self.visibility = "UNKNOWN"
                try:
                    result = put_nowait()
                except Full:
                    self.visibility = "NOT_SENT"
                    raise
                self.visibility = "ACCEPTED"
                return result
            return checked(accept)
        result = self.port.commit_when_ready(offer)
        if self.visibility != "ACCEPTED":
            raise BridgeError("host port returned without a visible commit")
        return result


class CP1CommandPublication:
    """Field16 supplies a multiprocessing.Queue. Full proves this put acquired no slot."""
    def __init__(self, target, command, timeout):
        if timeout <= 0:
            raise ValueError("positive queue timeout required")
        self.target, self.command, self.timeout = target, command, timeout

    def commit_when_ready(self, checked):
        until = time.monotonic() + self.timeout
        item = {"ev": "core_cmd", "command": self.command, "t": time.perf_counter()}
        put_nowait = partial(self.target.put_nowait, item)
        while True:
            try:
                return checked(put_nowait)
            except Full:
                remaining = until - time.monotonic()
                if remaining <= 0:
                    raise
                # multiprocessing.Queue has no public capacity condition. Never hold the peer lock here.
                time.sleep(min(.005, remaining))
