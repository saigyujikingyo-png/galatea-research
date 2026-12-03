"""Adapter for an existing bounded Python host queue; acquisition of capacity can block."""
from queue import Full
import time


class QueuePublication:
    def __init__(self, target, value, *, timeout):
        if timeout <= 0:
            raise ValueError("publication needs a positive finite timeout")
        self.target, self.value, self.timeout = target, value, timeout

    def commit_when_ready(self, checked):
        until = time.monotonic() + self.timeout
        while True:
            try:
                # Full is the port's explicit refusal before any side effect.
                return checked(lambda: self.target.put_nowait(self.value))
            except Full:
                remaining = until - time.monotonic()
                if remaining <= 0:
                    raise
                with self.target.not_full:
                    self.target.not_full.wait(min(remaining, 0.01))
