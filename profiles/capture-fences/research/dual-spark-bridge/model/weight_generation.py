"""One verified model generation shared by a node's station and its separate TP1 worker."""
import os
import re
from pathlib import Path
from stat import S_ISREG
from threading import RLock
from uuid import uuid4

from event_index import loaded_weight_digest
from .payload import encoded, require, sha


def birth_ticks(pid):
    # The process name in parentheses can include a closing parenthesis.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    require(fields[0] not in ("Z", "X", "x"), "worker exited")
    return fields[19]


def marker(job, nonce):
    require(isinstance(nonce, str) and re.fullmatch("[0-9a-f]{32}", nonce), "invalid weight generation")
    return Path(job) / ("weights-" + nonce + ".active")


class WeightGeneration:
    """Only the local loader can attest adapted weights or initiate a weight change."""

    def __init__(self, worker, identity, read_activation=None, *, on_weight_change=None):
        self.runner = worker.model_runner
        self.model = self.runner.get_model()
        require(self.model is worker._pilot_capture.model, "different active pilot model")
        require(sha(encoded(identity["files"])) == identity["files_sha256"], "unverified active checkpoint")
        self.checkpoint = identity["files_sha256"]
        require((read_activation is None) == (on_weight_change is None),
                "adapted weights require the loader's before-change fence")
        self.lock = RLock()
        self.read_activation = read_activation
        self.retired = False
        self.nonce = uuid4().hex
        self.pid = os.getpid()
        self.birth = birth_ticks(self.pid)
        self.weight_digest = self._measure()
        require("reload_weights" not in vars(self.runner) and callable(self.runner.reload_weights),
                "reloader already overridden or unavailable")
        self.path = marker(os.environ["DUPLEX_JOB"], self.nonce)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        self._hook = self._unsubscribe = None
        self._reload_guard = self._before_change
        try:
            self.runner.reload_weights = self._reload_guard
            if on_weight_change is not None:
                self._unsubscribe = on_weight_change(self._before_change)
                require(callable(self._unsubscribe), "activation loader did not register a change fence")
            self._hook = self.model.register_forward_pre_hook(self._forward)
            observed = self._measure()
            with self.lock:
                require(not self.retired and observed == self.weight_digest, "activation changed during bind")
                require(os.pwrite(self.fd, b"1", 0) == 1, "generation did not activate")
        except BaseException:
            self.close()
            raise

    def _measure(self):
        require(self.runner.get_model() is self.model, "worker replaced its loaded model")
        if self.read_activation is None:
            require(self.runner.lora_config is None and self.runner.vllm_config.lora_config is None
                    and getattr(self.runner, "lora_manager", None) is None,
                    "adapter-capable resident requires a trusted activation reader")
            checkpoint, adapters = self.checkpoint, ()
        else:
            checkpoint, adapters = self.read_activation(self.runner, self.model)
            require(checkpoint == self.checkpoint, "active base differs from the verified checkpoint")
        return loaded_weight_digest(checkpoint, adapters)

    def retire(self):
        with self.lock:
            self.retired = True
            if self.fd is not None:
                require(os.pwrite(self.fd, b"0", 0) == 1, "worker could not invalidate its generation")

    def _before_change(self, *args, **kwargs):
        # Both processes can observe retirement before a reload or adapter mutation can proceed.
        self.retire()
        raise ValueError("retire event state and start a fresh resident before changing weights")

    def _forward(self, module, inputs):
        self.current()

    def current(self):
        try:
            # A loader can hold its own lock while notifying us. Query it outside our marker lock.
            observed = self._measure()
            with self.lock:
                require(not self.retired and vars(self.runner).get("reload_weights") is self._reload_guard
                        and observed == self.weight_digest and os.pread(self.fd, 2, 0) == b"1",
                        "worker weight generation is retired or changed")
                return self.weight_digest
        except BaseException:
            self.retire()
            raise

    def receipt(self):
        stamp = os.fstat(self.fd)
        return dict(checkpoint_sha256=self.checkpoint, weight_digest=self.current(), worker_pid=self.pid,
                    worker_birth_ticks=self.birth, weight_generation=self.nonce,
                    marker_device=stamp.st_dev, marker_inode=stamp.st_ino)

    def close(self):
        try:
            self.retire()
        finally:
            with self.lock:
                if self.fd is not None:
                    os.close(self.fd)
                    self.fd = None
            if self._hook is not None:
                self._hook.remove()
            if callable(self._unsubscribe):
                unsubscribe, self._unsubscribe = self._unsubscribe, None
                unsubscribe()
            if vars(self.runner).get("reload_weights") is self._reload_guard:
                del self.runner.reload_weights


class ResidentWeights:
    """Check the worker-owned local marker even on the AsyncLLM thread at final publication."""

    def __init__(self, job, worker_receipt, *, checkpoint, expected):
        self.record = dict(worker_receipt)
        require(self.record["checkpoint_sha256"] == checkpoint and self.record["weight_digest"] == expected
                and type(self.record["worker_pid"]) is int and self.record["worker_pid"] > 0
                and re.fullmatch("[a-f0-9]{64}", expected), "worker does not hold the booked effective weights")
        self.path = marker(job, self.record["weight_generation"])
        self.current()

    def current(self):
        fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            st = os.fstat(fd)
            require(S_ISREG(st.st_mode) and st.st_size == 1
                    and (st.st_dev, st.st_ino) == (self.record["marker_device"], self.record["marker_inode"])
                    and birth_ticks(self.record["worker_pid"]) == self.record["worker_birth_ticks"]
                    and os.pread(fd, 2, 0) == b"1", "worker generation closed or replaced")
        finally:
            os.close(fd)
        return self.record["weight_digest"]


async def bind_resident_weights(business):
    """Use only the local collective RPC and the independently booked effective weight digest."""
    from .engine import call_worker
    expected = business.ctx.issue["weight_digest"]
    require(getattr(business, "weights", None) is None, "resident generation already bound")
    observation = await call_worker(business.engine, "bind_weight_generation", {})
    witness = ResidentWeights(business.ctx.job, observation, checkpoint=business.model_identity["files_sha256"],
                              expected=expected)
    business.weights = witness
    return witness
