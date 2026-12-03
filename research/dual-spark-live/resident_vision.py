"""The live edge process keeps one vision tower for startup and all admitted LOOKs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import get_native_id
from time import monotonic_ns
from uuid import uuid4


from warmup_pattern import startup_image
WARM_SHA256 = "c46a431029e272a28da3d437cdadbbd3892d5e69b848a735b7a558181a3bcc83"


def put_once(path, data):
    """Publish complete original bytes once, including across a process crash."""
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        staging = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(staging, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            staging.unlink(missing_ok=True)


def save_once(path, record):
    data = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
    put_once(path, (data + "\n").encode("utf-8"))


class _Pair:
    """Time the two actual encode calls, including their synchronous return to CPU."""
    def __init__(self, resident, *, first_business=False):
        self.owner = resident
        self.profile = resident._tower.profile
        self.first_business = first_business
        self.calls = []
        self.sources = []
        self.started = monotonic_ns()

    def encode(self, image, budget):
        if not self.owner.guard():
            raise PermissionError("edge booking closed before pixel encode")
        i = len(self.calls)
        if i >= 2 or budget != self.owner.budgets[i] or get_native_id() != self.owner.worker_tid:
            raise ValueError("unexpected live crop order, budget or worker")
        rgb_hash = sha256(image.tobytes()).hexdigest()
        sample = dict(view=("coarse", "detail")[i], budget=budget, size=list(image.size))
        if self.first_business:
            if i == 0:
                save_once(self.owner.out / "first-business-intent.json", self.owner.identity)
            sample["different_pixels"] = rgb_hash != self.owner._warm_pixels[i]
        else:
            self.owner._warm_pixels.append(rgb_hash)
            sample["public_rgb_sha256"] = rgb_hash
        ix = (2 if self.first_business else 0) + i
        ident = self.owner.identity
        raw = dict(index=ix, phase="business" if self.first_business else "warm", view=sample["view"],
                   budget=budget, profile=ident["profile"], source_sha256=self.sources[i],
                   process={k: ident[k] for k in ("pid", "birth_ticks", "boot_id")},
                   tower_instance=ident["resident"], thread_id=ident["thread_id"])
        save_once(self.owner.out / f"call-{ix}-intent.json", dict(raw, intent_ns=monotonic_ns()))
        self.calls.append(sample)
        sample["start_ns"] = monotonic_ns()
        try:
            rows, metadata = self.owner._tower.encode(image, budget)
            end = monotonic_ns()
            if rows.device.type != "cpu" or tuple(rows.shape) != (metadata["rows"], 2816):
                raise ValueError("live encode did not return the registered rows on CPU")
            raw.update(end_ns=end, outcome="returned", pixel_sha256=metadata["pixel_sha256"],
                       payload_sha256=metadata["payload_sha256"])
            sample.update(end_ns=end, rows=metadata["rows"])
            return rows, metadata
        except BaseException as exc:
            raw.update(end_ns=None, outcome="failed", error=type(exc).__name__)
            raise
        finally:
            save_once(self.owner.out / f"call-{ix}-result.json", dict(raw, start_ns=sample["start_ns"]))

    def finish(self, kind, completed, error=None):
        end = monotonic_ns()
        returned = [sample for sample in self.calls if "rows" in sample]
        record = dict(**self.owner.identity, kind=kind, clock="monotonic_ns",
                      start_ns=self.started, end_ns=end, wall_ns=end - self.started,
                      status="complete" if completed else "interrupted", error=error,
                      attempted=len(self.calls), returned=len(returned), views=self.calls,
                      encode_sum_ns=sum(s["end_ns"] - s["start_ns"] for s in returned))
        if len(returned) == 2:
            record["encode_span_ns"] = returned[-1]["end_ns"] - returned[0]["start_ns"]
        record["wall_domain"] = ("admitted projection through serialization" if self.first_business else
                                 "public JPEG crop preparation through returned CPU rows")
        if self.first_business:
            record["equivalent_different_frame"] = completed and len(returned) == 2 and all(
                row["different_pixels"] and row["size"] == warm["size"] and row["rows"] == warm["rows"]
                for row, warm in zip(returned, self.owner._warm_views)
            )
        return record


class LiveEdgeVision:
    """One resident per edge startup. Construction completes the silent warmup before serving."""
    def __init__(self, model_dir, out, *, device, profile, budgets, guard):
        from station.context import valid_live_budgets

        if not valid_live_budgets(budgets, 1024):
            raise ValueError("unsupported pair of booked live projection budgets")
        self.guard = guard
        self.pid = os.getpid()
        self.budgets = tuple(budgets)
        self.out = Path(out)
        self.out.mkdir(mode=0o700)
        self._warm_pixels = []
        self._warm_views = []
        self._first = True
        self._closed = False
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-vision")
        self.identity = dict(resident=uuid4().hex, pid=self.pid,
                             boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                             birth_ticks=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
                             device=str(device), attention="sdpa", profile=dict(profile), budgets=list(budgets))
        try:
            save_once(self.out / "startup-once.json", self.identity)
            self._worker.submit(self._start, model_dir, device).result()
        except BaseException:
            self.close()
            raise

    def _start(self, model_dir, device):
        from PIL import Image
        from edge_tower import EdgeTower
        from look_frame import look_pair

        self.worker_tid = get_native_id()
        self.identity["thread_id"] = self.worker_tid
        if not self.guard():
            raise PermissionError("edge booking closed before model loading")
        load_started = monotonic_ns()
        self._tower = EdgeTower(model_dir, device=device, attention=self.identity["attention"])
        self.identity["load_ns"] = monotonic_ns() - load_started
        if not self.guard():
            raise PermissionError("edge booking closed during model loading")
        if asdict(self._tower.profile) != self.identity["profile"]:
            raise ValueError("loaded edge tower differs from the booked vision profile")
        raw = startup_image()
        if sha256(raw).hexdigest() != WARM_SHA256:
            raise ValueError("different fixed public startup image")
        pair = _Pair(self)
        try:
            images = look_pair(raw, {"x": .7, "y": .3, "zoom": 2})
            pair.sources = [sha256(images[role]).hexdigest() for role in ("coarse", "detail")]
            for view, budget in zip(("coarse", "detail"), self.budgets, strict=True):
                with Image.open(BytesIO(images[view])) as image:
                    # Nothing receives or retains the projected warmup rows.
                    pair.encode(image.convert("RGB"), budget)
        except BaseException as exc:
            record = pair.finish("silent-pixel-warmup", False, type(exc).__name__)
            save_once(self.out / "warmup.json", dict(record, public_file_sha256=WARM_SHA256))
            raise
        if not self.guard():
            record = pair.finish("silent-pixel-warmup", False, "booking closed")
            save_once(self.out / "warmup.json", dict(record, public_file_sha256=WARM_SHA256))
            raise PermissionError("edge booking closed during warmup")
        record = pair.finish("silent-pixel-warmup", True)
        self._warm_views = pair.calls
        save_once(self.out / "warmup.json", dict(record, public_file_sha256=WARM_SHA256))

    def project(self, scope, ref, record, current, *, admitted_record, budgets):
        if (self._closed or self.pid != os.getpid() or tuple(budgets) != self.budgets
                or any(type(budget) is not int for budget in budgets)):
            raise ValueError("live edge resident or projection budgets changed")
        if get_native_id() == self.worker_tid:
            raise RuntimeError("projection must be submitted by its owner")
        return self._worker.submit(self._project, scope, ref, record, current, admitted_record).result()

    def _project(self, scope, ref, record, current, admitted_record):
        from live_projection import edge_projection

        meter = _Pair(self, first_business=True) if self._first else None
        tower = meter if self._first else self._tower
        def admitted(local_scope, local_ref):
            original = admitted_record(local_scope, local_ref)
            if meter is not None:
                meter.sources = [part["sha256"] for part in original["imageInput"]["images"]]
            return original
        error = None
        try:
            return edge_projection(scope, ref, record, current, admitted_record=admitted,
                                   tower=tower, budgets=self.budgets)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            # A rejected or expired LOOK that never reached the pixels does not consume the sample.
            if meter is not None and meter.calls:
                self._first = False
                result = meter.finish("first-business-projection", error is None, error)
                save_once(self.out / "first-business.json", result)

    def close(self):
        if not self._closed:
            self._closed = True
            self._worker.shutdown(wait=True, cancel_futures=True)
            self._tower = None
