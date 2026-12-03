"""Causal visual object/attention loop. No device, service, model loading or I/O."""
from __future__ import annotations
from dataclasses import dataclass, replace
import hashlib
import math
import time
from typing import Callable
import numpy as np

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Stamp:
    body: str
    session: str
    source: str
    epoch: str
    seq: int
    t: float
    clock: str
    width: int
    height: int

    @property
    def domain(self):
        return self.body, self.session, self.source, self.epoch, self.clock, self.width, self.height

    def check(self):
        if (not all(isinstance(x, str) and x for x in
                    (self.body, self.session, self.epoch, self.clock))
                or self.source not in ("camera", "synthetic")
                or type(self.seq) is not int or self.seq < 0
                or not math.isfinite(self.t) or self.t < 0
                or type(self.width) is not int or type(self.height) is not int
                or min(self.width, self.height) <= 0):
            raise ValueError("capture stamp")


@dataclass(frozen=True)
class GrayFrame:
    stamp: Stamp
    gray: np.ndarray

    def check(self):
        self.stamp.check()
        a = self.gray
        if (a.dtype != np.uint8 or a.ndim != 2 or min(a.shape) < 8
                or max(a.shape) > 320
                or abs(a.shape[1] / a.shape[0] - self.stamp.width / self.stamp.height) > .03):
            raise ValueError("analysis pixels")


@dataclass(frozen=True)
class Detection:
    box: Box
    class_index: int
    score: float
    source_stamp: Stamp


@dataclass(frozen=True)
class Alignment:
    detection: Detection
    measured_box: Box | None
    measurement_stamp: Stamp | None
    reason: str
    similarity: float | None = None


@dataclass(frozen=True)
class Evidence:
    value: object
    stamp: Stamp
    method: str


@dataclass(frozen=True)
class ObjectView:
    object_id: str
    visibility: str
    position: Evidence | None
    category: Evidence | None
    relation: Evidence | None = None


@dataclass(frozen=True)
class LocalView:
    parent_stamp: Stamp
    object_id: str | None
    crop: tuple[int, int, int, int]
    rgb: np.ndarray
    encoder_key: str
    resize: tuple[int, int] = (640, 640)


@dataclass(frozen=True)
class DetailResult:
    """Boxes are normalized within the actual crop; relations are optional explicit estimates."""
    view: LocalView
    detections: tuple[tuple[Box, int, float], ...]
    available_at: float
    relations: tuple[tuple[str, str], ...] = ()
    consumer_kind: str = "synthetic"
    model_calls: int = 0


def box_checked(box):
    if len(box) != 4 or any(not math.isfinite(float(v)) for v in box):
        raise ValueError("box")
    x, y, w, h = map(float, box)
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1 + 1e-8 or y + h > 1 + 1e-8:
        raise ValueError("normalized box")
    return x, y, w, h


def _rect(box, shape):
    x, y, w, h = box_checked(box)
    height, width = shape[:2]
    x0, y0 = int(math.floor(x * width)), int(math.floor(y * height))
    x1, y1 = min(width, int(math.ceil((x + w) * width))), min(height, int(math.ceil((y + h) * height)))
    return x0, y0, x1 - x0, y1 - y0


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0., min(ax + aw, bx + bw) - max(ax, bx)) * max(0., min(ay + ah, by + bh) - max(ay, by))
    return intersection / max(1e-12, aw * ah + bw * bh - intersection)



def match_boxes(left, right, *, threshold=.3, ambiguity=0.):
    """Maximum cardinality, then maximum IoU; geometrically ambiguous rows stay unmatched.

    A rectangular Hungarian assignment includes an unmatched dummy for every
    row. Forbidding each selected edge detects equally good (or near, when
    requested) alternatives. No class label or input-list ordering breaks ties.
    """
    left=[box_checked(x) for x in left]
    right=[box_checked(x) for x in right]
    if not left or not right:
        return [],set()
    scores=[[_iou(a,b) for b in right] for a in left]
    n,columns=len(left),len(right)
    bonus=min(n,columns)+1.
    def solve(forbidden=None, required_row=None):
        m=columns+n
        u,v,p,way=[0.]*(n+1),[0.]*(m+1),[0]*(m+1),[0]*(m+1)
        for row in range(1,n+1):
            p[0]=row
            j0=0
            minimum,used=[math.inf]*(m+1),[False]*(m+1)
            while True:
                used[j0]=True
                i0=p[j0]
                delta,j1=math.inf,0
                for col in range(1,m+1):
                    if used[col]:
                        continue
                    if col>columns:
                        cost=0.
                    elif scores[i0-1][col-1]<threshold or forbidden==(i0-1,col-1):
                        cost=1e6
                    else:
                        cost=-bonus-scores[i0-1][col-1]
                        if i0-1 == required_row:
                            cost-=1e6
                    current=cost-u[i0]-v[col]
                    if current<minimum[col]:
                        minimum[col],way[col]=current,j0
                    if minimum[col]<delta:
                        delta,j1=minimum[col],col
                for col in range(m+1):
                    if used[col]:
                        u[p[col]]+=delta
                        v[col]-=delta
                    else:
                        minimum[col]-=delta
                j0=j1
                if p[j0]==0:
                    break
            while True:
                j1=way[j0]
                p[j0]=p[j1]
                j0=j1
                if j0==0:
                    break
        return [(p[j]-1,j-1) for j in range(1,columns+1)
                if p[j] and scores[p[j]-1][j-1]>=threshold and forbidden!=(p[j]-1,j-1)]
    best=solve()
    best_score=sum(scores[i][j] for i,j in best)
    mapping=dict(best)
    ambiguous=set()
    for edge in best:
        alternative=solve(edge)
        if len(alternative)==len(best) and best_score-sum(scores[i][j] for i,j in alternative)<=ambiguity+1e-9:
            other=dict(alternative)
            ambiguous.update(i for i in set(mapping)|set(other) if mapping.get(i)!=other.get(i))
    # An unmatched row may enter another optimum that the first alternative
    # never selected (e.g. three indistinguishable detections for one track).
    for row in range(n):
        if row in mapping:
            continue
        alternative=solve(required_row=row)
        other=dict(alternative)
        if (row in other and len(alternative)==len(best)
                and best_score-sum(scores[i][j] for i,j in alternative)<=ambiguity+1e-9):
            ambiguous.update(i for i in set(mapping)|set(other) if mapping.get(i)!=other.get(i))
    return sorted((i,j) for i,j in best if i not in ambiguous),ambiguous



# Maximum centered float64 block: 4 MiB, plus at most 0.5 MiB indexed
# uint8 pixels. No full candidate-patch tensor or persistent cache is built.
_NCC_BLOCK_ELEMENTS = 1 << 19


def _ncc_scalar_score(template, norm, gray, cx, cy):
    # Keep da8006 arithmetic (including NumPy scalar promotion) for every score
    # that can decide the winner, competing peak, threshold or returned value.
    h, w = template.shape
    patch = gray[cy:cy+h, cx:cx+w].astype(np.float32)
    patch -= patch.mean()
    denominator = norm * float(np.linalg.norm(patch))
    return float(np.sum(template * patch) / denominator) if denominator > 1e-5 else -1.


def _ncc_candidates(template, norm, gray, xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    if not xs.size or not ys.size:
        return []
    # Small-patch measurements justify batching through 32x32 pixels. Larger
    # patches retain the original loop: extra float64 traffic can cost more
    # than its Python overhead. This dispatch changes no candidate or score.
    if template.size > 1024:
        xs, ys = xs.tolist(), ys.tolist()
        return [(_ncc_scalar_score(template, norm, gray, cx, cy), cx, cy)
                for cy in ys for cx in xs]
    cx, cy = np.meshgrid(xs, ys)
    cx, cy = cx.ravel(), cy.ravel()
    h, w = template.shape
    n, count = template.size, cx.size
    windows = np.lib.stride_tricks.sliding_window_view(gray, (h, w))
    t = template.astype(np.float64).ravel()
    # Conservative forward-error envelope for the old float32 mean, subtract,
    # product, sum, norm and division. uint8 inputs give |pixel| <= 255.
    # gamma deliberately assumes sequential reduction, not pairwise/BLAS gains.
    eps = np.finfo(np.float32).eps / 2
    gamma = (n+4)*eps / (1-(n+4)*eps)
    k = float(np.linalg.norm(t)) / norm
    centered_error = math.sqrt(n)*255*(gamma+2*eps)
    rounding = 8*k*gamma + 1e-8  # also covers the float64 screening reduction
    scores, lower, upper = np.empty(count), np.empty(count), np.empty(count)
    block = max(1, _NCC_BLOCK_ELEMENTS // n)
    for begin in range(0, count, block):
        end = min(count, begin+block)
        patches = windows[cy[begin:end], cx[begin:end]].astype(np.float64)
        flat = patches.reshape(end-begin, n)
        flat -= flat.mean(axis=1)[:, None]
        lengths = np.sqrt(np.einsum('ij,ij->i', flat, flat))
        numerator = np.einsum('ij,j->i', flat, t)
        nonzero = lengths > 0
        part = np.full(end-begin, -1.)
        part[nonzero] = numerator[nonzero] / (norm*lengths[nonzero])
        error = np.full(end-begin, rounding)
        error[nonzero] += 2*k*centered_error/lengths[nonzero]
        scores[begin:end] = part
        lower[begin:end], upper[begin:end] = part-error, part+error
        possible_small_denominator = norm*np.maximum(0., lengths-centered_error)*(1-2*gamma) <= 1e-5
        lower[begin:end][possible_small_denominator] = np.minimum(lower[begin:end][possible_small_denominator], -1.)
        upper[begin:end][possible_small_denominator] = np.maximum(upper[begin:end][possible_small_denominator], -1.)
        # A constant uint8 patch may center to a tiny constant after the old
        # float32 mean. Its old score is -1 or a bounded DC template residual.
        dc = abs(float(t.sum()))/(norm*math.sqrt(n)) + rounding
        lower[begin:end][~nonzero] = min(-1., -dc)
        upper[begin:end][~nonzero] = dc
    exact = np.zeros(count, dtype=bool)
    def refine(indices):
        for i in indices:
            if not exact[i]:
                scores[i] = _ncc_scalar_score(template, norm, gray, int(cx[i]), int(cy[i]))
                exact[i] = True
    # Every possible best/runner-up is scalar-refined. Close/tied/unstable
    # envelopes can deliberately fall back to all original scalar candidates.
    refine(np.flatnonzero(upper >= lower.max()))
    best = max(np.flatnonzero(exact), key=lambda i: (scores[i], cx[i], cy[i]))
    competitors = (np.abs(cx-cx[best]) > 2) | (np.abs(cy-cy[best]) > 2)
    if competitors.any():
        refine(np.flatnonzero(competitors & (upper >= lower[competitors].max())))
    return [(float(s), int(x), int(y)) for s, x, y in zip(scores, cx, cy)]


def align_detection(source: GrayFrame, current: GrayFrame, detection: Detection, *,
                    radius=16, max_gap=.5, similarity=.85, ambiguity_margin=.07) -> Alignment:
    """Measured translation by bounded NCC; low texture/duplicate peaks are unknown.

    This prototype measures translation, not scale/depth/pose. It deliberately
    does not replace the production LK tracker. A later optimized kernel must
    preserve this measurement contract and be compared against these cases.
    """
    source.check()
    current.check()
    box_checked(detection.box)
    def unknown(reason):
        return Alignment(detection, None, None, reason)
    if detection.source_stamp != source.stamp:
        return unknown("source_mismatch")
    if source.stamp.domain != current.stamp.domain or source.gray.shape != current.gray.shape:
        return unknown("capture_changed")
    if source.stamp == current.stamp:
        if not np.array_equal(source.gray, current.gray):
            return unknown("same_stamp_different_pixels")
        return Alignment(detection, detection.box, current.stamp, "same_capture", 1.)
    if current.stamp.seq <= source.stamp.seq or not 0 < current.stamp.t - source.stamp.t <= max_gap:
        return unknown("capture_order_or_gap")
    x, y, w, h = _rect(detection.box, source.gray.shape)
    if min(w, h) < 6:
        return unknown("small_patch")
    template = source.gray[y:y+h, x:x+w].astype(np.float32)
    template -= template.mean()
    norm = float(np.linalg.norm(template))
    if norm < 1e-5:
        return unknown("no_texture")
    height, width = current.gray.shape
    # All original translations are screened; only arithmetic is batched.
    candidates = _ncc_candidates(template, norm, current.gray,
        range(max(0, x-radius), min(width-w, x+radius)+1),
        range(max(0, y-radius), min(height-h, y+radius)+1))
    if not candidates:
        return unknown("outside_image")
    candidates.sort(reverse=True)
    best, bx, by = candidates[0]
    # Suppress only neighbouring translations of the same peak, not another matching object.
    competitors = [s for s, cx, cy in candidates if abs(cx-bx) > 2 or abs(cy-by) > 2]
    if best < similarity:
        return unknown("appearance_changed")
    if competitors and best - max(competitors) < ambiguity_margin:
        return unknown("ambiguous_match")
    measured = (bx/width, by/height, w/width, h/height)
    return Alignment(detection, measured, current.stamp, "ncc_translation", best)

def check_domain_switch(previous, stamp):
    stamp.check()
    if previous is not None:
        if previous.domain == stamp.domain:
            raise ValueError("capture domain is already active")
        if previous.body == stamp.body and previous.clock == stamp.clock and stamp.t < previous.t:
            raise ValueError("comparable capture clock regressed")


class ObjectState:
    """One RAM scene. IDs are local to a complete capture domain."""
    def __init__(self, max_objects=16, retention=2.):
        if not 1 <= max_objects <= 16:
            raise ValueError("object capacity")
        if not math.isfinite(retention) or retention <= 0:
            raise ValueError("retention")
        self.max_objects, self.retention = max_objects, retention
        self.frame = None
        self.objects = {}
        self.references = {}
        self.counter = 0
        self.revision = 0
        self.domain = None
        self.floor_stamp = None

    def begin_domain(self, stamp):
        """Called only by the capture owner, never automatically by arriving data."""
        check_domain_switch(self.frame.stamp if self.frame else self.floor_stamp, stamp)
        self.domain, self.floor_stamp = stamp.domain, stamp
        self.frame = None
        self.objects.clear()
        self.references.clear()
        self.counter = 0

    def _new_id(self, stamp):
        self.counter += 1
        prefix = hashlib.sha256(repr(stamp.domain).encode()).hexdigest()[:12]
        return prefix + ":" + str(self.counter)

    def snapshot(self):
        return tuple(self.objects.values())

    def advance(self, frame: GrayFrame, aligned=()):
        frame.check()
        if self.domain is not None and frame.stamp.domain != self.domain:
            raise ValueError("capture owner must explicitly begin a new domain")
        if self.floor_stamp is not None and (frame.stamp.seq < self.floor_stamp.seq or frame.stamp.t < self.floor_stamp.t):
            raise ValueError("capture precedes domain activation")
        if self.frame is not None and frame.stamp == self.frame.stamp:
            if not np.array_equal(frame.gray, self.frame.gray):
                raise ValueError("same capture has different pixels")
            return self.snapshot()
        if self.frame is not None and frame.stamp.domain == self.frame.stamp.domain:
            if frame.stamp.seq <= self.frame.stamp.seq or frame.stamp.t <= self.frame.stamp.t:
                raise ValueError("capture order")
        self.domain = frame.stamp.domain
        current = GrayFrame(frame.stamp, np.array(frame.gray, copy=True))
        current.gray.flags.writeable = False
        proposals = {}
        for key, view in tuple(self.objects.items()):
            if view.position and current.stamp.t - view.position.stamp.t > self.retention:
                del self.objects[key]
                self.references.pop(key, None)
                continue
            ref = self.references.get(key)
            if ref is not None and view.position is not None:
                proposals[key] = align_detection(ref,current,
                    Detection(view.position.value,0,1.,ref.stamp))
        # Independent trackers may converge on the same remaining physical patch.
        # Mark both identities unknown only for the same measured pixel rectangle.
        # Mere overlap or nested boxes can describe distinct targets.
        measured = [(key,m) for key,m in proposals.items() if m.measured_box is not None]
        conflicts = set()
        for i,(key,a) in enumerate(measured):
            for other,b in measured[i+1:]:
                if _rect(a.measured_box,current.gray.shape) == _rect(b.measured_box,current.gray.shape):
                    conflicts.update((key,other))
        for key,view in tuple(self.objects.items()):
            match = proposals.get(key)
            if match is None or match.measured_box is None or key in conflicts:
                self.objects[key] = replace(view,visibility="unknown")
            else:
                self.objects[key] = replace(view,visibility="observed",
                    position=Evidence(match.measured_box,current.stamp,match.reason))
                self.references[key] = current
        self.frame = current
        self.revision += 1
        self._incorporate(aligned)
        return self.snapshot()

    def _incorporate(self, aligned):
        if self.frame is None:
            raise ValueError("no capture")
        observations = []
        for item in aligned:
            d = item.detection
            d.source_stamp.check()
            if item.measured_box is None:
                continue
            if (item.measurement_stamp != self.frame.stamp or d.source_stamp.domain != self.frame.stamp.domain
                    or d.source_stamp.seq > self.frame.stamp.seq or d.source_stamp.t > self.frame.stamp.t):
                raise ValueError("measurement binding")
            box_checked(item.measured_box)
            if type(d.class_index) is not int or d.class_index < 0 or not 0 <= d.score <= 1:
                raise ValueError("category")
            observations.append(item)
        current = [(key,v) for key,v in self.objects.items() if v.visibility=="observed"
                   and v.position is not None and v.position.stamp==self.frame.stamp]
        pairs,ambiguous = match_boxes([x.measured_box for x in observations],
                                      [v.position.value for key,v in current],ambiguity=.1)
        assigned = {i:current[j][0] for i,j in pairs}
        # Sorting only controls creation IDs, never the assignment objective.
        order = sorted(range(len(observations)),key=lambda i:(
            observations[i].measured_box,observations[i].detection.class_index,
            observations[i].detection.score))
        for i in order:
            if i in ambiguous:
                continue
            item = observations[i]
            d = item.detection
            key = assigned.get(i)
            if key is None:
                if len(self.objects) >= self.max_objects:
                    continue
                key = self._new_id(self.frame.stamp)
                self.objects[key] = ObjectView(key,"observed",None,None)
            old = self.objects[key]
            category = old.category
            if category is None or (d.source_stamp.seq >= category.stamp.seq and d.source_stamp.t >= category.stamp.t):
                category = Evidence((d.class_index,float(d.score)),d.source_stamp,"detector")
            self.objects[key] = replace(old,visibility="observed",category=category,
                position=Evidence(item.measured_box,self.frame.stamp,item.reason))
            self.references[key] = self.frame

    def apply_detail(self, result: DetailResult, source: GrayFrame):
        """Apply an available result using original A pixels and measured A -> current alignment."""
        view = result.view
        if (self.frame is None or source.stamp != view.parent_stamp
                or source.stamp.domain != self.frame.stamp.domain
                or not math.isfinite(result.available_at)
                or result.available_at < source.stamp.t
                or result.available_at > self.frame.stamp.t):
            raise ValueError("detail availability or source")
        x, y, w, h = view.crop
        sw, sh = view.parent_stamp.width, view.parent_stamp.height
        aligned = []
        for box, category, score in result.detections:
            bx, by, bw, bh = box_checked(box)
            parent = ((x+bx*w)/sw, (y+by*h)/sh, bw*w/sw, bh*h/sh)
            detection = Detection(parent, category, score, view.parent_stamp)
            aligned.append(align_detection(source, self.frame, detection))
        self._incorporate(aligned)
        for object_id, held in result.relations:
            if object_id != view.object_id or held not in ("held", "not_held", "unknown"):
                raise ValueError("explicit relation binding")
            old = self.objects.get(object_id)
            if old is None:
                continue
            # Loss of a track does not turn an old relation estimate into a current one.
            if old.relation is None or (source.stamp.seq >= old.relation.stamp.seq
                                       and source.stamp.t >= old.relation.stamp.t):
                self.objects[object_id] = replace(old,
                    relation=Evidence(held, source.stamp, "explicit_relation_estimate"))
        return self.snapshot()


def make_local_view(rgb, stamp, box, *, object_id=None, encoder_key, resize=(640, 640)):
    stamp.check()
    if rgb.dtype != np.uint8 or rgb.shape != (stamp.height, stamp.width, 3):
        raise ValueError("original RGB capture dimensions")
    if not encoder_key or resize != (640, 640):
        raise ValueError("fixed detail preprocessing profile")
    crop = _rect(box, rgb.shape)
    x, y, w, h = crop
    pixels = np.array(rgb[y:y+h, x:x+w], copy=True)
    pixels.flags.writeable = False
    return LocalView(stamp, object_id, crop, pixels, encoder_key, resize)


def local_view_key(view):
    """Exact local cache identity, never a full-frame embedding substitute."""
    return (view.parent_stamp, view.object_id, view.crop, view.resize, view.encoder_key,
            hashlib.sha256(view.rgb.tobytes()).hexdigest())


class DetailBudget:
    def __init__(self, calls, pixels):
        if type(calls) is not int or type(pixels) is not int or calls < 0 or pixels < 0:
            raise ValueError("detail budget")
        self.call_cap, self.pixel_cap = calls, pixels
        self.calls = self.pixels = 0
        self.seconds = 0.
        self.model_calls = 0
        self.input_pixels = 0

    def available(self):
        return self.calls < self.call_cap and self.pixels + 640*640 <= self.pixel_cap

    def execute(self, view: LocalView, consumer: Callable):
        if view.resize != (640, 640) or not self.available():
            raise ValueError("detail budget exhausted")
        self.calls += 1
        self.pixels += 640*640
        self.input_pixels += view.crop[2] * view.crop[3]
        start = time.perf_counter()
        identity = local_view_key(view)
        # Actual model adapter counts attempts even when a forward raises.
        previous_model_calls = getattr(consumer, "model_calls", None)
        try:
            result = consumer(view)
            if not isinstance(result, DetailResult) or local_view_key(result.view) != identity:
                raise ValueError("consumer changed actual local view")
            if (not math.isfinite(result.available_at) or result.available_at < view.parent_stamp.t
                    or result.consumer_kind not in ("synthetic", "rtdetr")
                    or type(result.model_calls) is not int or result.model_calls < 0):
                raise ValueError("consumer result")
            if previous_model_calls is None:
                self.model_calls += result.model_calls
            return result
        finally:
            if previous_model_calls is not None:
                self.model_calls += max(0, consumer.model_calls - previous_model_calls)
            self.seconds += time.perf_counter() - start


class AdaptiveLoop:
    """Capture -> causal state/policy -> RGB consumer -> available, measured state feedback.

    A single synchronous consumer is used; simulated/device completion may be later
    than capture. Its result is not visible to the policy until a fresh capture
    at/after available_at. At most one unresolved result is retained.
    """
    def __init__(self, policy, consumer, encoder_key, budget):
        self.scene = ObjectState()
        self.policy, self.consumer, self.encoder_key, self.budget = policy, consumer, encoder_key, budget
        self.previous = None
        self.previous_rgb_digest = None
        self.last_result = None
        self.pending = None

    def begin_domain(self, stamp):
        """Explicit capture-owner transition; does not restore spent budget."""
        check_domain_switch(self.previous,stamp)
        scene_stamp = self.scene.frame.stamp if self.scene.frame else self.scene.floor_stamp
        if scene_stamp is not None:
            check_domain_switch(scene_stamp,stamp)
        policy_stamp = getattr(self.policy,"last_stamp",None)
        if policy_stamp is not None:
            check_domain_switch(policy_stamp,stamp)
        if not hasattr(self.policy,"begin_domain"):
            raise TypeError("policy lacks explicit domain transition")
        self.policy.begin_domain(stamp)
        self.scene.begin_domain(stamp)
        self.pending = None
        self.previous = None
        self.previous_rgb_digest = None
        self.last_result = None

    def tick(self, frame, rgb, *, aligned=(), relevance=None, features=None):
        frame.check()
        if rgb.dtype != np.uint8 or rgb.shape != (frame.stamp.height, frame.stamp.width, 3):
            raise ValueError("capture RGB dimensions")
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        if self.previous is not None and frame.stamp == self.previous:
            if not np.array_equal(frame.gray, self.scene.frame.gray) or digest != self.previous_rgb_digest:
                raise ValueError("duplicate capture pixels")
            return self.last_result
        views = self.scene.advance(frame, aligned)
        # Consume capture before invoking callbacks: a failed consumer is not replayed.
        self.previous, self.previous_rgb_digest = frame.stamp, digest
        self.last_result = {"stamp": frame.stamp, "objects": views,
                            "proposal": None, "detail_executed": False, "pending": False}
        before = self.budget.calls
        try:
            if self.pending is not None:
                actual, source = self.pending
                if source.stamp.domain != frame.stamp.domain:
                    self.pending = None
                elif actual.available_at <= frame.stamp.t:
                    self.pending = None
                    views = self.scene.apply_detail(actual, source)
            proposal = self.policy.step(views, frame.stamp, relevance or {},
                                        features or {}, self.budget, detail_busy=self.pending is not None)
            self.last_result["proposal"] = proposal
            if proposal is not None and self.budget.available() and self.pending is None:
                view = make_local_view(rgb, frame.stamp, proposal["roi"],
                    object_id=proposal.get("object_id"), encoder_key=self.encoder_key)
                actual = self.budget.execute(view, self.consumer)
                if actual.available_at <= frame.stamp.t:
                    views = self.scene.apply_detail(actual, self.scene.frame)
                else:
                    self.pending = (actual, self.scene.frame)
            self.last_result.update(objects=views, detail_executed=self.budget.calls > before,
                                    pending=self.pending is not None)
        except Exception as error:
            self.last_result.update(error=type(error).__name__,
                                    detail_executed=self.budget.calls > before)
            raise
        return self.last_result
