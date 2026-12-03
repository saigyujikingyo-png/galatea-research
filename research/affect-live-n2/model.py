"""Independent PyTorch arithmetic for CONTRACT.md; no Host or producer implementation."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn

_units_spec = importlib.util.spec_from_file_location("_n2_input_units", Path(__file__).with_name("input_units.py"))
U = importlib.util.module_from_spec(_units_spec)
_units_spec.loader.exec_module(U)
INPUT_UNITS = U.INPUT_UNITS

GROUPS = {"native19": 19, "B12": 12, "D6": 6, "E64": 64}
HEADS = ("p1_10", "p1_30", "p1_120", "p2_10", "p2_30", "p2_120", "p3_next")
HOST_HEADS = (1, 4, 6)
TAU_MIN, TAU_MAX = 5000.0, 1800000.0
FORMAT = "affect-live-n2"
PRIOR_FORMAT = "affect-live-n2-prior-v1"
MEASUREMENT_PROFILE = "source-sample-v1"
MEASUREMENT_WINDOW = 256
TASK_FEEDBACK_PROFILE = "observed-task-v1"
TASK_SOURCE_VERSION = "core-task-feedback/1"
TRANSITION_PROFILE = "rms-bounded-v1"
UPDATE_INITIALIZATION = "chrono-4-32-v1"
WRITE_PROFILE = "source-time-split-v1"
PHYSIOLOGY_PROFILE, AMBIENT_PROFILE = "P16-v1", "A12-v1"
VISUAL_PROFILE, VISUAL_SOURCE = "V12-frame-v1", "edge-visual-features/1"
PHYSIOLOGY_VALUE_ABLATION = "zero-v1"
PHYSIOLOGY_SOURCE, AMBIENT_SOURCE = "core-physiology/1", "ambient-attention/1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value, minimum=None):
    require(type(value) in (int, float) and math.isfinite(value)
            and (minimum is None or value >= minimum), "FINITE_NUMBER")
    return value


def fields(value, names):
    require(isinstance(value, dict) and set(value) == set(names), "FIELDS")


def text(value, limit):
    require(isinstance(value, str) and 0 < len(value.encode("utf8")) <= limit, "SOURCE_STRING")


def digest(value):
    require(isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value), "SHA256")
    return value


def e64_source_version(binding):
    fields(binding, ("modelSha256", "preprocessVersion", "language"))
    digest(binding["modelSha256"])
    text(binding["preprocessVersion"], 128)
    require(binding["language"] in ("zh", "ja", "en"), "E64_LANGUAGE")
    ordered = {k: binding[k] for k in ("modelSha256", "preprocessVersion", "language")}
    return "e64-nolex-v1:" + hashlib.sha256(json.dumps(ordered, ensure_ascii=False,
        separators=(",", ":")).encode("utf8")).hexdigest()


def group_dimensions(task_feedback_profile=None, physiology_profile=None, ambient_profile=None, visual_profile=None):
    require(task_feedback_profile in (None, TASK_FEEDBACK_PROFILE), "TASK_FEEDBACK_PROFILE")
    require(physiology_profile in (None, PHYSIOLOGY_PROFILE), "PHYSIOLOGY_PROFILE")
    require(ambient_profile in (None, AMBIENT_PROFILE), "AMBIENT_PROFILE")
    require(visual_profile in (None, VISUAL_PROFILE), "VISUAL_PROFILE")
    return {**GROUPS, **({"T15": 15} if task_feedback_profile else {}),
            **({"P16": 16} if physiology_profile else {}), **({"A12": 12} if ambient_profile else {}), **({"V12": 12} if visual_profile else {})}


def validate_sources(versions, binding, task_feedback_profile=None, physiology_profile=None, ambient_profile=None, visual_profile=None):
    fields(versions, group_dimensions(task_feedback_profile, physiology_profile, ambient_profile, visual_profile))
    if task_feedback_profile is not None:
        require(versions["T15"] == TASK_SOURCE_VERSION, "TASK_SOURCE_VERSION")
    if physiology_profile is not None:
        require(versions["P16"] == PHYSIOLOGY_SOURCE, "PHYSIOLOGY_SOURCE")
    if ambient_profile is not None:
        require(versions["A12"] == AMBIENT_SOURCE, "AMBIENT_SOURCE")
    if visual_profile is not None:
        require(versions["V12"] == VISUAL_SOURCE, "VISUAL_SOURCE")
    for value in versions.values():
        text(value, 256)
    if binding is not None:
        require(versions["E64"] == e64_source_version(binding), "E64_BINDING")


def validate_readout_baseline(baseline):
    fields(baseline, ("estimator", "probabilities", "trainManifestSha256", "labelRuleSha256"))
    require(baseline["estimator"] == "scene-macro-known-v1", "PRIOR_ESTIMATOR")
    values = baseline["probabilities"]
    require(isinstance(values, list) and len(values) == 7, "PRIOR_DIMENSION")
    for value in values:
        require(0 <= finite(value) <= 1, "PRIOR_RANGE")
    digest(baseline["trainManifestSha256"]); digest(baseline["labelRuleSha256"])
    return baseline


def prior_bias(baseline):
    validate_readout_baseline(baseline)
    values = []
    for probability in baseline["probabilities"]:
        q = max(1e-6, min(1-1e-6, probability))
        # Canonical FP32 bias is shared by training, export, and the native loader.
        values.append(struct.unpack('<f', struct.pack('<f', math.log(q)-math.log1p(-q)))[0])
    return values


def validate_prior_buffer(model):
    baseline = model.config.get("readoutBaseline")
    if baseline is not None:
        expected = prior_bias(baseline)
        actual = model.heads.bias.detach().cpu().reshape(-1).tolist()
        require(actual == expected and struct.pack('<7f', *actual) == struct.pack('<7f', *expected), "PRIOR_BIAS")


def validate_config(config):
    names = ("hidden", "projection", "layers", "gainMode", "sourceVersions", "e64Binding")
    fields(config, names + tuple(k for k in ("readoutBaseline", "measurementProfile", "inputUnits", "taskFeedbackProfile", "transitionProfile", "updateInitialization", "writeProfile", "physiologyProfile", "physiologyMaxAgeMs", "ambientProfile", "visualProfile", "physiologyValueAblation") if isinstance(config, dict) and k in config))
    require(("physiologyProfile" in config) == ("physiologyMaxAgeMs" in config), "PHYSIOLOGY_FRESHNESS")
    if "physiologyProfile" in config:
        require(config["physiologyMaxAgeMs"] == 30000, "PHYSIOLOGY_FRESHNESS")
    if "physiologyValueAblation" in config:
        require(config["physiologyValueAblation"] == PHYSIOLOGY_VALUE_ABLATION
                and config.get("physiologyProfile") == PHYSIOLOGY_PROFILE, "PHYSIOLOGY_VALUE_ABLATION")
    if "physiologyProfile" in config or "ambientProfile" in config or "visualProfile" in config:
        require(config.get("measurementProfile") == MEASUREMENT_PROFILE, "OWNER_MEASUREMENT_PROFILE")
    if "measurementProfile" in config:
        require(config["measurementProfile"] == MEASUREMENT_PROFILE, "MEASUREMENT_PROFILE")
    if "inputUnits" in config:
        require(config["inputUnits"] == INPUT_UNITS, "INPUT_UNITS")
    for key, expected in (("taskFeedbackProfile", TASK_FEEDBACK_PROFILE), ("transitionProfile", TRANSITION_PROFILE),
                          ("updateInitialization", UPDATE_INITIALIZATION), ("writeProfile", WRITE_PROFILE),
                          ("physiologyProfile", PHYSIOLOGY_PROFILE), ("ambientProfile", AMBIENT_PROFILE), ("visualProfile", VISUAL_PROFILE)):
        if key in config:
            require(config[key] == expected, key.upper())
    if "writeProfile" in config:
        require(config.get("layers") == 1 and type(config.get("hidden")) is int
                and config["hidden"] >= 2 and config["hidden"] % 2 == 0
                and config.get("taskFeedbackProfile") == TASK_FEEDBACK_PROFILE
                and config.get("measurementProfile") == MEASUREMENT_PROFILE, "WRITE_PROFILE_SHAPE")
    if "readoutBaseline" in config:
        validate_readout_baseline(config["readoutBaseline"])
    for key, upper in (("hidden", 1024), ("projection", 512), ("layers", 2)):
        require(type(config[key]) is int and 1 <= config[key] <= upper, "MODEL_SHAPE")
    require(config["gainMode"] in ("fixed", "learned"), "GAIN_MODE")
    validate_sources(config["sourceVersions"], config["e64Binding"], config.get("taskFeedbackProfile"),
                     config.get("physiologyProfile"), config.get("ambientProfile"), config.get("visualProfile"))
    return config


def phi(ms):
    return min(1.0, math.log1p(finite(ms, 0) / 1000.0) / math.log1p(3600.0))


def validate_event(event, versions, binding, measurement_profile=None, task_feedback_profile=None,
                   physiology_profile=None, ambient_profile=None, visual_profile=None):
    require(measurement_profile in (None, MEASUREMENT_PROFILE), "MEASUREMENT_PROFILE")
    require((physiology_profile is None and ambient_profile is None and visual_profile is None) or measurement_profile == MEASUREMENT_PROFILE,
            "OWNER_MEASUREMENT_PROFILE")
    fields(event, ("arrivalMs", "externalStimulus", "groups"))
    finite(event["arrivalMs"], 0)
    require(type(event["externalStimulus"]) is bool, "EXTERNAL_FLAG")
    groups = event["groups"]; dimensions = group_dimensions(task_feedback_profile, physiology_profile, ambient_profile, visual_profile)
    require(isinstance(groups, dict) and 0 < len(groups) <= len(dimensions) and set(groups) <= dimensions.keys(), "GROUPS")
    require(not event["externalStimulus"] or not set(groups) <= {"P16", "A12", "V12"}, "INTERNAL_STIMULUS")
    for name, group in groups.items():
        require(name != "E64" or binding is not None, "E64_DISABLED")
        measured = measurement_profile is not None and name in ("B12", "D6", "P16", "A12", "V12")
        fields(group, ("sourceVersion", "values", "mask", "ageMs") + (("measurement",) if measured else ()))
        if measured:
            validate_measurement(group["measurement"])
        require(group["sourceVersion"] == versions[name], "EVENT_SOURCE")
        require(isinstance(group["values"], list) and isinstance(group["mask"], list)
                and len(group["values"]) == len(group["mask"]) == dimensions[name], "GROUP_DIMENSION")
        for value in group["values"]:
            finite(value)
        require(all(type(x) is bool for x in group["mask"]), "MASK")
        if name in ("P16", "A12"):
            owner_values(name, group["values"], group["mask"])
        if name == "V12":
            visual_values(group["values"], group["mask"])
        if group["ageMs"] is not None:
            finite(group["ageMs"], 0)
    return event


def validate_measurement(value):
    fields(value, ("sourceEpoch", "sampleSeq"))
    text(value["sourceEpoch"], 128)
    seq = value["sampleSeq"]
    require(type(seq) in (int, float) and math.isfinite(seq) and 0 <= seq <= 2**53-1
            and int(seq) == seq, "MEASUREMENT_SEQUENCE")


@dataclass(frozen=True)
class MeasurementWindow:
    source_epoch: str
    high: int
    seen: int
    samples: tuple


def align_measurements(event, windows):
    """Causal bounded metadata filter shared by read and the training compiler.

    Full event/source validation belongs to validate_event. No age-derived identity,
    reordering, gain change, or tensor operation occurs here. Inputs are not mutated.
    """
    groups, updated, reports = {}, dict(windows), []
    for name in (*GROUPS, "T15", "P16", "A12", "V12"):
        if name not in event["groups"]:
            continue
        group = event["groups"][name]
        if name not in ("B12", "D6", "P16", "A12", "V12"):
            groups[name] = group
            continue
        identity = group["measurement"]
        validate_measurement(identity)
        epoch, seq = identity["sourceEpoch"], int(identity["sampleSeq"])
        old = updated.get(name)
        require(old is None or old.source_epoch == epoch, "MEASUREMENT_EPOCH")
        status = "new"
        payload = (tuple(group["values"]), tuple(group["mask"]))
        if old is not None and old.high-seq >= MEASUREMENT_WINDOW:
            status = "out_of_window"
        elif old is not None and seq <= old.high and old.seen & (1 << (old.high-seq)):
            prior = next((values, mask) for key, values, mask in old.samples if key == seq)
            require(payload == prior, "MEASUREMENT_CONFLICT")
            status = "duplicate"
        else:
            high = seq if old is None else max(seq, old.high)
            shift = MEASUREMENT_WINDOW if old is None else high-old.high
            bits = 0 if old is None or shift >= MEASUREMENT_WINDOW else old.seen << shift
            seen = (bits | (1 << (high-seq))) & ((1 << MEASUREMENT_WINDOW)-1)
            samples = [] if old is None else [row for row in old.samples if high-row[0] < MEASUREMENT_WINDOW]
            samples.append((seq, *payload))
            updated[name] = MeasurementWindow(epoch, high, seen, tuple(samples))
            groups[name] = {k: group[k] for k in ("sourceVersion", "values", "mask", "ageMs")}
        reports.append({"group": name, "sourceEpoch": epoch, "sampleSeq": seq,
                        "arrivalMs": event["arrivalMs"], "ageMs": group["ageMs"], "status": status})
    accepted = {"arrivalMs": event["arrivalMs"], "externalStimulus": event["externalStimulus"], "groups": groups} if groups else None
    return accepted, updated, tuple(reports)


def owner_values(name, values, mask):
    require(name in ("P16", "A12") and len(values) == len(mask) == (16 if name == "P16" else 12), "OWNER_DIMENSION")
    result = []
    for i, (v, known) in enumerate(zip(values, mask, strict=True)):
        finite(v); require(type(known) is bool, "MASK")
        if not known:
            result.append(0.0); continue
        maximum = (86400 if i == 6 else 43200 if i in (7, 9, 11) else 200000 if i == 10 else None) if name == "P16" else None
        if maximum is not None:
            require(v >= 0, "OWNER_RANGE"); result.append(min(1.0, math.log1p(v)/math.log1p(maximum)))
        elif name == "P16" and i in (2, 3):
            require(-1 <= v <= 1, "OWNER_RANGE"); result.append(v)
        else:
            require(0 <= v <= 1 and (name != "P16" or i < 12 or v in (0, 1)), "OWNER_RANGE"); result.append(v)
    return result


def visual_values(values, mask):
    require(len(values) == len(mask) == 12, "VISUAL_DIMENSION")
    result = []
    for i, (value, known) in enumerate(zip(values, mask, strict=True)):
        finite(value); require(type(known) is bool, "MASK")
        if not known:
            result.append(0.0); continue
        require((-1 if 7 <= i <= 10 else 0) <= value <= 1, "VISUAL_RANGE")
        result.append(value)
    return result


def encode_group(group, *, name=None, input_units=None):
    require(input_units in (None, INPUT_UNITS), "INPUT_UNITS")
    values, mask = group["values"], group["mask"]
    age = group["ageMs"]
    encoded = (visual_values(values, mask) if name == "V12" else
               owner_values(name, values, mask) if name in ("P16", "A12") else
               [v if m else 0.0 for v, m in zip(values, mask, strict=True)] if input_units is None
               else U.scale_masked_values(name, values, mask))
    return (encoded + [float(m) for m in mask] + [phi(age) if age is not None else 0.0, float(age is not None)])


def tensor_layout(config):
    validate_config(config)
    h, d, layers = config["hidden"], config["projection"], config["layers"]
    result, offset = [], 0
    def add(name, shape):
        nonlocal offset
        length = math.prod(shape)
        result.append({"name": name, "shape": shape, "offset": offset, "length": length})
        offset += length
    for group, n in group_dimensions(config.get("taskFeedbackProfile"), config.get("physiologyProfile"), config.get("ambientProfile"), config.get("visualProfile")).items():
        prefix = "groups." + group + "."
        for name, shape in (("weight", [d, 2*n+2]), ("bias", [d]), ("missing", [d])):
            add(prefix+name, shape)
        if config["gainMode"] == "learned":
            for name, size in (("gainProjection", d), ("gainHidden", h), ("gainAgeKnown", 1),
                               ("gainObservedFraction", 1), ("gainBias", 1)):
                add(prefix+name, [size])
    add("gap.weight", [d, 1]); add("gap.bias", [d])
    for layer in range(layers):
        prefix = f"layers.{layer}."
        for name, shape in (("weight_ih", [3*h, d if layer == 0 else h]), ("weight_hh", [3*h, h]),
                            ("bias_ih", [3*h]), ("bias_hh", [3*h]), ("tauMs", [h])):
            add(prefix+name, shape)
    add("heads.weight", [7, h]); add("heads.bias", [7])
    return result


class GroupProjection(nn.Module):
    def __init__(self, size, projection, hidden, learned):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(projection, 2*size+2))
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(projection))
        self.missing = nn.Parameter(torch.zeros(projection))
        if learned:
            # No RNG consumption: all shared fixed/learned parameters start identically.
            for name, n in (("gainProjection", projection), ("gainHidden", hidden),
                            ("gainAgeKnown", 1), ("gainObservedFraction", 1), ("gainBias", 1)):
                setattr(self, name, nn.Parameter(torch.zeros(n)))


@dataclass(frozen=True)
class Session:
    hidden: tuple
    at_ms: float
    last_event_ms: float
    last_external_ms: float
    measurements: dict | None = None
    measurement_reports: tuple | None = None
    source_arrivals: dict | None = None


def source_write_timing(event, prior, *, physiology_profile=None, ambient_profile=None, visual_profile=None):
    """RAM arrival clocks after original sample dedup; no inferred sample time."""
    now = finite(event["arrivalMs"], 0)
    next_times, elapsed, initial = dict(prior), 0.0, "T15" in event["groups"]
    continuous = group_dimensions(None, physiology_profile, ambient_profile, visual_profile)
    for name in continuous:
        if name not in event["groups"]:
            continue
        if name not in prior:
            initial = True
        else:
            elapsed += finite(now-prior[name], 0)/len(continuous)
        next_times[name] = now
    return elapsed, initial, next_times


def bounded_projection(value):
    """Smooth radial RMS bound, no clipping, centering, parameters or fitted statistics."""
    # This algebraic scaling cancels exactly; detach prevents differentiating its arbitrary max tie.
    scale = value.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
    scaled = value / scale
    return scaled / torch.sqrt(scale.reciprocal().square() + scaled.square().mean(dim=-1, keepdim=True))


class LiveN2(nn.Module):
    def __init__(self, config, tau_init_ms=30000.0):
        super().__init__()
        validate_config(config)
        require(TAU_MIN < finite(tau_init_ms) < TAU_MAX, "TAU_INIT")
        self.config = json.loads(json.dumps(config))
        self.hidden, self.projection = config["hidden"], config["projection"]
        self.learned = config["gainMode"] == "learned"
        self.group_dimensions = group_dimensions(config.get("taskFeedbackProfile"), config.get("physiologyProfile"), config.get("ambientProfile"), config.get("visualProfile"))
        self.groups = nn.ModuleDict({name: GroupProjection(n, self.projection, self.hidden, self.learned)
                                     for name, n in self.group_dimensions.items()})
        self.gap = nn.Linear(1, self.projection)
        self.cells = nn.ModuleList(nn.GRUCell(self.projection if i == 0 else self.hidden, self.hidden)
                                   for i in range(config["layers"]))
        ratio = (tau_init_ms-TAU_MIN)/(TAU_MAX-TAU_MIN)
        self.taus = nn.ParameterList(nn.Parameter(torch.full((self.hidden,), math.log(ratio/(1-ratio))))
                                    for _ in self.cells)
        self.heads = nn.Linear(self.hidden, 7)
        if "readoutBaseline" in self.config:
            # Construct the same Linear first: non-bias initialization and RNG stay paired.
            del self.heads.bias
            self.heads.register_buffer("bias", torch.tensor(prior_bias(self.config["readoutBaseline"]),
                                                          dtype=self.heads.weight.dtype))
        # Training-only initialization, after all ordinary parameter construction/RNG draws.
        # The native artifact needs no initialization tag: it stores the learned biases.
        if config.get("updateInitialization") == UPDATE_INITIALIZATION:
            with torch.no_grad():
                horizons = [4 * 8 ** (i / max(self.hidden - 1, 1)) for i in range(self.hidden)]
                for cell in self.cells:
                    cell.bias_ih[self.hidden:2*self.hidden].copy_(torch.tensor(
                        [math.log(t - 1) for t in horizons], dtype=cell.bias_ih.dtype))
                    cell.bias_hh[self.hidden:2*self.hidden].zero_()
        self._native_tau = False

    def tau_ms(self, layer):
        # Loaded native artifacts hold exact exported tau, not a lossy inverse sigmoid.
        return self.taus[layer] if self._native_tau else TAU_MIN+(TAU_MAX-TAU_MIN)*torch.sigmoid(self.taus[layer])

    def initial_hidden(self, batch):
        p = next(self.parameters())
        return tuple(torch.zeros((batch, self.hidden), device=p.device, dtype=p.dtype) for _ in self.cells)

    def decay(self, hidden, elapsed_ms):
        return tuple(h*torch.exp(-elapsed_ms[:, None]/self.tau_ms(i)) for i, h in enumerate(hidden))

    def event_batch(self, hidden, groups, elapsed_ms, gaps, valid, *, source_dt=None, source_initial=None):
        split = self.config.get("writeProfile") == WRITE_PROFILE
        if split:
            require(source_dt is not None and source_initial is not None
                    and source_dt.shape == valid.shape and source_initial.shape == valid.shape
                    and source_initial.dtype == torch.bool
                    and bool(torch.isfinite(source_dt).all()) and bool((source_dt >= 0).all()), "SOURCE_WRITE_TIMING")
        else:
            require(source_dt is None and source_initial is None, "UNEXPECTED_WRITE_TIMING")
        old = self.decay(hidden, elapsed_ms)
        total = torch.zeros((old[-1].shape[0], self.projection), device=old[-1].device, dtype=old[-1].dtype)
        gains = []
        for name, n in self.group_dimensions.items():
            x, present = groups[name]
            if name == "P16" and self.config.get("physiologyValueAblation") == PHYSIOLOGY_VALUE_ABLATION:
                x = torch.cat((torch.zeros_like(x[:, :n]), x[:, n:]), dim=-1)
            group = self.groups[name]
            projected = torch.nn.functional.linear(x, group.weight, group.bias)
            if self.learned:
                logit = (projected @ group.gainProjection + old[-1] @ group.gainHidden
                         + x[:, -1]*group.gainAgeKnown[0]
                         + x[:, n:2*n].mean(dim=1)*group.gainObservedFraction[0] + group.gainBias[0])
                gain = 2*torch.sigmoid(logit)
            else:
                gain = torch.ones_like(x[:, 0])
            total = total + torch.where(present[:, None], gain[:, None]*projected, group.missing[None, :])
            gains.append(torch.where(present & valid, gain, torch.zeros_like(gain)))
        total = total + self.gap(gaps[:, None])
        if self.config.get("transitionProfile") == TRANSITION_PROFILE:
            total = bounded_projection(total)
        updated = []
        for i, cell in enumerate(self.cells):
            cell_input = total if i == 0 else updated[-1]
            value = cell(cell_input, old[i])
            if split:
                # Ordinary GRU output stays exact for fast and initial/T15 writes.
                gi = torch.nn.functional.linear(cell_input, cell.weight_ih, cell.bias_ih)
                gh = torch.nn.functional.linear(old[i], cell.weight_hh, cell.bias_hh)
                ir, iz, inn = gi.chunk(3, 1); hr, hz, hn = gh.chunk(3, 1)
                z = torch.sigmoid(iz+hz)
                candidate = torch.tanh(inn+torch.sigmoid(ir+hr)*hn)
                half = self.hidden//2
                amount = -torch.expm1(-(1-z[:, :half])*source_dt[:, None]/self.tau_ms(i)[:half])
                slow = old[i][:, :half]+amount*(candidate[:, :half]-old[i][:, :half])
                instant = source_initial | groups["T15"][1]
                value = torch.cat((torch.where(instant[:, None], value[:, :half], slow), value[:, half:]), dim=1)
            updated.append(torch.where(valid[:, None], value, hidden[i]))
        return tuple(updated), torch.stack(gains, dim=1)

    def start(self, start_ms):
        finite(start_ms, 0)
        aligned = "measurementProfile" in self.config
        return Session(self.initial_hidden(1), start_ms, start_ms, start_ms,
                       {} if aligned else None, () if aligned else None,
                       {} if self.config.get("writeProfile") == WRITE_PROFILE else None)

    def read(self, session, to_ms, events):
        """Strict valid-input numerical API. TS owns the permanent Host fallback policy."""
        finite(to_ms, session.at_ms)
        require(isinstance(events, list), "EVENTS")
        p = next(self.parameters())
        hidden, at, last_event, external = session.hidden, session.at_ms, session.last_event_ms, session.last_external_ms
        profile = self.config.get("measurementProfile")
        windows, reports, last_arrival = session.measurements, [], at
        require(profile is None or (windows is not None and len(events) <= 256), "MEASUREMENT_SESSION")
        arrivals = session.source_arrivals
        split = self.config.get("writeProfile") == WRITE_PROFILE
        require(not split or arrivals is not None, "SOURCE_WRITE_SESSION")
        diagnostics = []
        for event in events:
            validate_event(event, self.config["sourceVersions"], self.config["e64Binding"], profile, self.config.get("taskFeedbackProfile"),
                           self.config.get("physiologyProfile"), self.config.get("ambientProfile"), self.config.get("visualProfile"))
            now = finite(event["arrivalMs"], last_arrival)
            require(now <= to_ms, "FUTURE_EVENT")
            last_arrival = now
            if profile is not None:
                event, windows, event_reports = align_measurements(event, windows)
                reports.extend(event_reports)
                if event is None:
                    continue
            groups = {}
            for name, n in self.group_dimensions.items():
                group = event["groups"].get(name)
                x = encode_group(group, name=name, input_units=self.config.get("inputUnits")) if group is not None else [0.0]*(2*n+2)
                groups[name] = (torch.tensor([x], device=p.device, dtype=p.dtype),
                                torch.tensor([group is not None], device=p.device))
            timing = {}
            if split:
                dt, initial, arrivals = source_write_timing(event, arrivals,
                    physiology_profile=self.config.get("physiologyProfile"), ambient_profile=self.config.get("ambientProfile"),
                    visual_profile=self.config.get("visualProfile"))
                timing = {"source_dt": torch.tensor([dt], device=p.device, dtype=p.dtype),
                          "source_initial": torch.tensor([initial], device=p.device, dtype=torch.bool)}
            hidden, gain = self.event_batch(hidden, groups,
                torch.tensor([now-at], device=p.device, dtype=p.dtype),
                torch.tensor([phi(now-last_event)], device=p.device, dtype=p.dtype),
                torch.ones(1, device=p.device, dtype=torch.bool), **timing)
            diagnostics.append(gain)
            at = last_event = now
            if event["externalStimulus"]:
                external = now
        hidden = self.decay(hidden, torch.tensor([to_ms-at], device=p.device, dtype=p.dtype))
        require(all(bool(torch.isfinite(h).all()) for h in hidden), "NONFINITE_HIDDEN")
        state = Session(hidden, to_ms, last_event, external, windows,
                        tuple(reports) if profile is not None else None, arrivals)
        return state, self.readout(state), diagnostics

    def readout(self, session):
        a = torch.nn.functional.linear(session.hidden[-1], self.heads.weight)
        predictions = torch.sigmoid(a+self.heads.bias)
        # clamp before expm1 to avoid overflow in the unused negative branch.
        raw = predictions * -torch.expm1(-a.clamp_min(0))
        quiet = session.at_ms-session.last_external_ms
        cap = 1.0 if quiet <= 120000 else 0.0 if quiet >= 600000 else (600000-quiet)/480000
        excess = raw[:, HOST_HEADS].clamp_max(cap)
        modulation = torch.stack((torch.full_like(excess[:, 0], .5), torch.full_like(excess[:, 0], .5),
                                  .5-.2*excess[:, 0], .5-.2*excess[:, 1], .5+.2*excess[:, 2]), dim=1)
        require(bool(torch.isfinite(predictions).all()) and bool(torch.isfinite(raw).all()), "NONFINITE_READOUT")
        return {"probabilities": predictions, "excessRaw": raw, "excess": excess,
                "modulation": modulation, "lastExternalMs": session.last_external_ms}

    def chunks(self, batch, chunk_points, counters=None, budget=None):
        hidden = self.initial_hidden(batch["y"].shape[0])
        for begin in range(0, batch["y"].shape[1], chunk_points):
            logits = []
            for at in range(begin, min(begin+chunk_points, batch["y"].shape[1])):
                if budget:
                    budget()
                for event, count in enumerate(batch["eventCounts"][at]):
                    if not count:
                        continue
                    groups = {name: (batch["groups"][name][:, at, event], batch["present"][name][:, at, event])
                              for name in self.group_dimensions}
                    hidden, _ = self.event_batch(hidden, groups, batch["eventDt"][:, at, event],
                                                  batch["gap"][:, at, event], batch["eventValid"][:, at, event],
                                                  **self.batch_write_timing(batch, at, event))
                    if counters is not None:
                        counters["eventExposures"] += count
                        for name in self.group_dimensions:
                            counters["groupExposures"][name] += batch["groupCounts"][name][at][event]
                hidden = self.decay(hidden, batch["pointDt"][:, at])
                logits.append(self.heads(hidden[-1]))
                if counters is not None:
                    counters["pointExposures"] += batch["pointCounts"][at]
            yield begin, torch.stack(logits, dim=1)
            hidden = tuple(h.detach() for h in hidden)

    def batch_write_timing(self, batch, at, event):
        if self.config.get("writeProfile") != WRITE_PROFILE:
            require("writeProfile" not in batch, "UNEXPECTED_WRITE_BATCH")
            return {}
        require(batch.get("writeProfile") == WRITE_PROFILE, "SOURCE_WRITE_BATCH")
        return {"source_dt": batch["sourceDt"][:, at, event],
                "source_initial": batch["sourceInitial"][:, at, event]}

    def native_tensors(self):
        tensors = {}
        for name in self.group_dimensions:
            group = self.groups[name]
            for key, value in group.named_parameters():
                tensors[f"groups.{name}.{key}"] = value
        tensors.update({"gap.weight": self.gap.weight, "gap.bias": self.gap.bias})
        for i, cell in enumerate(self.cells):
            for key, value in cell.named_parameters():
                tensors[f"layers.{i}.{key}"] = value
            tensors[f"layers.{i}.tauMs"] = self.tau_ms(i)
        tensors.update({"heads.weight": self.heads.weight, "heads.bias": self.heads.bias})
        return tensors


def native_bytes(model):
    validate_prior_buffer(model)
    values, tensors = [], model.native_tensors()
    for entry in tensor_layout(model.config):
        tensor = tensors[entry["name"]]
        require(list(tensor.shape) == entry["shape"] and bool(torch.isfinite(tensor).all()), "EXPORT_TENSOR")
        values.extend(tensor.detach().cpu().reshape(-1).tolist())
    data = struct.pack('<'+'f'*len(values), *values)
    require(all(math.isfinite(v) for v in struct.unpack('<'+'f'*len(values), data)), "F32_OVERFLOW")
    return data


def export_native(directory, model):
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    data = native_bytes(model)
    artifact_format = PRIOR_FORMAT if "readoutBaseline" in model.config else FORMAT
    manifest = {"format": artifact_format, **{k: v for k, v in model.config.items() if k != "updateInitialization"}, "weightsSha256": hashlib.sha256(data).hexdigest()}
    (directory/'weights.f32').write_bytes(data)
    with (directory/'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(manifest, f, ensure_ascii=False, allow_nan=False, indent=2); f.write('\n')
    return {"manifestSha256": hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest(),
            "weightsSha256": manifest["weightsSha256"], "bytes": len(data), "format": artifact_format}


def load_native(manifest, data, expected_sha256, dtype=torch.float64):
    require(isinstance(manifest, dict) and manifest.get('format') in (FORMAT, PRIOR_FORMAT), "ARTIFACT_FORMAT")
    prior = manifest['format'] == PRIOR_FORMAT
    names = ("format", "hidden", "projection", "layers", "gainMode", "sourceVersions", "e64Binding", "weightsSha256")
    fields(manifest, names + (("readoutBaseline",) if prior else ())
           + (("measurementProfile",) if "measurementProfile" in manifest else ())
           + (("inputUnits",) if "inputUnits" in manifest else ())
           + tuple(k for k in ("taskFeedbackProfile", "transitionProfile", "writeProfile", "physiologyProfile", "physiologyMaxAgeMs", "ambientProfile", "visualProfile", "physiologyValueAblation") if k in manifest))
    require(manifest['weightsSha256'] == digest(expected_sha256)
            and hashlib.sha256(data).hexdigest() == expected_sha256, "ARTIFACT_HASH")
    config = {k: manifest[k] for k in ('hidden','projection','layers','gainMode','sourceVersions','e64Binding')}
    if prior:
        config['readoutBaseline'] = manifest['readoutBaseline']
    if 'measurementProfile' in manifest:
        config['measurementProfile'] = manifest['measurementProfile']
    if 'inputUnits' in manifest:
        config['inputUnits'] = manifest['inputUnits']
    for key in ('taskFeedbackProfile', 'transitionProfile', 'writeProfile', 'physiologyProfile', 'physiologyMaxAgeMs', 'ambientProfile', 'visualProfile', 'physiologyValueAblation'):
        if key in manifest:
            config[key] = manifest[key]
    layout = tensor_layout(config)
    require(len(data) == 4*sum(e['length'] for e in layout), 'WEIGHT_LENGTH')
    values = struct.unpack('<'+'f'*(len(data)//4), data)
    require(all(math.isfinite(v) for v in values), 'NONFINITE_WEIGHT')
    model = LiveN2(config).to(dtype=dtype)
    model._native_tau = True
    tensors = model.native_tensors()
    with torch.no_grad():
        for entry in layout:
            part = values[entry['offset']:entry['offset']+entry['length']]
            if entry['name'].endswith('.tauMs'):
                require(all(TAU_MIN <= v <= TAU_MAX for v in part), 'TAU_RANGE')
            tensors[entry['name']].copy_(torch.tensor(part, dtype=dtype).reshape(entry['shape']))
    validate_prior_buffer(model)
    model.requires_grad_(False)
    model.eval()
    return model
