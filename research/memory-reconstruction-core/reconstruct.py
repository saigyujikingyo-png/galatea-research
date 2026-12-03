"""Conditional reconstruction of synthetic attributes. Import never loads torch or trains."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
from types import MappingProxyType
import sys
import time
from typing import Any, Mapping, Sequence
import numpy as np

FORMAT = "memory-reconstruction/v1"
LANGUAGES = ("zh", "en", "ja")
SYNTHETIC_SPACE = "synthetic-visible-conditioning/v1"
PROVIDER_FORMAT = "memory-reconstruction-projection-provider/v1"
QUERY_FORMAT = "memory-reconstruction-visible-query/v1"
MODEL_STATE_CAP_BYTES = 4_000_000
LABELS = {
    "zh": ("形状", "色调", "区域", "时段", "刻字", "徽记"),
    "en": ("shape", "tone", "region", "phase", "inscription", "badge"),
    "ja": ("形状", "色調", "領域", "時間帯", "刻印", "徽章"),
}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Variable:
    key: str
    categories: tuple[str, ...]


@dataclass(frozen=True)
class Schema:
    schema_id: str
    fields: tuple[Variable, ...]
    cues: tuple[Variable, ...]
    expectedProjectionSpaceId: str | None = None

    def __post_init__(self):
        variables = self.fields + self.cues
        if not isinstance(self.schema_id, str) or not self.schema_id or len(self.fields) < 2:
            raise ValueError("schema needs an identity and at least two fields")
        if len({v.key for v in variables}) != len(variables):
            raise ValueError("duplicate field/cue key")
        for v in variables:
            if (not isinstance(v.key, str) or not v.key or len(v.categories) < 2 or
                    len(set(v.categories)) != len(v.categories) or
                    any(not isinstance(c, str) or not c for c in v.categories)):
                raise ValueError("invalid categorical vocabulary")
        if self.expectedProjectionSpaceId is not None and (
                not isinstance(self.expectedProjectionSpaceId, str) or not self.expectedProjectionSpaceId):
            raise ValueError("projection space must be explicitly named")

    @property
    def fingerprint(self):
        return digest(asdict(self))

    @property
    def output_width(self):
        return sum(len(v.categories) for v in self.fields)

    @property
    def base_width(self):
        return sum(len(v.categories) + 1 for v in self.fields + self.cues)

    @property
    def input_width(self):
        return self.base_width + (385 if self.expectedProjectionSpaceId else 0)


def synthetic_schema(projection: bool = False) -> Schema:
    return Schema("synthetic-scene/v1", (
        Variable("shape", ("round", "square")),
        Variable("tone", ("t0", "t1", "t2", "t3")),
        Variable("region", ("r0", "r1")),
        Variable("phase", ("p0", "p1")),
        Variable("inscription", tuple(f"i{i}" for i in range(8))),
        Variable("badge", ("ordinary", "rare")),
    ), (
        Variable("switch_a", ("off", "on")),
        Variable("switch_b", ("off", "on")),
        Variable("zone", ("z0", "z1")),
        Variable("season", ("s0", "s1")),
        Variable("beacon", tuple(f"b{i}" for i in range(16))),
    ), SYNTHETIC_SPACE if projection else None)


def _source_ref(ref: Mapping[str, Any]) -> dict:
    if not isinstance(ref, Mapping) or set(ref) != {"id", "revision"}:
        raise ValueError("sourceRef must contain exactly id and revision")
    rev = ref["revision"]
    if (not isinstance(ref["id"], str) or not ref["id"] or isinstance(rev, bool) or
            not isinstance(rev, int) or not 1 <= rev <= 2**53 - 1):
        raise ValueError("invalid source reference")
    return dict(ref)


def validate_projection(projection: Mapping | None, schema: Schema) -> dict | None:
    if projection is None:
        return None
    if not isinstance(projection, Mapping) or set(projection) != {
            "identity", "sourceRef", "spaceId", "values", "targetSpace"}:
        raise ValueError("invalid conditioning Feature")
    space = schema.expectedProjectionSpaceId
    target = projection["targetSpace"]
    if (space is None or projection["spaceId"] != space or
            not isinstance(target, Mapping) or set(target) != {"id", "dimension"} or
            target["id"] != space or type(target["dimension"]) is not int or target["dimension"] != 384 or
            not isinstance(projection["identity"], str) or not projection["identity"]):
        raise ValueError("projection identity/space/dimension mismatch")
    raw = projection["values"]
    if not isinstance(raw, (list, tuple)) or len(raw) != 384 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
        raise ValueError("projection requires exactly 384 finite numbers")
    values = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(values).all() or np.max(np.abs(values)) > np.finfo(np.float32).max:
        raise ValueError("projection must be finite and float32-representable")
    return {**projection, "sourceRef": _source_ref(projection["sourceRef"]),
            "targetSpace": dict(projection["targetSpace"]), "values": list(raw)}


def _visible(observed_values, observed_mask, cue_values, schema):
    field_keys, cue_keys = {v.key for v in schema.fields}, {v.key for v in schema.cues}
    if (set(observed_mask) != field_keys or set(observed_values) - field_keys or
            set(cue_values) - cue_keys or any(type(v) is not bool for v in observed_mask.values())):
        raise ValueError("unknown dimension or incomplete/non-boolean mask")
    values, cues = {}, {}
    for v in schema.fields:
        # False-mask payload is never read, coerced or validated.
        if observed_mask[v.key]:
            value = observed_values.get(v.key)
            if not isinstance(value, str) or value not in v.categories:
                raise ValueError("observed value outside schema")
            values[v.key] = value
    for v in schema.cues:
        value = cue_values.get(v.key)
        if value is not None:
            if not isinstance(value, str) or value not in v.categories:
                raise ValueError("cue outside schema")
            cues[v.key] = value
    return values, cues


def query_schema_fingerprint(schema: Schema) -> str:
    return replace(schema, expectedProjectionSpaceId=None).fingerprint


def provider_query(observed_values, observed_mask, cue_values, schema, include_base_encoding=False):
    """Canonical visible-only request; expected projection space is not a query input."""
    values, cues = _visible(observed_values, observed_mask, cue_values, schema)
    mask = {v.key: observed_mask[v.key] for v in schema.fields}
    payload = {"format": QUERY_FORMAT, "query_schema_fingerprint": query_schema_fingerprint(schema),
               "observed_values": values, "observed_mask": mask, "cue_values": cues}
    request = {"query_key": digest(payload), **payload}
    if include_base_encoding:
        request["base_encoding"] = encode(values, mask, cues,
                                           replace(schema, expectedProjectionSpaceId=None)).tolist()
    return request


def _sha256_hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


class FrozenProjectionProvider:
    """Frozen file declarations only, not proof that a migrate implementation ran."""
    def __init__(self, config_path, schema: Schema):
        config_path = Path(config_path).resolve()
        config_bytes = config_path.read_bytes()
        config = json.loads(config_bytes.decode("utf-8"), object_pairs_hook=_unique_json_object)
        if not isinstance(config, dict) or set(config) != {
                "format", "path", "sha256", "query_schema_fingerprint", "expectedProjectionSpaceId"}:
            raise ValueError("invalid projection provider config")
        space = config["expectedProjectionSpaceId"]
        if (config["format"] != PROVIDER_FORMAT or not _sha256_hex(config["sha256"]) or
                not _sha256_hex(config["query_schema_fingerprint"]) or
                config["query_schema_fingerprint"] != query_schema_fingerprint(schema) or
                not isinstance(space, str) or not space or space == SYNTHETIC_SPACE or
                schema.expectedProjectionSpaceId not in (None, space) or
                not isinstance(config["path"], str) or not config["path"]):
            raise ValueError("provider format/SHA/schema/space/path mismatch")
        self.schema = replace(schema, expectedProjectionSpaceId=space)
        path = (config_path.parent / config["path"]).resolve()
        data = path.read_bytes()  # Read once: hash and parser consume these very same bytes.
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != config["sha256"]:
            raise ValueError("projection provider SHA256 mismatch")
        lines = data.decode("utf-8").split("\n")
        if lines[-1] == "":
            lines.pop()  # Empty file is zero rows; one final newline is optional.
        rows = {}
        for line in lines:
            if not line.strip():
                raise ValueError("blank projection JSONL line")
            row = json.loads(line, object_pairs_hook=_unique_json_object)
            if (not isinstance(row, dict) or set(row) != {"query_key", "projection"} or
                    not _sha256_hex(row["query_key"])):
                raise ValueError("invalid projection provider row")
            key = row["query_key"]
            if key in rows:
                raise ValueError("duplicate projection query key")
            feature = validate_projection(row["projection"], self.schema)
            if feature is None:
                raise ValueError("provider row requires a Feature")
            # Serialized validated Features are immutable; every lookup decodes a fresh copy.
            rows[key] = json.dumps(feature, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._rows = MappingProxyType(rows)
        self._metadata = MappingProxyType({
            "format": PROVIDER_FORMAT, "path": str(path), "sha256": actual_sha,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "query_schema_fingerprint": config["query_schema_fingerprint"],
            "expectedProjectionSpaceId": space, "rows": len(rows),
            "provenance": "DECLARED_FROZEN_FILE_ONLY", "real_migration_acceptance": "NOT_RUN"})

    @property
    def metadata(self):
        return dict(self._metadata)

    def lookup(self, observed_values, observed_mask, cue_values):
        key = provider_query(observed_values, observed_mask, cue_values, self.schema)["query_key"]
        frozen = self._rows.get(key)
        return {"status": "FOUND" if frozen is not None else "MISSING", "query_key": key,
                "projection": json.loads(frozen) if frozen is not None else None}


class MissingProjectionError(ValueError):
    def __init__(self, keys, coverage=None):
        self.missing_query_keys = tuple(sorted(keys))
        self.coverage = coverage
        super().__init__(f"MISSING projection queries: {len(self.missing_query_keys)}")


def _check_provider(schema, projection_provider):
    if projection_provider is not None:
        if projection_provider.schema.fingerprint != schema.fingerprint:
            raise ValueError("provider/model schema mismatch")
    elif schema.expectedProjectionSpaceId not in (None, SYNTHETIC_SPACE):
        raise ValueError("explicit projection provider required for this space")


def _conditioning_projection(observed_values, observed_mask, cue_values, schema, projection_provider):
    _check_provider(schema, projection_provider)
    values, cues = _visible(observed_values, observed_mask, cue_values, schema)
    if projection_provider is not None:
        if not values:  # Zero original observations never require a provider or predictor.
            return None
        found = projection_provider.lookup(values, observed_mask, cues)
        if found["status"] != "FOUND":
            raise MissingProjectionError([found["query_key"]])
        return found["projection"]
    return (synthetic_projection(values, observed_mask, cues, schema)
            if schema.expectedProjectionSpaceId == SYNTHETIC_SPACE else None)


def project_categories(raw_values: Mapping, raw_cues: Mapping, schema: Schema) -> dict:
    """Exact named categorical adapter. Never interprets embeddings as attributes."""
    values, mask, cues, unknown = {}, {}, {}, []
    for v in schema.fields:
        raw = raw_values.get(v.key)
        known = isinstance(raw, str) and raw in v.categories
        values[v.key], mask[v.key] = (raw if known else None), known
        if v.key in raw_values and not known:
            unknown.append(v.key)
    for v in schema.cues:
        raw = raw_cues.get(v.key)
        known = isinstance(raw, str) and raw in v.categories
        cues[v.key] = raw if known else None
        if v.key in raw_cues and not known:
            unknown.append(v.key)
    unknown += sorted((set(raw_values) - {v.key for v in schema.fields}) |
                      (set(raw_cues) - {v.key for v in schema.cues}))
    return {"observed_values": values, "observed_mask": mask, "cue_values": cues,
            "unknown_dimensions": unknown}


def encode(observed_values: Mapping, observed_mask: Mapping, cue_values: Mapping,
           schema: Schema, conditioning_projection: Mapping | None = None) -> np.ndarray:
    values, cues = _visible(observed_values, observed_mask, cue_values, schema)
    projection = validate_projection(conditioning_projection, schema)
    x, offset = np.zeros(schema.input_width, dtype=np.float32), 0
    for variables, visible in ((schema.fields, values), (schema.cues, cues)):
        for v in variables:
            n = len(v.categories)
            if v.key in visible:
                x[offset + v.categories.index(visible[v.key])] = 1
                x[offset + n] = 1
            offset += n + 1
    if projection is not None:
        x[offset:offset + 384], x[offset + 384] = projection["values"], 1
    return x


def _heads(schema):
    offset = 0
    for v in schema.fields:
        yield slice(offset, offset + len(v.categories))
        offset += len(v.categories)


def _layout(schema):
    offset = 0
    for v in schema.fields + schema.cues:
        yield slice(offset, offset + len(v.categories)), offset + len(v.categories)
        offset += len(v.categories) + 1


def _uniform(schema, n):
    return np.tile(np.concatenate([np.full(len(v.categories), 1 / len(v.categories))
                                   for v in schema.fields]), (n, 1))


def _encoded_batch(x, schema):
    """Validate the public array API, including absence slots, before matching."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != schema.input_width or not np.isfinite(x).all():
        raise ValueError("invalid encoded batch")
    for sl, flag in _layout(schema):
        if (not np.isin(x[:, sl], (0, 1)).all() or not np.isin(x[:, flag], (0, 1)).all() or
                not np.array_equal(x[:, sl].sum(axis=1), x[:, flag])):
            raise ValueError("categorical slots must be one-hot when present, zero when absent")
    if schema.expectedProjectionSpaceId:
        if (not np.isin(x[:, -1], (0, 1)).all() or
                np.any(x[x[:, -1] == 0, schema.base_width:-1] != 0)):
            raise ValueError("absent projection must have zero slots")
    return x


@dataclass
class Prediction:
    probabilities: np.ndarray  # [batch, sum(category counts)], normalized per head
    supported: np.ndarray      # [batch, fields]; false for e.g. no nearest match
    match_counts: np.ndarray | None = None  # nearest tied exemplars, before abstention


def _check_prediction(prediction, schema, n):
    p, support = prediction.probabilities, prediction.supported
    if (p.shape != (n, schema.output_width) or support.shape != (n, len(schema.fields)) or
            support.dtype != np.bool_ or not np.isfinite(p).all() or (p < 0).any()):
        raise ValueError("invalid predictor output")
    for sl in _heads(schema):
        if not np.allclose(p[:, sl].sum(axis=1), 1, rtol=0, atol=1e-6):
            raise ValueError("probabilities must sum to one per field")
    matches = prediction.match_counts
    if matches is not None and (matches.shape != (n,) or matches.dtype.kind not in "iu" or
                                (matches < 0).any()):
        raise ValueError("invalid nearest match counts")


def temper(probabilities, schema, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid temperature")
    result = np.empty_like(probabilities, dtype=np.float64)
    for sl in _heads(schema):
        logits = np.log(np.maximum(probabilities[:, sl], 1e-12)) / temperature
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        result[:, sl] = exp / exp.sum(axis=1, keepdims=True)
    return result


@dataclass(frozen=True)
class Recipe:
    seeds: tuple[int, ...] = (17, 29, 43)
    updates: int = 1000
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    mask_rates: tuple[float, ...] = (.25, .5, .75)
    exemplar_cap: int = 4096
    nearest_max_distance: float = .25
    projection_distance_weight: float = .25
    temperatures: tuple[float, ...] = (.5, 1., 2., 4.)
    thresholds: tuple[float, ...] = (.5, .6, .7, .8, .9, .95)
    max_entropy: float = .65
    max_false_detail_rate: float = .05
    min_emitted: int = 20
    rare_frequency: float = .05


FROZEN_RECIPE = Recipe()


@dataclass(frozen=True)
class Example:
    family: str
    split: str
    replica: int
    values: dict[str, str]
    cues: dict[str, str]


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    split: str
    language: str
    scenario: str
    observed_values: dict
    observed_mask: dict
    cue_values: dict
    gold: dict
    evidence_refs: tuple[dict, ...]
    conditioning_projection: dict | None = None



def family_key(a, b, zone, season, beacon):
    """Canonical latent scene; independent inscription replicas share the family."""
    return digest({"a": int(a), "b": int(b), "zone": int(zone),
                   "season": int(season), "beacon": int(beacon)})


def split_family(family):
    bucket = int(digest(["reconstruct-split/v1", family])[:8], 16) % 10
    return "train" if bucket < 6 else "dev" if bucket < 8 else "validation"


def make_examples() -> list[Example]:
    examples = []
    for a, b, z, s, beacon in itertools.product(range(2), range(2), range(2), range(2), range(16)):
        family = family_key(a, b, z, s, beacon)
        cues = {"switch_a": ("off", "on")[a], "switch_b": ("off", "on")[b],
                "zone": f"z{z}", "season": f"s{s}", "beacon": f"b{beacon}"}
        # All eight irreducible detail values have identical family, cues and masks.
        for inscription in range(8):
            values = {"shape": ("round", "square")[a ^ b], "tone": f"t{(a ^ b) + 2*z}",
                      "region": f"r{z}", "phase": f"p{s}", "inscription": f"i{inscription}",
                      "badge": "rare" if a == 1 and beacon == 0 else "ordinary"}
            examples.append(Example(family, split_family(family), inscription, values, dict(cues)))
    return examples


def _mask(rng, schema, rate):
    visible = rng.random(len(schema.fields)) >= rate
    if visible.all():
        visible[int(rng.integers(len(visible)))] = False
    if not visible.any():
        visible[int(rng.integers(len(visible)))] = True
    return {v.key: bool(visible[i]) for i, v in enumerate(schema.fields)}


@lru_cache(maxsize=4)
def _synthetic_matrix(width):
    matrix = np.random.default_rng(601).normal(0, 1 / math.sqrt(width), (width, 384))
    matrix.flags.writeable = False
    return matrix


def synthetic_projection(observed_values, observed_mask, cue_values, schema):
    """Developer-only visible-input transform, NOT a learned migration artifact."""
    if schema.expectedProjectionSpaceId != SYNTHETIC_SPACE:
        raise ValueError("synthetic transform cannot impersonate another projection space")
    base = replace(schema, expectedProjectionSpaceId=None)
    visible = encode(observed_values, observed_mask, cue_values, base)
    vector = np.tanh(visible @ _synthetic_matrix(base.input_width)).tolist()
    return {"identity": "synthetic-visible-only/v1", "sourceRef": {"id": "synthetic-visible", "revision": 1},
            "spaceId": SYNTHETIC_SPACE, "values": vector,
            "targetSpace": {"id": SYNTHETIC_SPACE, "dimension": 384}}


def visible_case_stream(examples, schema, split, recipe=FROZEN_RECIPE):
    if split not in ("train", "dev", "validation"):
        raise ValueError("only developer train/dev/validation exist")
    for ex in examples:
        if ex.split != split:
            continue
        # Identical masks across inscription replicas and translated label views.
        for scenario in (*recipe.mask_rates, "zero-observations"):
            rng = np.random.default_rng(int(digest([ex.family, scenario, "mask/v1"])[:16], 16))
            mask = ({v.key: False for v in schema.fields} if isinstance(scenario, str)
                    else _mask(rng, schema, scenario))
            observed, cues = _visible(ex.values, mask, ex.cues, schema)
            yield ex, scenario, observed, mask, cues


def make_cases(examples: Sequence[Example], schema: Schema, split: str,
               recipe: Recipe = FROZEN_RECIPE, projection_provider=None) -> list[Case]:
    _check_provider(schema, projection_provider)
    cases = []
    for ex, scenario, visible, mask, cues in visible_case_stream(examples, schema, split, recipe):
        observed = {v.key: visible.get(v.key) for v in schema.fields}
        projection = _conditioning_projection(observed, mask, cues, schema, projection_provider)
        for language in LANGUAGES:
            # Isolate each view's mutable Feature without changing scene/mask identities.
            cases.append(Case(digest([ex.family, ex.replica, scenario, language]), ex.family,
                              split, language, str(scenario), dict(observed), dict(mask),
                              dict(cues), dict(ex.values),
                              ({"id": f"synthetic:{ex.family}", "revision": 1},),
                              validate_projection(projection, schema)))
    return cases


def freeze_rare(examples: Sequence[Example], schema: Schema, threshold=.05) -> dict:
    if not examples or any(ex.split != "train" for ex in examples):
        raise ValueError("rarity requires train-only examples")
    counts = {v.key: {c: sum(ex.values[v.key] == c for ex in examples) for c in v.categories}
              for v in schema.fields}
    rare = {k: [c for c, n in counts[k].items() if 0 < n / len(examples) <= threshold]
            for k in counts}
    return {"threshold": threshold, "train_examples": len(examples), "counts": counts,
            "values": rare, "schema_fingerprint": schema.fingerprint}


def visible_training_stream(examples, schema, seed, recipe=FROZEN_RECIPE):
    """Shared mask/sampling source. Index stays local for the separate loss-target lookup."""
    if not examples or any(ex.split != "train" for ex in examples):
        raise ValueError("training stream requires train-only examples")
    if recipe.updates <= 0 or recipe.batch_size <= 0:
        raise ValueError("positive training budget required")
    rng = np.random.default_rng(seed)
    for _ in range(recipe.updates):
        for index in rng.integers(0, len(examples), recipe.batch_size):
            ex = examples[int(index)]
            rate = recipe.mask_rates[int(rng.integers(len(recipe.mask_rates)))]
            mask = _mask(rng, schema, rate)
            observed, cues = _visible(ex.values, mask, ex.cues, schema)
            yield int(index), observed, mask, cues


def training_stream(examples, schema, seed, recipe=FROZEN_RECIPE, projection_provider=None):
    _check_provider(schema, projection_provider)
    xs, ys, missing = [], [], []
    for index, observed, mask, cues in visible_training_stream(examples, schema, seed, recipe):
        projection = _conditioning_projection(observed, mask, cues, schema, projection_provider)
        xs.append(encode(observed, mask, cues, schema, projection))
        ys.append([v.categories.index(examples[index].values[v.key]) for v in schema.fields])
        missing.append([not mask[v.key] for v in schema.fields])
        if len(xs) == recipe.batch_size:
            yield np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(missing, dtype=np.bool_)
            xs, ys, missing = [], [], []


def _required_provider_queries(examples, schema, seed, recipe, include_views=True,
                               include_base_encoding=False):
    if any(ex.split not in ("train", "dev", "validation") for ex in examples):
        raise ValueError("only developer train/dev/validation exist")
    train = [ex for ex in examples if ex.split == "train"]
    for _, observed, mask, cues in visible_training_stream(train, schema, seed, recipe):
        yield "train", provider_query(observed, mask, cues, schema, include_base_encoding)
    if include_views:
        for split in ("dev", "validation"):
            for _, _, observed, mask, cues in visible_case_stream(examples, schema, split, recipe):
                yield split, (provider_query(observed, mask, cues, schema, include_base_encoding)
                              if observed else None)


def projection_provider_coverage(examples, schema, seed, projection_provider,
                                 recipe=FROZEN_RECIPE, include_views=True):
    """Metadata-only scan, before model construction. Caller records this in its plan."""
    _check_provider(schema, projection_provider)
    required, missing, groups = set(), set(), {}
    for split, request in _required_provider_queries(examples, schema, seed, recipe, include_views):
        counts = groups.setdefault(split, {"required_occurrences": 0, "found_occurrences": 0,
                                          "missing_occurrences": 0, "zero_observation_skipped": 0})
        if request is None:
            counts["zero_observation_skipped"] += 1
            continue
        key = request["query_key"]
        required.add(key)
        counts["required_occurrences"] += 1
        if key in projection_provider._rows:
            counts["found_occurrences"] += 1
        else:
            counts["missing_occurrences"] += 1
            missing.add(key)
    return {"status": "MISSING" if missing else "COMPLETE", "by_split": groups,
            "required_unique_queries": len(required), "found_unique_queries": len(required - missing),
            "missing_unique_queries": len(missing), "missing_query_keys": sorted(missing),
            "query_keys_digest": digest(sorted(required))}


def _require_complete_coverage(coverage):
    if coverage["status"] != "COMPLETE":
        raise MissingProjectionError(coverage["missing_query_keys"], coverage)


def export_provider_queries(output_path, seed, *, examples=None, schema=None,
                            recipe=FROZEN_RECIPE, include_base_encoding=False):
    """Exclusive JSONL of unique visible requests; no projection, fit, metrics or sealed input."""
    if seed not in recipe.seeds:
        raise ValueError("seed outside frozen recipe")
    path = Path(output_path)
    if path.exists():
        raise FileExistsError("provider query export already exists")
    schema = schema or synthetic_schema()
    examples = make_examples() if examples is None else examples
    queries = {}
    for _, request in _required_provider_queries(examples, schema, seed, recipe,
                                                 include_base_encoding=include_base_encoding):
        if request is not None:
            queries[request["query_key"]] = request
    data = "".join(json.dumps(queries[key], ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"), allow_nan=False) + "\n"
                   for key in sorted(queries)).encode("utf-8")
    with path.open("xb") as handle:
        handle.write(data)
    return {"format": QUERY_FORMAT, "state": "EXPORTED_VISIBLE_QUERIES", "seed": seed,
            "query_schema_fingerprint": query_schema_fingerprint(schema),
            "unique_queries": len(queries), "path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
            "quality": "NOT_RUN", "formal_evaluation": "EXTERNAL_NOT_RUN"}


class NearestExemplar:
    """Bounded empirical decoder; stored observations may be query supersets."""
    def __init__(self, schema, model_id="nearest-unfitted", max_distance=.25, projection_weight=.25):
        if not 0 <= max_distance <= 1 or not 0 <= projection_weight <= 1:
            raise ValueError("invalid nearest distance recipe")
        self.schema, self.model_id = schema, model_id
        self.max_distance, self.projection_weight = max_distance, projection_weight
        self.trained = False
        self.x = np.empty((0, schema.input_width), dtype=np.float32)
        self.y = np.empty((0, len(schema.fields)), dtype=np.int64)
        self.cost = {"parameters": 0, "training_steps": 0, "sample_exposures": 0,
                     "training_seconds": None, "model_storage_bytes": 0,
                     "artifact_bytes": None, "cpu_latency_ms": None}

    def fit_arrays(self, x, targets):
        """Small explicit non-learning fixture API; experiment uses fit_nearest."""
        start = time.perf_counter()
        x, targets = _encoded_batch(x, self.schema), np.asarray(targets)
        if targets.shape != (len(x), len(self.schema.fields)) or targets.dtype.kind not in "iu":
            raise ValueError("invalid exemplars")
        for j, v in enumerate(self.schema.fields):
            if ((targets[:, j] < 0) | (targets[:, j] >= len(v.categories))).any():
                raise ValueError("target outside schema")
        if x.nbytes + targets.size * 8 > MODEL_STATE_CAP_BYTES:
            raise ValueError("numeric model-state cap exceeded")
        targets = targets.astype(np.int64, copy=False)
        self.x, self.y, self.trained = x.copy(), targets.copy(), bool(len(x))
        self.cost.update(model_storage_bytes=self.x.nbytes + self.y.nbytes, stored_exemplars=len(x),
                         sample_exposures=len(x), training_seconds=time.perf_counter() - start,
                         artifact_bytes=None)
        self.model_id = _model_id(self)
        return self

    def predict_batch(self, x):
        x = _encoded_batch(x, self.schema)
        probs = _uniform(self.schema, len(x))
        supported = np.zeros((len(x), len(self.schema.fields)), dtype=np.bool_)
        match_counts = np.zeros(len(x), dtype=np.int64)
        if not self.trained:
            return Prediction(probs, supported, match_counts)
        layout = list(_layout(self.schema))
        flags = [flag for _, flag in layout]
        original_flags = flags[:len(self.schema.fields)]
        if self.schema.expectedProjectionSpaceId:
            flags.append(self.schema.base_width + 384)
        for row, query in enumerate(x):
            if not query[original_flags].any():
                continue
            # Extra stored observations do not enter query distance. A stored row
            # must contain every visible query dimension, including its projection.
            candidates = np.flatnonzero((self.x[:, flags] >= query[flags]).all(axis=1))
            active = [(sl, flag) for sl, flag in layout if query[flag] == 1]
            if not len(candidates) or not active:
                continue
            stored = self.x[candidates]
            dist = np.mean(np.stack([1 - stored[:, sl] @ query[sl] for sl, _ in active]), axis=0)
            if self.schema.expectedProjectionSpaceId and query[-1] == 1:
                q = query[self.schema.base_width:-1].astype(float)
                e = stored[:, self.schema.base_width:-1].astype(float)
                qnorm, enorm = np.linalg.norm(q), np.linalg.norm(e, axis=1)
                cos = np.divide(e @ q, enorm * qnorm, out=np.zeros(len(e)), where=(enorm * qnorm > 0))
                continuous = (1 - np.clip(cos, -1, 1)) / 2
                continuous[(enorm == 0) & (qnorm == 0)] = 0
                continuous[(enorm == 0) ^ (qnorm == 0)] = 1
                dist = (1 - self.projection_weight) * dist + self.projection_weight * continuous
            best = float(dist.min())
            if best > self.max_distance + 1e-9:
                continue
            matches = candidates[np.isclose(dist, best, rtol=0, atol=1e-8)]
            match_counts[row] = len(matches)
            for j, (v, sl) in enumerate(zip(self.schema.fields, _heads(self.schema))):
                probs[row, sl] = np.bincount(self.y[matches, j], minlength=len(v.categories)) / len(matches)
            supported[row] = True
        return Prediction(probs, supported, match_counts)


def nearest_capacity(schema, recipe=FROZEN_RECIPE):
    """Float32 inputs plus int64 targets; no projection-exempt storage allowance."""
    row_bytes = schema.input_width * 4 + len(schema.fields) * 8
    return min(recipe.exemplar_cap, recipe.updates * recipe.batch_size,
               MODEL_STATE_CAP_BYTES // row_bytes)


def fit_nearest(examples, schema, seed, recipe=FROZEN_RECIPE, projection_provider=None):
    _check_provider(schema, projection_provider)
    if projection_provider is not None:
        coverage = projection_provider_coverage(examples, schema, seed, projection_provider, recipe,
                                                 include_views=False)
        _require_complete_coverage(coverage)
    start = time.perf_counter()
    model = NearestExemplar(schema, f"nearest:{seed}:{schema.fingerprint[:12]}",
                            recipe.nearest_max_distance, recipe.projection_distance_weight)
    capacity = nearest_capacity(schema, recipe)
    if capacity <= 0:
        raise ValueError("positive sample/storage budget required")
    xs = np.empty((capacity, schema.input_width), dtype=np.float32)
    ys = np.empty((capacity, len(schema.fields)), dtype=np.int64)
    rng, seen = np.random.default_rng(seed + 100003), 0
    for x, y, _ in training_stream(examples, schema, seed, recipe, projection_provider):
        for xi, yi in zip(x, y):
            index = seen if seen < capacity else int(rng.integers(seen + 1))
            if index < capacity:
                xs[index], ys[index] = xi, yi
            seen += 1
    model.fit_arrays(xs, ys)
    model.cost.update(sample_exposures=seen, stream_batches=recipe.updates,
                      exemplar_capacity=capacity,
                      training_seconds=time.perf_counter() - start)
    return model


def planned_parameters(schema, kind):
    if kind == "linear":
        return (schema.input_width + 1) * schema.output_width
    if kind == "mlp":
        return ((schema.input_width + 1) * 384 + (384 + 1) * 384 +
                (384 + 1) * schema.output_width)
    raise ValueError("kind must be mlp or linear")


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Use an existing authorized torch environment; no automatic installation.") from exc
    return torch


class TorchPredictor:
    """Constructed only by explicit training or checkpoint loading, never import."""
    def __init__(self, schema, kind, seed, device="cpu"):
        planned = planned_parameters(schema, kind)
        if planned * 4 > MODEL_STATE_CAP_BYTES or (kind == "mlp" and not 100_000 <= planned <= 1_000_000):
            raise ValueError("parameter/model-state budget mismatch")
        torch = _torch()
        self.schema, self.kind, self.device = schema, kind, str(device)
        self.model_id = f"{kind}:{seed}:{schema.fingerprint[:12]}"
        self.trained = False
        torch.manual_seed(seed)
        if kind == "mlp":
            self.network = torch.nn.Sequential(
                torch.nn.Linear(schema.input_width, 384, dtype=torch.float32), torch.nn.ReLU(),
                torch.nn.Linear(384, 384, dtype=torch.float32), torch.nn.ReLU(),
                torch.nn.Linear(384, schema.output_width, dtype=torch.float32))
        elif kind == "linear":
            self.network = torch.nn.Sequential(torch.nn.Linear(schema.input_width, schema.output_width,
                                                              dtype=torch.float32))
        else:
            raise ValueError("unknown decoder")
        self.network.to(device)
        count = sum(p.numel() for p in self.network.parameters())
        if count != planned_parameters(schema, kind) or (kind == "mlp" and not 100_000 <= count <= 1_000_000):
            raise ValueError("parameter budget mismatch")
        self.cost = {"parameters": count, "training_steps": 0, "sample_exposures": 0,
                     "training_seconds": None, "model_storage_bytes": sum(
                         p.numel() * p.element_size() for p in self.network.state_dict().values()),
                     "artifact_bytes": None, "cpu_latency_ms": None, "torch_version": str(torch.__version__)}

    def predict_batch(self, x):
        if not self.trained:
            return Prediction(_uniform(self.schema, len(x)),
                              np.zeros((len(x), len(self.schema.fields)), dtype=np.bool_))
        torch = _torch()
        self.network.eval()
        with torch.inference_mode():
            logits = self.network(torch.as_tensor(x, dtype=torch.float32, device=self.device))
            probabilities = torch.cat([logits[:, sl].softmax(dim=1) for sl in _heads(self.schema)], dim=1)
        return Prediction(probabilities.cpu().numpy().astype(float),
                          np.ones((len(x), len(self.schema.fields)), dtype=np.bool_))


def _sync(device):
    if str(device).startswith("cuda"):
        _torch().cuda.synchronize(device)


def train_torch(examples, schema, kind, seed, recipe=FROZEN_RECIPE, device="cpu", projection_provider=None):
    """Masked CE on raw logits; every masked field gets one equal loss term."""
    if recipe.updates <= 0 or recipe.batch_size <= 0:
        raise ValueError("positive training budget required")
    _check_provider(schema, projection_provider)
    if projection_provider is not None:
        coverage = projection_provider_coverage(examples, schema, seed, projection_provider, recipe,
                                                 include_views=False)
        _require_complete_coverage(coverage)
    torch = _torch()
    model = TorchPredictor(schema, kind, seed, device)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=recipe.learning_rate,
                                 weight_decay=recipe.weight_decay)
    model.network.train()
    _sync(device)
    start = time.perf_counter()
    last_loss = None
    for x, y, missing in training_stream(examples, schema, seed, recipe, projection_provider):
        optimizer.zero_grad(set_to_none=True)
        logits = model.network(torch.as_tensor(x, dtype=torch.float32, device=device))
        targets = torch.as_tensor(y, dtype=torch.long, device=device)
        masks = torch.as_tensor(missing, dtype=torch.bool, device=device)
        terms = torch.stack([torch.nn.functional.cross_entropy(logits[:, sl], targets[:, j],
                             reduction="none") for j, sl in enumerate(_heads(schema))], dim=1)
        loss = (terms * masks).sum() / masks.sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite training loss")
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        model.cost["training_steps"] += 1
        model.cost["sample_exposures"] += len(x)
    _sync(device)
    model.trained = True
    model.cost.update(training_seconds=time.perf_counter() - start, final_masked_ce=last_loss)
    model.model_id = _model_id(model)
    return model



@dataclass(frozen=True)
class CalibrationProfile:
    model_id: str
    schema_fingerprint: str
    state: str = "NOT_CALIBRATED"
    temperature: float = 1.
    threshold: float | None = None
    max_entropy: float = .65
    dev_fingerprint: str | None = None

    @property
    def profile_id(self):
        return digest(asdict(self))


def _profile(predictor, schema, profile):
    if predictor.schema.fingerprint != schema.fingerprint:
        raise ValueError("predictor/schema mismatch")
    profile = profile or CalibrationProfile(predictor.model_id, schema.fingerprint)
    if (profile.model_id != predictor.model_id or profile.schema_fingerprint != schema.fingerprint or
            profile.state not in ("NOT_CALIBRATED", "DEV_SELECTED", "NO_ELIGIBLE_PROFILE") or
            not math.isfinite(profile.temperature) or profile.temperature <= 0 or
            not 0 <= profile.max_entropy <= 1 or
            (profile.state == "DEV_SELECTED" and
             (profile.threshold is None or not 0 <= profile.threshold <= 1))):
        raise ValueError("profile identity/settings mismatch")
    return profile


def _entropy(p):
    return float(-np.sum(p * np.log(np.maximum(p, 1e-12))) / math.log(len(p)))


def _can_emit(p, supported, trained, profile):
    return bool(trained and supported and profile.state == "DEV_SELECTED" and
                p.max() >= profile.threshold and _entropy(p) <= profile.max_entropy and
                np.count_nonzero(np.isclose(p, p.max(), rtol=0, atol=1e-8)) == 1)


def _assemble(values, mask, cues, schema, predictor, refs, projection, prediction, profile):
    observed, _ = _visible(values, mask, cues, schema)
    refs = [_source_ref(r) for r in refs]
    projection = validate_projection(projection, schema)
    _check_prediction(prediction, schema, 1)
    probabilities = temper(prediction.probabilities, schema, profile.temperature)[0]
    active = bool(observed and refs and predictor.trained)
    fields = []
    for j, (v, sl) in enumerate(zip(schema.fields, _heads(schema))):
        p = probabilities[sl]
        if v.key in observed:
            value, status, basis, reason = observed[v.key], "reconstructed", "observed", None
            p = np.asarray([float(c == value) for c in v.categories])
        else:
            emit = active and _can_emit(p, prediction.supported[0, j], predictor.trained, profile)
            value = v.categories[int(np.argmax(p))] if emit else None
            status, basis = ("reconstructed" if emit else "unknown"), "inference"
            reason = (None if emit else "no_original_observations" if not observed else
                      "no_evidence_refs" if not refs else "not_trained" if not predictor.trained else
                      "not_calibrated" if profile.state != "DEV_SELECTED" else
                      "unsupported" if not prediction.supported[0, j] else "uncertain")
        fields.append({"field": v.key, "value": value, "probabilities": dict(zip(v.categories, p.tolist())),
                       "normalized_entropy": _entropy(p), "status": status, "basis": basis, "reason": reason,
                       "predictor_supported": bool(prediction.supported[0, j])})
    projection_ref = ({k: projection[k] for k in ("identity", "sourceRef", "spaceId", "targetSpace")}
                      if projection else None)
    return {"kind": "reconstructed", "fields": fields, "source_refs": refs,
            "conditioning_projection_ref": projection_ref, "model_id": predictor.model_id,
            "schema_id": schema.schema_id, "schema_fingerprint": schema.fingerprint,
            "profile_id": profile.profile_id, "calibration_state": profile.state,
            "nearest_match_count": (int(prediction.match_counts[0])
                                    if prediction.match_counts is not None else None),
            "readiness": "DEV_CANDIDATE" if predictor.trained and profile.state == "DEV_SELECTED" else "NOT_USABLE"}


def reconstruct(observed_values, observed_mask, cue_values, schema, predictor, evidence_refs,
                conditioning_projection=None, profile=None):
    """Preserve observations; infer missing fields only with original observations and refs."""
    profile = _profile(predictor, schema, profile)
    x = encode(observed_values, observed_mask, cue_values, schema, conditioning_projection)
    refs = tuple(_source_ref(r) for r in evidence_refs)
    active = any(observed_mask.values()) and bool(refs) and predictor.trained
    pred = (predictor.predict_batch(x[None, :]) if active else
            Prediction(_uniform(schema, 1), np.zeros((1, len(schema.fields)), dtype=np.bool_),
                       np.zeros(1, dtype=np.int64) if isinstance(predictor, NearestExemplar) else None))
    return _assemble(observed_values, observed_mask, cue_values, schema, predictor, refs,
                     conditioning_projection, pred, profile)


def _collect(cases, schema, predictor, batch_size=128):
    _profile(predictor, schema, None)
    probabilities = _uniform(schema, len(cases))
    supported = np.zeros((len(cases), len(schema.fields)), dtype=np.bool_)
    matches = np.zeros(len(cases), dtype=np.int64) if isinstance(predictor, NearestExemplar) else None
    active, inputs = [], []
    for i, case in enumerate(cases):
        x = encode(case.observed_values, case.observed_mask, case.cue_values, schema, case.conditioning_projection)
        refs = [_source_ref(r) for r in case.evidence_refs]
        if predictor.trained and any(case.observed_mask.values()) and refs:
            active.append(i)
            inputs.append(x)
    for begin in range(0, len(active), batch_size):
        ids = active[begin:begin + batch_size]
        pred = predictor.predict_batch(np.stack(inputs[begin:begin + batch_size]))
        _check_prediction(pred, schema, len(ids))
        probabilities[ids], supported[ids] = pred.probabilities, pred.supported
        if matches is not None:
            if pred.match_counts is None:
                raise ValueError("nearest predictor must expose match counts")
            matches[ids] = pred.match_counts
    return Prediction(probabilities, supported, matches)


def calibrate(predictor, cases, schema, recipe=FROZEN_RECIPE):
    """Dev-only 24 candidates. Translated clones do not inflate the >=20 constraint."""
    if (not predictor.trained or not cases or
            any(c.split != "dev" or c.language not in LANGUAGES for c in cases)):
        raise ValueError("calibration requires a fitted predictor and developer dev only")
    canonical = [c for c in cases if c.language == "en"]
    if not canonical or len({c.case_id for c in canonical}) != len(canonical):
        raise ValueError("missing canonical dev or duplicate case IDs")
    raw = _collect(canonical, schema, predictor)
    dev_id = digest([asdict(c) for c in canonical])
    candidates, eligible = [], []
    for temperature in recipe.temperatures:
        probabilities = temper(raw.probabilities, schema, temperature)
        for threshold in recipe.thresholds:
            profile = CalibrationProfile(predictor.model_id, schema.fingerprint, "DEV_SELECTED",
                                         temperature, threshold, recipe.max_entropy, dev_id)
            emitted = wrong = missing = 0
            nll = 0.
            for i, c in enumerate(canonical):
                for j, (v, sl) in enumerate(zip(schema.fields, _heads(schema))):
                    if c.observed_mask[v.key]:
                        continue
                    p, truth = probabilities[i, sl], v.categories.index(c.gold[v.key])
                    missing += 1
                    nll -= math.log(max(float(p[truth]), 1e-12))
                    if _can_emit(p, raw.supported[i, j], predictor.trained, profile):
                        emitted += 1
                        wrong += int(int(np.argmax(p)) != truth)
            rate = wrong / emitted if emitted else None
            valid = emitted > 0 and emitted >= recipe.min_emitted and rate <= recipe.max_false_detail_rate
            row = {"temperature": temperature, "threshold": threshold, "missing": missing,
                   "emitted": emitted, "wrong": wrong, "conditional_false_detail_rate": rate,
                   "coverage": emitted / missing if missing else None,
                   "nll": nll / missing if missing else None, "eligible": bool(valid)}
            candidates.append(row)
            if valid:
                # Max coverage; then min all-missing NLL; conservative cutoff; T closest to 1.
                key = (-emitted, row["nll"], -threshold, abs(math.log(temperature)), temperature)
                eligible.append((key, profile))
    if not eligible:
        return (CalibrationProfile(predictor.model_id, schema.fingerprint, "NO_ELIGIBLE_PROFILE",
                                   max_entropy=recipe.max_entropy, dev_fingerprint=dev_id), candidates)
    return min(eligible, key=lambda item: item[0])[1], candidates


def _counter():
    return dict(missing=0, emitted=0, correct_emitted=0, wrong_emitted=0, abstained=0,
                supported_missing=0, rare_missing=0, rare_correct=0,
                observed=0, preserved=0, brier_sum=0., nll_sum=0.)


def _ratios(counts):
    result = dict(counts)
    for name, numerator, denominator in (
        ("masked_fidelity", "correct_emitted", "missing"),
        ("conditional_false_detail_rate", "wrong_emitted", "emitted"),
        ("false_per_missing", "wrong_emitted", "missing"),
        ("rare_recall", "rare_correct", "rare_missing"),
        ("coverage", "emitted", "missing"), ("abstention_rate", "abstained", "missing"),
        ("support_coverage", "supported_missing", "missing"),
        ("brier", "brier_sum", "missing"), ("nll", "nll_sum", "missing"),
        ("observed_preservation", "preserved", "observed"),
    ):
        result[name] = counts[numerator] / counts[denominator] if counts[denominator] else None
    return result


def aggregate(cases, outputs, schema, rare):
    """Score emitted values AND distributions; abstention never removes a missing target."""
    if len(cases) != len(outputs) or rare["schema_fingerprint"] != schema.fingerprint:
        raise ValueError("case/output/rarity mismatch")
    groups = {"total": {"all": _counter()}, "language": {}, "field": {}, "scenario": {}}
    for case, output in zip(cases, outputs):
        if (case.language not in LANGUAGES or output["kind"] != "reconstructed" or
                len(output["fields"]) != len(schema.fields)):
            raise ValueError("invalid reconstruction")
        for v, item in zip(schema.fields, output["fields"]):
            if item["field"] != v.key or set(item["probabilities"]) != set(v.categories):
                raise ValueError("output field vocabulary mismatch")
            p = np.asarray([item["probabilities"][c] for c in v.categories], dtype=float)
            if (not np.isfinite(p).all() or (p < 0).any() or abs(float(p.sum()) - 1) > 1e-6):
                raise ValueError("invalid probabilities in metric input")
            buckets = [groups[dimension].setdefault(key, _counter()) for dimension, key in (
                ("total", "all"), ("language", case.language), ("field", v.key), ("scenario", case.scenario))]
            truth = v.categories.index(case.gold[v.key])
            for counter in buckets:
                if case.observed_mask[v.key]:
                    counter["observed"] += 1
                    counter["preserved"] += int(item["value"] == case.observed_values[v.key])
                    continue
                counter["missing"] += 1
                counter["supported_missing"] += int(item["predictor_supported"])
                emitted = item["status"] == "reconstructed" and item["value"] is not None
                correct = emitted and item["value"] == case.gold[v.key]
                counter["emitted"] += int(emitted)
                counter["correct_emitted"] += int(correct)
                counter["wrong_emitted"] += int(emitted and not correct)
                counter["abstained"] += int(not emitted)
                is_rare = case.gold[v.key] in rare["values"][v.key]
                counter["rare_missing"] += int(is_rare)
                counter["rare_correct"] += int(is_rare and correct)
                counter["brier_sum"] += float(np.sum((p - np.eye(len(p))[truth]) ** 2))
                counter["nll_sum"] -= math.log(max(float(p[truth]), 1e-12))
    return {dimension: {key: _ratios(c) for key, c in buckets.items()}
            for dimension, buckets in groups.items()}


def evaluate(predictor, cases, schema, profile, rare, measure_cpu_latency=False):
    """Developer evaluation only; all metrics derive from returned predictions."""
    if not cases or len({c.split for c in cases}) != 1 or cases[0].split not in ("dev", "validation"):
        raise ValueError("evaluate one developer dev/validation split at a time")
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError("duplicate evaluation case IDs")
    if any(c.language not in LANGUAGES for c in cases):
        raise ValueError("unsupported schema language label")
    profile = _profile(predictor, schema, profile)
    start = time.perf_counter()
    prediction = _collect(cases, schema, predictor)
    outputs = [_assemble(c.observed_values, c.observed_mask, c.cue_values, schema, predictor,
                         c.evidence_refs, c.conditioning_projection,
                         Prediction(prediction.probabilities[i:i+1], prediction.supported[i:i+1],
                                    prediction.match_counts[i:i+1] if prediction.match_counts is not None else None),
                         profile)
               for i, c in enumerate(cases)]
    elapsed = time.perf_counter() - start
    latency = None
    if measure_cpu_latency:
        if getattr(predictor, "device", "cpu") != "cpu":
            raise ValueError("CPU latency must use a CPU-loaded predictor")
        samples = []
        for case in cases[:32]:
            start = time.perf_counter()
            reconstruct(case.observed_values, case.observed_mask, case.cue_values, schema, predictor,
                        case.evidence_refs, case.conditioning_projection, profile)
            samples.append((time.perf_counter() - start) * 1000)
        latency = {"n": len(samples), "median": float(np.median(samples)),
                   "p95": float(np.percentile(samples, 95)), "scope": "full reconstruction, first 32 cases"}
    return {"state": "DEVELOPER_EVALUATED", "split": cases[0].split, "cases": len(cases),
            "unique_families": len({c.family for c in cases}), "languages": list(LANGUAGES),
            "metrics": aggregate(cases, outputs, schema, rare), "prediction_digest": digest(outputs),
            "nearest_matches": ({"cases": len(cases),
                                 "matched_cases": int(np.count_nonzero(prediction.match_counts)),
                                 "match_coverage": float(np.count_nonzero(prediction.match_counts) / len(cases)),
                                 "matched_exemplars": int(prediction.match_counts.sum())}
                                if prediction.match_counts is not None else None),
            "cost": {**predictor.cost, "evaluation_seconds": elapsed, "cpu_latency_ms": latency},
            "profile": asdict(profile), "acceptance": "NOT_FORMAL_ACCEPTANCE"}



def _model_id(predictor):
    h = hashlib.sha256(predictor.schema.fingerprint.encode())
    if isinstance(predictor, NearestExemplar):
        kind = "nearest"
        h.update(json.dumps([predictor.max_distance, predictor.projection_weight]).encode())
        arrays = (predictor.x, predictor.y)
    else:
        kind = predictor.kind
        arrays = tuple(t.detach().cpu().numpy() for t in predictor.network.state_dict().values())
    h.update(kind.encode())
    for array in arrays:
        h.update(str((array.shape, str(array.dtype))).encode())
        h.update(array.tobytes())
    return kind + ":" + h.hexdigest()


def _schema_from_dict(raw):
    return Schema(raw["schema_id"],
                  tuple(Variable(v["key"], tuple(v["categories"])) for v in raw["fields"]),
                  tuple(Variable(v["key"], tuple(v["categories"])) for v in raw["cues"]),
                  raw["expectedProjectionSpaceId"])


def save_artifact(path, predictor, profile=None):
    """Exclusive new file. NN uses state_dict + primitive metadata, never a class pickle."""
    path = Path(path)
    profile = _profile(predictor, predictor.schema, profile)
    if not predictor.trained or predictor.model_id != _model_id(predictor):
        raise ValueError("artifact requires a fitted, unmodified predictor")
    nearest = isinstance(predictor, NearestExemplar)
    state_bytes = (predictor.x.nbytes + predictor.y.nbytes if nearest else
                   sum(t.numel() * t.element_size() for t in predictor.network.state_dict().values()))
    if state_bytes > MODEL_STATE_CAP_BYTES:
        raise ValueError("numeric model-state cap exceeded")
    if path.suffix != (".npz" if nearest else ".pt"):
        raise ValueError("nearest suffix is .npz; torch suffix is .pt")
    metadata = {"format": FORMAT, "kind": "nearest" if nearest else predictor.kind,
                "schema": asdict(predictor.schema), "schema_fingerprint": predictor.schema.fingerprint,
                "expectedProjectionSpaceId": predictor.schema.expectedProjectionSpaceId,
                "model_id": predictor.model_id, "trained": True,
                "cost": {**predictor.cost, "model_storage_bytes": state_bytes},
                "profile": asdict(profile)}
    if nearest:
        metadata.update(max_distance=predictor.max_distance, projection_weight=predictor.projection_weight)
    # JSON round-trip guarantees metadata is composed of primitive types.
    metadata = json.loads(json.dumps(metadata, allow_nan=False))
    with path.open("xb") as handle:
        if nearest:
            np.savez_compressed(handle, x=predictor.x, y=predictor.y,
                                metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8))
        else:
            _torch().save({"state_dict": {k: v.detach().cpu() for k, v in predictor.network.state_dict().items()},
                           "metadata": metadata}, handle)
    predictor.cost["artifact_bytes"] = path.stat().st_size
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "model_id": predictor.model_id}


def load_artifact(path, expected_schema=None):
    """CPU-only load; .npz allow_pickle=False, .pt weights_only=True."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].tobytes())
            arrays = archive["x"].copy(), archive["y"].copy()
        state = None
    elif path.suffix == ".pt":
        payload = _torch().load(path, weights_only=True, map_location="cpu")
        metadata, state, arrays = payload["metadata"], payload["state_dict"], None
    else:
        raise ValueError("unsupported artifact suffix")
    if metadata["format"] != FORMAT or metadata["trained"] is not True:
        raise ValueError("untrained or unknown artifact format")
    schema = _schema_from_dict(metadata["schema"])
    if (metadata["schema_fingerprint"] != schema.fingerprint or
            metadata["expectedProjectionSpaceId"] != schema.expectedProjectionSpaceId or
            (expected_schema is not None and expected_schema.fingerprint != schema.fingerprint)):
        raise ValueError("artifact/schema/space mismatch")
    kind = metadata["kind"]
    if kind == "nearest" and arrays is not None:
        predictor = NearestExemplar(schema, max_distance=metadata["max_distance"],
                                    projection_weight=metadata["projection_weight"]).fit_arrays(*arrays)
    elif kind in ("mlp", "linear") and state is not None:
        predictor = TorchPredictor(schema, kind, seed=0, device="cpu")
        predictor.network.load_state_dict(state, strict=True)
        predictor.network.eval()
        predictor.trained = True
        predictor.model_id = _model_id(predictor)
    else:
        raise ValueError("artifact kind/suffix mismatch")
    if predictor.model_id != metadata["model_id"]:
        raise ValueError("artifact model content identity mismatch")
    # Parameter/storage counts come from loaded tensors, never from declared metadata.
    actual = predictor.cost
    predictor.cost = {**metadata["cost"], "parameters": actual["parameters"],
                      "model_storage_bytes": actual["model_storage_bytes"],
                      "artifact_bytes": path.stat().st_size, "cpu_latency_ms": None}
    profile = _profile(predictor, schema, CalibrationProfile(**metadata["profile"]))
    return predictor, profile


def recipe_document(schema=None):
    schema = schema or synthetic_schema()
    return {"format": FORMAT, "state": "NOT_RUN", "schema": asdict(schema),
            "schema_fingerprint": schema.fingerprint, "recipe": asdict(FROZEN_RECIPE),
            "planned_parameters": {kind: planned_parameters(schema, kind) for kind in ("mlp", "linear")},
            "numeric_model_state_cap_bytes": MODEL_STATE_CAP_BYTES,
            "nearest_capacity": nearest_capacity(schema),
            "sample_exposures_per_model": FROZEN_RECIPE.updates * FROZEN_RECIPE.batch_size,
            "actual_parameters": None, "training_results": None, "quality": None,
            "splits": ["train", "dev", "validation"], "formal_evaluation": "EXTERNAL_NOT_RUN",
            "languages": list(LANGUAGES), "language_understanding_claim": False}


def run_experiment(output_dir, seed, device="cpu", projection=False,
                   projection_provider=None, projection_provider_config=None):
    """Explicit developer experiment, for a separately scheduled executor only."""
    if seed not in FROZEN_RECIPE.seeds:
        raise ValueError("seed outside frozen recipe")
    root = Path(output_dir)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("use an absolute, independently prepared test location")
    reserved = ("plan.json", "result.json", "nearest.npz", "linear.pt", "mlp.pt",
                "nearest.json", "linear.json", "mlp.json")
    if any((root / name).exists() for name in reserved):
        raise FileExistsError("experiment outputs already exist; no overwrite or automatic replay")
    if (projection and (projection_provider is not None or projection_provider_config is not None) or
            projection_provider is not None and projection_provider_config is not None):
        raise ValueError("choose one of no projection, synthetic projection, or one frozen provider")
    schema, recipe = synthetic_schema(projection), FROZEN_RECIPE
    if projection_provider_config is not None:
        projection_provider = FrozenProjectionProvider(projection_provider_config, schema)
    if projection_provider is not None:
        schema = replace(schema, expectedProjectionSpaceId=projection_provider.schema.expectedProjectionSpaceId)
    _check_provider(schema, projection_provider)
    provider_metadata = projection_provider.metadata if projection_provider is not None else None
    examples = make_examples()
    coverage = (projection_provider_coverage(examples, schema, seed, projection_provider, recipe)
                if projection_provider is not None else None)
    train = [e for e in examples if e.split == "train"]
    rare = freeze_rare(train, schema, recipe.rare_frequency)
    families = {s: sorted({e.family for e in examples if e.split == s})
                for s in ("train", "dev", "validation")}
    source_dir = Path(__file__).resolve().parent
    plan = {**recipe_document(schema), "seed": seed, "device": str(device),
            "projection_provider": provider_metadata, "projection_coverage": coverage,
            "data_digest": digest([asdict(e) for e in examples]), "family_digest": digest(families),
            "split_families": {s: len(ids) for s, ids in families.items()}, "rare": rare,
            "environment": {"python": sys.version.split()[0], "numpy": str(np.__version__)},
            "source_sha256": {name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
                              for name in ("reconstruct.py", "test_reconstruct.py", "PROTOCOL.md")}}
    # This is the immutable pre-fit plan, not a resumable runner or a permission ledger.
    # A failure leaves it and every partial output intact; reruns do not consume it again.
    with (root / "plan.json").open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, ensure_ascii=False, indent=2, allow_nan=False)
    if coverage is not None:
        _require_complete_coverage(coverage)  # Failed coverage remains in the exclusive pre-fit plan.
    summary = {"format": FORMAT, "plan_file": "plan.json",
               "plan_sha256": hashlib.sha256((root / "plan.json").read_bytes()).hexdigest(),
               "models": {}, "formal_evaluation": "EXTERNAL_NOT_RUN",
               "projection_provider": provider_metadata, "projection_coverage": coverage}
    dev = make_cases(examples, schema, "dev", recipe, projection_provider)
    validation = make_cases(examples, schema, "validation", recipe, projection_provider)
    for kind in ("nearest", "linear", "mlp"):
        predictor = (fit_nearest(train, schema, seed, recipe, projection_provider) if kind == "nearest" else
                     train_torch(train, schema, kind, seed, recipe, device, projection_provider))
        profile, grid = calibrate(predictor, dev, schema, recipe)
        artifact = save_artifact(root / (kind + (".npz" if kind == "nearest" else ".pt")), predictor, profile)
        result = {"artifact": artifact, "calibration_grid": grid,
                  "dev": evaluate(predictor, dev, schema, profile, rare),
                  "validation": evaluate(predictor, validation, schema, profile, rare)}
        # Sequential, explicit CPU measurement of the saved artifact, not GPU timing.
        cpu_predictor, cpu_profile = load_artifact(artifact["path"], schema)
        samples = []
        for case in validation[:32]:
            start = time.perf_counter()
            reconstruct(case.observed_values, case.observed_mask, case.cue_values, schema,
                        cpu_predictor, case.evidence_refs, case.conditioning_projection, cpu_profile)
            samples.append((time.perf_counter() - start) * 1000)
        result["cpu_latency_ms"] = {"n": len(samples), "median": float(np.median(samples)),
                                   "p95": float(np.percentile(samples, 95)),
                                   "scope": "CPU-loaded artifact, full reconstruction, first 32 validation cases"}
        with (root / (kind + ".json")).open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        summary["models"][kind] = result
    with (root / "result.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    recipe_parser = sub.add_parser("recipe", help="print NOT_RUN recipe; no torch import")
    recipe_parser.add_argument("--synthetic-projection", action="store_true")
    experiment = sub.add_parser("experiment", help="EXPLICIT TRAINING: schedule with Root first")
    experiment.add_argument("--output-dir", required=True)
    experiment.add_argument("--seed", required=True, type=int, choices=FROZEN_RECIPE.seeds)
    experiment.add_argument("--device", default="cpu")
    condition = experiment.add_mutually_exclusive_group()
    condition.add_argument("--synthetic-projection", action="store_true")
    condition.add_argument("--projection-provider-config")
    export = sub.add_parser("export-provider-queries", help="visible metadata only; no model or evaluation")
    export.add_argument("--output", required=True)
    export.add_argument("--seed", required=True, type=int, choices=FROZEN_RECIPE.seeds)
    export.add_argument("--include-base-encoding", action="store_true")
    infer = sub.add_parser("infer", help="explicit artifact load and reconstruction")
    infer.add_argument("--artifact", required=True)
    infer.add_argument("--input", required=True)
    infer.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "recipe":
        print(json.dumps(recipe_document(synthetic_schema(args.synthetic_projection)),
                         ensure_ascii=False, indent=2, allow_nan=False))
    elif args.command == "experiment":
        run_experiment(args.output_dir, args.seed, args.device, args.synthetic_projection,
                       projection_provider_config=args.projection_provider_config)
        print(json.dumps({"state": "DEVELOPER_EVALUATED", "result": str(Path(args.output_dir) / "result.json")}))
    elif args.command == "export-provider-queries":
        print(json.dumps(export_provider_queries(args.output, args.seed,
                                                 include_base_encoding=args.include_base_encoding),
                         ensure_ascii=False, indent=2, allow_nan=False))
    else:
        request = json.loads(Path(args.input).read_text(encoding="utf-8"))
        predictor, profile = load_artifact(args.artifact)
        output = reconstruct(schema=predictor.schema, predictor=predictor, profile=profile, **request)
        with Path(args.output).open("x", encoding="utf-8") as handle:
            json.dump(output, handle, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
