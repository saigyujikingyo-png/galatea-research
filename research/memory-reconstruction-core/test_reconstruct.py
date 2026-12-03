"""Tiny numpy/unittest mechanisms only; no torch, training or dataset evaluation.

Root runs this in its prepared external test directory with child TEMP/TMP/TMPDIR.
All file fixtures use tempfile. Neural execution belongs to Root's serial queue.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import numpy as np

sys.dont_write_bytecode = True
import reconstruct as m


def tiny_schema(projection=False):
    return m.Schema("tiny-mechanism/v1", (
        m.Variable("anchor", ("left", "right")), m.Variable("detail", ("d0", "d1")),
    ), (m.Variable("switch", ("off", "on")),), m.SYNTHETIC_SPACE if projection else None)


def tiny_case(case_id="one", **changes):
    case = m.Case(case_id, "fixture-family", "dev", "en", "partial",
                  {"anchor": "left", "detail": None}, {"anchor": True, "detail": False},
                  {"switch": "on"}, {"anchor": "left", "detail": "d0"},
                  ({"id": "fixture", "revision": 7},))
    return replace(case, **changes)


class ControlledPredictor:
    """Literal probabilities, not a fitted or evaluated neural model."""
    def __init__(self, schema, detail=(.99, .01), supported=True):
        self.schema, self.model_id, self.trained = schema, "controlled-fixture", True
        self.p = np.asarray([.1, .9, *detail], dtype=float)
        self.supported, self.inputs = supported, []

    def predict_batch(self, x):
        self.inputs.append(x.copy())
        return m.Prediction(np.tile(self.p, (len(x), 1)),
                            np.full((len(x), 2), self.supported, dtype=np.bool_))


def selected(model, threshold=.9, max_entropy=.65):
    return m.CalibrationProfile(model.model_id, model.schema.fingerprint, "DEV_SELECTED",
                                1., threshold, max_entropy, "tiny-dev-fixture")


def reconstruct_case(case, model, profile=None):
    return m.reconstruct(case.observed_values, case.observed_mask, case.cue_values,
                         model.schema, model, case.evidence_refs, case.conditioning_projection, profile)


def literal_rare(schema, values=()):
    return {"schema_fingerprint": schema.fingerprint,
            "values": {"anchor": [], "detail": list(values)}}


class LightMechanismTest(unittest.TestCase):
    def setUp(self):
        # A future accidental expensive call fails here instead of silently training.
        for name in ("_torch", "train_torch", "fit_nearest", "training_stream", "evaluate"):
            guard = patch.object(m, name, side_effect=AssertionError("forbidden in light tests: " + name))
            guard.start()
            self.addCleanup(guard.stop)


class EncodingBoundaryTests(LightMechanismTest):
    def test_false_mask_payload_never_read_or_used_in_projection(self):
        schema, case = tiny_schema(True), tiny_case()

        class HiddenReadTrap(dict):
            def get(self, key, default=None):
                if key == "detail":
                    raise AssertionError("false-mask payload read")
                return super().get(key, default)

            def __getitem__(self, key):
                if key == "detail":
                    raise AssertionError("false-mask payload read")
                return super().__getitem__(key)

        hidden = HiddenReadTrap(anchor="left", detail=object())
        clean = m.encode(case.observed_values, case.observed_mask, case.cue_values, schema)
        np.testing.assert_array_equal(clean, m.encode(hidden, case.observed_mask, case.cue_values, schema))
        p1 = m.synthetic_projection(hidden, case.observed_mask, case.cue_values, schema)
        p2 = m.synthetic_projection({"anchor": "left", "detail": "d1"}, case.observed_mask,
                                    case.cue_values, schema)
        self.assertEqual(p1, p2)
        x = m.encode(hidden, case.observed_mask, case.cue_values, schema, p1)
        np.testing.assert_array_equal(x[schema.base_width:-1], np.asarray(p1["values"], dtype=np.float32))
        self.assertEqual(x[-1], 1)
        self.assertEqual(x[3:6].tolist(), [0, 0, 0])

    def test_projection_exact_contract_and_numeric_source_revision(self):
        schema = tiny_schema(True)
        model = ControlledPredictor(schema)
        for revision in (1, 2**53 - 1):
            with self.subTest(valid_revision=revision):
                projection = {"identity": "feature-fixture", "sourceRef": {"id": "source", "revision": revision},
                              "spaceId": m.SYNTHETIC_SPACE, "values": [i / 1024 for i in range(384)],
                              "targetSpace": {"id": m.SYNTHETIC_SPACE, "dimension": 384}}
                self.assertEqual(m.validate_projection(projection, schema), projection)
                case = replace(tiny_case(), conditioning_projection=projection,
                               evidence_refs=({"id": "fixture", "revision": revision},))
                out = reconstruct_case(case, model, selected(model))
                self.assertEqual(out["conditioning_projection_ref"]["sourceRef"], projection["sourceRef"])
                self.assertIs(type(out["conditioning_projection_ref"]["sourceRef"]["revision"]), int)
                self.assertEqual(out["source_refs"], list(case.evidence_refs))
                self.assertIs(type(out["source_refs"][0]["revision"]), int)
        bad = []
        for length in (383, 385):
            p = deepcopy(projection)
            p["values"] = [0.] * length
            bad.append(p)
        for revision in (0, 2**53, 2**65, "1", -1, True, 1.0, None):
            p = deepcopy(projection)
            p["sourceRef"]["revision"] = revision
            bad.append(p)
        for value in (float("nan"), float("inf"), -float("inf"), True, "0", 1e40):
            p = deepcopy(projection)
            p["values"][0] = value
            bad.append(p)
        for target in ({"id": "other", "dimension": 384},
                       {"id": m.SYNTHETIC_SPACE, "dimension": 384.0},
                       {"id": m.SYNTHETIC_SPACE, "dimension": 383},
                       {"id": m.SYNTHETIC_SPACE, "dimension": 384, "extra": 0}):
            p = deepcopy(projection)
            p["targetSpace"] = target
            bad.append(p)
        bad += [{**projection, "spaceId": "other"}, {**projection, "identity": ""},
                {**projection, "extra": 0}, {**projection, "sourceRef": {"revision": 1}}]
        for index, p in enumerate(bad):
            with self.subTest(index=index), self.assertRaises(ValueError):
                m.validate_projection(p, schema)
        with self.assertRaises(ValueError):
            m.validate_projection(projection, tiny_schema())
        with self.assertRaises(ValueError):
            replace(schema, expectedProjectionSpaceId=384)
        for revision in (0, 2**53, 2**65, "7", True, -1, 7.0, None):
            with self.subTest(evidence_revision=revision), self.assertRaises(ValueError):
                reconstruct_case(replace(case, evidence_refs=({"id": "fixture", "revision": revision},)), model)

    def test_categorical_adapter_does_not_decode_vectors(self):
        schema = tiny_schema()
        adapter = m.project_categories({"anchor": [0.] * 384, "alien": "left"}, {}, schema)
        self.assertEqual(adapter["observed_mask"], {"anchor": False, "detail": False})
        self.assertEqual(set(adapter["unknown_dimensions"]), {"anchor", "alien"})
        case = tiny_case()
        for mask in ({"anchor": True}, {"anchor": 1, "detail": False}):
            with self.assertRaises(ValueError):
                m.encode(case.observed_values, mask, case.cue_values, schema)

    def test_zero_original_observations_do_not_invoke_predictor(self):
        schema = tiny_schema(True)
        case = tiny_case(observed_values={"anchor": "right", "detail": "d1"},
                         observed_mask={"anchor": False, "detail": False})
        projection = m.synthetic_projection(case.observed_values, case.observed_mask, case.cue_values, schema)
        case = replace(case, conditioning_projection=projection)
        model = ControlledPredictor(schema)
        with patch.object(model, "predict_batch", side_effect=AssertionError("predictor invoked")):
            output = reconstruct_case(case, model, selected(model))
            collected = m._collect([case], schema, model)
        self.assertEqual(output["kind"], "reconstructed")
        self.assertTrue(all(f["status"] == "unknown" and f["value"] is None and
                            f["reason"] == "no_original_observations" for f in output["fields"]))
        np.testing.assert_array_equal(collected.probabilities, [[.5, .5, .5, .5]])
        self.assertFalse(collected.supported.any())

    def test_observations_preserved_and_missing_uncalibrated_unknown(self):
        model, case = ControlledPredictor(tiny_schema()), tiny_case()
        output = reconstruct_case(case, model)
        anchor, detail = output["fields"]
        self.assertEqual((output["kind"], anchor["status"], anchor["basis"], anchor["value"]),
                         ("reconstructed", "reconstructed", "observed", "left"))
        self.assertEqual(anchor["probabilities"], {"left": 1., "right": 0.})
        self.assertEqual((detail["status"], detail["value"], detail["reason"]),
                         ("unknown", None, "not_calibrated"))
        inferred = reconstruct_case(case, model, selected(model))["fields"][1]
        self.assertEqual((inferred["value"], inferred["basis"]), ("d0", "inference"))

    def test_missing_evidence_or_untrained_skips_predictor(self):
        model = ControlledPredictor(tiny_schema())
        with patch.object(model, "predict_batch", side_effect=AssertionError("predictor invoked")):
            out = reconstruct_case(tiny_case(evidence_refs=()), model, selected(model))
            self.assertEqual(out["fields"][1]["reason"], "no_evidence_refs")
            model.trained = False
            out = reconstruct_case(tiny_case(), model, selected(model))
            self.assertEqual(out["fields"][1]["reason"], "not_trained")
            self.assertEqual(out["fields"][0]["value"], "left")

    def test_invalid_predictor_probabilities_rejected_before_emission(self):
        schema, case = tiny_schema(), tiny_case()
        model = ControlledPredictor(schema)
        support = np.ones((1, 2), dtype=np.bool_)
        bad = [m.Prediction(np.asarray([p], dtype=float), support) for p in (
            [.5, .5, float("nan"), 0], [.5, .5, float("inf"), 0],
            [.5, .5, -.1, 1.1], [.5, .5, .2, .2], [.5, .5, 1.])]
        bad.append(m.Prediction(np.asarray([[.5, .5, .5, .5]]), support.astype(int)))
        for index, prediction in enumerate(bad):
            with self.subTest(index=index), patch.object(model, "predict_batch", return_value=prediction):
                with self.assertRaises(ValueError):
                    reconstruct_case(case, model, selected(model))


def provider_fixture(root, schema, rows=(), *, data=None, config_changes=None):
    """Static controlled Features, never represented as actual migrate output."""
    data = ("".join(json.dumps(row) + "\n" for row in rows).encode() if data is None else data)
    path = root / "features.jsonl"
    path.write_bytes(data)
    config = {"format": m.PROVIDER_FORMAT, "path": path.name,
              "sha256": hashlib.sha256(data).hexdigest(),
              "query_schema_fingerprint": m.query_schema_fingerprint(schema),
              "expectedProjectionSpaceId": schema.expectedProjectionSpaceId}
    config.update(config_changes or {})
    config_path = root / "provider.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def controlled_feature(schema):
    space = schema.expectedProjectionSpaceId
    return {"identity": "controlled-output-fixture", "sourceRef": {"id": "fixture", "revision": 1},
            "spaceId": space, "values": [i / 1024 for i in range(384)],
            "targetSpace": {"id": space, "dimension": 384}}


class ProjectionProviderTests(LightMechanismTest):
    def real_schema(self, base=None):
        return replace(base or tiny_schema(), expectedProjectionSpaceId="fixture-migrate-output/v1")

    def tiny_examples(self, schema):
        return [m.Example("literal-" + split, split, 0,
                          {v.key: v.categories[0] for v in schema.fields},
                          {v.key: v.categories[0] for v in schema.cues})
                for split in ("train", "dev", "validation")]

    def test_query_digest_ignores_hidden_payload_space_and_optional_encoding(self):
        base, case = tiny_schema(), tiny_case()

        class HiddenReadTrap(dict):
            def get(self, key, default=None):
                if key == "detail":
                    raise AssertionError("hidden value read")
                return super().get(key, default)

            def __getitem__(self, key):
                if key == "detail":
                    raise AssertionError("hidden value read")
                return super().__getitem__(key)

        hidden = HiddenReadTrap(anchor="left", detail=object())
        query = m.provider_query(hidden, case.observed_mask, case.cue_values, base)
        self.assertEqual(set(query), {"format", "query_schema_fingerprint", "query_key",
                                      "observed_values", "observed_mask", "cue_values"})
        self.assertEqual(query["observed_values"], {"anchor": "left"})
        payload = {k: v for k, v in query.items() if k != "query_key"}
        expected = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                             separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        self.assertEqual(query["query_key"], expected)
        self.assertEqual(query["query_schema_fingerprint"], base.fingerprint)
        for schema in (tiny_schema(True), self.real_schema()):
            other = m.provider_query({"anchor": "left", "detail": "d1"}, case.observed_mask,
                                     case.cue_values, schema, include_base_encoding=True)
            self.assertEqual(other.pop("base_encoding"), m.encode(hidden, case.observed_mask,
                                                                  case.cue_values, base).tolist())
            self.assertEqual(other, query)
            self.assertNotEqual(schema.fingerprint, base.fingerprint)
        for values, mask, cues in (({"anchor": "right"}, case.observed_mask, case.cue_values),
                                   ({}, {"anchor": False, "detail": False}, case.cue_values),
                                   (hidden, case.observed_mask, {"switch": "off"})):
            self.assertNotEqual(m.provider_query(values, mask, cues, base)["query_key"], expected)
        with self.assertRaises(ValueError):
            m.provider_query(hidden, {"anchor": True}, {}, base)
        with self.assertRaises(ValueError):
            m.provider_query(hidden, case.observed_mask, {"family": "forbidden"}, base)

    def test_loaded_once_three_consumers_and_nested_copy_isolation(self):
        schema, case = self.real_schema(), tiny_case()
        query = m.provider_query(case.observed_values, case.observed_mask, case.cue_values, schema)
        feature = controlled_feature(schema)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = provider_fixture(root, schema, [{"query_key": query["query_key"], "projection": feature}])
            original_read = Path.read_bytes
            reads = defaultdict(int)

            def count_read(path):
                reads[path.name] += 1
                return original_read(path)

            with patch.object(Path, "read_bytes", count_read):
                provider = m.FrozenProjectionProvider(config, tiny_schema())
                original_lookup = provider.lookup
                with patch.object(provider, "lookup", wraps=original_lookup) as lookup, \
                        patch.object(m, "synthetic_projection", side_effect=AssertionError("synthetic fallback")):
                    outputs = [m._conditioning_projection(case.observed_values, case.observed_mask,
                                                         case.cue_values, schema, provider) for _ in range(3)]
                self.assertEqual(outputs, [feature] * 3)
                for call in lookup.call_args_list:
                    self.assertEqual(call.args, ({"anchor": "left"}, case.observed_mask, {"switch": "on"}))
                outputs[0]["values"][0] = 123
                outputs[0]["sourceRef"]["revision"] = 2
                outputs[0]["targetSpace"]["id"] = "changed"
                self.assertEqual(outputs[1:], [feature, feature])
                (root / "features.jsonl").write_bytes(b"changed after load")
                fresh = provider.lookup(case.observed_values, case.observed_mask, case.cue_values)
                self.assertEqual((fresh["status"], fresh["projection"]), ("FOUND", feature))
                metadata = provider.metadata
                metadata["sha256"] = "changed"
                self.assertNotEqual(provider.metadata["sha256"], "changed")
            self.assertEqual(dict(reads), {"provider.json": 1, "features.jsonl": 1})
            with self.assertRaises(TypeError):
                provider._rows[query["query_key"]] = "changed"

    def test_config_hash_schema_space_and_jsonl_rejections(self):
        schema, case = self.real_schema(), tiny_case()
        query = m.provider_query(case.observed_values, case.observed_mask, case.cue_values, schema)
        row = {"query_key": query["query_key"], "projection": controlled_feature(schema)}
        for changes in ({"format": "other"}, {"sha256": "bad"}, {"sha256": "A" * 64},
                        {"sha256": "0" * 64}, {"query_schema_fingerprint": "0" * 64},
                        {"expectedProjectionSpaceId": m.SYNTHETIC_SPACE},
                        {"expectedProjectionSpaceId": "other"}, {"extra": True}):
            with self.subTest(config=changes), tempfile.TemporaryDirectory() as temp:
                config = provider_fixture(Path(temp), schema, [row], config_changes=changes)
                with self.assertRaises(ValueError):
                    m.FrozenProjectionProvider(config, schema)
        line = json.dumps(row).encode()
        malformed = [line + b"\n" + line, b"\n" + line, line + b"\n\n", b" ",
                     json.dumps({**row, "query_key": "BAD"}).encode(),
                     json.dumps({**row, "projection": None}).encode(),
                     json.dumps({**row, "gold": {}}).encode(),
                     b'{"query_key":"' + query["query_key"].encode() + b'","query_key":"duplicate","projection":null}']
        for data in malformed:
            with self.subTest(data=data[:60]), tempfile.TemporaryDirectory() as temp:
                config = provider_fixture(Path(temp), schema, data=data)
                with self.assertRaises(ValueError):
                    m.FrozenProjectionProvider(config, schema)
        for ending in (b"", b"\n", b"\r\n"):
            with tempfile.TemporaryDirectory() as temp:
                config = provider_fixture(Path(temp), schema, data=line + ending)
                self.assertEqual(m.FrozenProjectionProvider(config, schema).metadata["rows"], 1)

    def test_provider_feature_contract_including_revision_bounds(self):
        schema = self.real_schema()
        feature = controlled_feature(schema)
        invalid = []
        for revision in (0, -1, 2**53, True, "1", 1.0):
            invalid.append({**feature, "sourceRef": {"id": "fixture", "revision": revision}})
        invalid += [{**feature, "values": [0.] * 383}, {**feature, "values": [0.] * 385},
                    {**feature, "values": [True] * 384}, {**feature, "values": [1e40] * 384},
                    {**feature, "values": [float("nan")] * 384},
                    {**feature, "targetSpace": {"id": "other", "dimension": 384}},
                    {**feature, "targetSpace": {"id": schema.expectedProjectionSpaceId, "dimension": 384.0}},
                    {**feature, "identity": ""}, {**feature, "sourceRef": {"id": "x"}}]
        for item in invalid:
            with self.subTest(feature=item.keys()), tempfile.TemporaryDirectory() as temp:
                config = provider_fixture(Path(temp), schema, [{"query_key": "a" * 64, "projection": item}])
                with self.assertRaises(ValueError):
                    m.FrozenProjectionProvider(config, schema)
        for revision in (1, 2**53 - 1):
            with tempfile.TemporaryDirectory() as temp:
                valid = {**feature, "sourceRef": {"id": "fixture", "revision": revision}}
                config = provider_fixture(Path(temp), schema, [{"query_key": "a" * 64, "projection": valid}])
                self.assertEqual(m.FrozenProjectionProvider(config, schema).metadata["rows"], 1)


    def test_export_small_visible_stream_parity_and_case_copy_isolation(self):
        schema = self.real_schema()
        examples = self.tiny_examples(schema)
        recipe = replace(m.FROZEN_RECIPE, updates=2, batch_size=3, mask_rates=(.5,))
        train = [examples[0]]
        samples = list(m.visible_training_stream(train, schema, 17, recipe))
        self.assertEqual(len(samples), 6)
        expected = {m.provider_query(values, mask, cues, schema)["query_key"]
                    for _, values, mask, cues in samples}
        plain_cases = []
        for split in ("dev", "validation"):
            plain_cases += m.make_cases(examples, tiny_schema(), split, recipe)
        expected.update(m.provider_query(c.observed_values, c.observed_mask, c.cue_values, schema)["query_key"]
                        for c in plain_cases if any(c.observed_mask.values()))
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(m, "synthetic_projection", side_effect=AssertionError("synthetic fallback")):
            root = Path(temp)
            path = root / "queries.jsonl"
            receipt = m.export_provider_queries(path, 17, examples=examples, schema=schema,
                                                recipe=recipe, include_base_encoding=True)
            original_bytes = path.read_bytes()
            queries = [json.loads(line) for line in original_bytes.splitlines()]
            self.assertEqual([q["query_key"] for q in queries], sorted(expected))
            self.assertEqual(receipt["unique_queries"], len(expected))
            self.assertEqual(receipt["sha256"], hashlib.sha256(original_bytes).hexdigest())
            for query in queries:
                self.assertEqual(set(query), {"query_key", "format", "query_schema_fingerprint",
                                              "observed_values", "observed_mask", "cue_values", "base_encoding"})
                self.assertTrue(all(query["observed_mask"][key] for key in query["observed_values"]))
                self.assertEqual(len(query["base_encoding"]), schema.base_width)
            with self.assertRaises(FileExistsError):
                m.export_provider_queries(path, 17, examples=examples, schema=schema, recipe=recipe)
            self.assertEqual(path.read_bytes(), original_bytes)
            config = provider_fixture(root, schema, [{"query_key": q["query_key"],
                                                       "projection": controlled_feature(schema)} for q in queries])
            provider = m.FrozenProjectionProvider(config, schema)
            coverage = m.projection_provider_coverage(examples, schema, 17, provider, recipe)
            self.assertEqual(coverage["status"], "COMPLETE")
            self.assertEqual(coverage["required_unique_queries"], len(expected))
            self.assertEqual(coverage["by_split"]["train"]["required_occurrences"], 6)
            for split in ("dev", "validation"):
                self.assertEqual(coverage["by_split"][split]["zero_observation_skipped"], 1)
                cases = m.make_cases(examples, schema, split, recipe, provider)
                active = [c for c in cases if any(c.observed_mask.values())]
                self.assertEqual(len(active), 3)
                self.assertEqual([c.conditioning_projection for c in active], [controlled_feature(schema)] * 3)
                active[0].conditioning_projection["values"][0] = 123
                self.assertEqual(active[1].conditioning_projection, controlled_feature(schema))
            with self.assertRaises(ValueError):
                m.export_provider_queries(root / "sealed.jsonl", 17, examples=[replace(examples[0], split="sealed")],
                                          schema=schema, recipe=recipe)
            self.assertFalse((root / "sealed.jsonl").exists())

    def test_explicit_missing_without_synthetic_fallback_and_zero_controls_skip_lookup(self):
        schema, case = self.real_schema(), tiny_case()
        with tempfile.TemporaryDirectory() as temp:
            provider = m.FrozenProjectionProvider(provider_fixture(Path(temp), schema), schema)
            with patch.object(m, "synthetic_projection", side_effect=AssertionError("synthetic fallback")):
                lookup = provider.lookup(case.observed_values, case.observed_mask, case.cue_values)
                self.assertEqual((lookup["status"], lookup["projection"]), ("MISSING", None))
                with self.assertRaises(m.MissingProjectionError) as caught:
                    m._conditioning_projection(case.observed_values, case.observed_mask, case.cue_values,
                                               schema, provider)
                self.assertEqual(caught.exception.missing_query_keys, (lookup["query_key"],))
                with self.assertRaises(ValueError):
                    m._conditioning_projection(case.observed_values, case.observed_mask, case.cue_values, schema, None)
                with patch.object(provider, "lookup", side_effect=AssertionError("zero lookup")):
                    cases = m.make_cases(self.tiny_examples(schema), schema, "dev",
                                         replace(m.FROZEN_RECIPE, mask_rates=()), provider)
                model = ControlledPredictor(schema)
                with patch.object(model, "predict_batch", side_effect=AssertionError("zero predictor")):
                    for zero in cases:
                        self.assertIsNone(zero.conditioning_projection)
                        out = reconstruct_case(zero, model, selected(model))
                        self.assertTrue(all(f["reason"] == "no_original_observations" for f in out["fields"]))

    def test_missing_coverage_is_frozen_in_plan_before_any_fit(self):
        schema = self.real_schema(m.synthetic_schema())
        examples = self.tiny_examples(schema)
        recipe = replace(m.FROZEN_RECIPE, updates=1, batch_size=2, mask_rates=(.5,))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = provider_fixture(root, schema)
            provider = m.FrozenProjectionProvider(config, schema)
            expected = m.projection_provider_coverage(examples, schema, 17, provider, recipe)
            with patch.object(m, "make_examples", return_value=examples), patch.object(m, "FROZEN_RECIPE", recipe):
                with self.assertRaises(m.MissingProjectionError) as caught:
                    m.run_experiment(root, 17, projection_provider_config=config)
                m.fit_nearest.assert_not_called()
                m.train_torch.assert_not_called()
                m._torch.assert_not_called()
                plan_bytes = (root / "plan.json").read_bytes()
                plan = json.loads(plan_bytes)
                self.assertEqual(plan["projection_coverage"], expected)
                self.assertEqual(caught.exception.coverage, expected)
                self.assertGreater(expected["missing_unique_queries"], 0)
                self.assertEqual(expected["found_unique_queries"], 0)
                self.assertEqual(plan["projection_provider"], provider.metadata)
                self.assertEqual(plan["state"], "NOT_RUN")
                with self.assertRaises(FileExistsError):
                    m.run_experiment(root, 17, projection_provider_config=config)
                self.assertEqual((root / "plan.json").read_bytes(), plan_bytes)
                self.assertFalse((root / "result.json").exists())

    def test_complete_plan_passes_same_provider_to_cases_and_stops_at_first_fit(self):
        schema = self.real_schema(m.synthetic_schema())
        examples = self.tiny_examples(schema)
        recipe = replace(m.FROZEN_RECIPE, updates=1, batch_size=2, mask_rates=(.5,))

        class StopBeforeFit(Exception):
            pass

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            requests = {q["query_key"]: q for _, q in m._required_provider_queries(examples, schema, 17, recipe)
                        if q is not None}
            config = provider_fixture(root, schema, [{"query_key": key, "projection": controlled_feature(schema)}
                                                      for key in requests])
            provider = m.FrozenProjectionProvider(config, schema)

            def stop(examples_arg, schema_arg, seed, recipe_arg, provider_arg):
                self.assertIs(provider_arg, provider)
                self.assertEqual(schema_arg.fingerprint, schema.fingerprint)
                plan = json.loads((root / "plan.json").read_bytes())
                self.assertEqual(plan["projection_coverage"]["status"], "COMPLETE")
                raise StopBeforeFit

            with patch.object(m, "make_examples", return_value=examples), \
                    patch.object(m, "FROZEN_RECIPE", recipe), \
                    patch.object(m, "make_cases", wraps=m.make_cases) as cases, \
                    patch.object(m, "fit_nearest", side_effect=stop):
                with self.assertRaises(StopBeforeFit):
                    m.run_experiment(root, 17, projection_provider=provider)
                self.assertEqual(cases.call_count, 2)
                self.assertTrue(all(call.args[-1] is provider for call in cases.call_args_list))
                m.train_torch.assert_not_called()
                m._torch.assert_not_called()
            with patch.object(m.argparse.ArgumentParser, "error", side_effect=ValueError("exclusive options")):
                with self.assertRaisesRegex(ValueError, "exclusive options"):
                    m.main(["experiment", "--output-dir", str(root), "--seed", "17",
                            "--synthetic-projection", "--projection-provider-config", str(config)])


class SyntheticFamilyTests(LightMechanismTest):
    @classmethod
    def setUpClass(cls):
        # The sole larger fixture is a deterministic metadata scan: no model/data evaluation.
        cls.examples = m.make_examples()

    def test_family_partition_translation_and_mask_siblings(self):
        families = defaultdict(list)
        for ex in self.examples:
            families[ex.family].append(ex)
            self.assertEqual(ex.split, m.split_family(ex.family))
        self.assertEqual(len(families), 256)
        self.assertEqual(len(self.examples), 2048)
        split_sets = {split: {ex.family for ex in self.examples if ex.split == split}
                      for split in ("train", "dev", "validation")}
        for first, second in (("train", "dev"), ("train", "validation"), ("dev", "validation")):
            self.assertTrue(split_sets[first].isdisjoint(split_sets[second]))
        for siblings in families.values():
            self.assertEqual(len({ex.split for ex in siblings}), 1)
            self.assertEqual({ex.replica for ex in siblings}, set(range(8)))
            self.assertEqual(len({m.digest(ex.cues) for ex in siblings}), 1)
        self.assertEqual(m.LANGUAGES, ("zh", "en", "ja"))
        self.assertEqual(set(m.LABELS), set(m.LANGUAGES))
        schema = m.synthetic_schema()
        for split in split_sets:
            family = sorted(split_sets[split])[0]
            # Two detail siblings, four masks and three language labels only.
            cases = m.make_cases(families[family][:2], schema, split)
            grouped = defaultdict(list)
            masks = defaultdict(list)
            for case in cases:
                self.assertEqual((case.family, case.split), (family, split))
                grouped[(case.gold["inscription"], case.scenario)].append(case)
                masks[case.scenario].append(case.observed_mask)
                if case.scenario == "zero-observations":
                    self.assertFalse(any(case.observed_mask.values()))
                else:
                    self.assertTrue(any(case.observed_mask.values()))
                    self.assertFalse(all(case.observed_mask.values()))
            for siblings in grouped.values():
                self.assertEqual({c.language for c in siblings}, set(m.LANGUAGES))
                encoded = [m.encode(c.observed_values, c.observed_mask, c.cue_values, schema) for c in siblings]
                for x in encoded[1:]:
                    np.testing.assert_array_equal(encoded[0], x)
            for siblings in masks.values():
                self.assertTrue(all(mask == siblings[0] for mask in siblings))
        with self.assertRaises(ValueError):
            m.make_cases([], schema, "sealed")

    def test_irreducible_detail_has_identical_visible_inputs_for_eight_targets(self):
        schema = m.synthetic_schema(True)
        siblings = self.examples[:8]
        mask = {v.key: v.key == "shape" for v in schema.fields}
        vectors = []
        for ex in siblings:
            projection = m.synthetic_projection(ex.values, mask, ex.cues, schema)
            vectors.append(m.encode(ex.values, mask, ex.cues, schema, projection))
        self.assertEqual({ex.values["inscription"] for ex in siblings}, {f"i{i}" for i in range(8)})
        for x in vectors[1:]:
            np.testing.assert_array_equal(vectors[0], x)
        # With the same input for eight equiprobable targets, any single constant
        # emitted detail is right on exactly 1/8. This is not a measured model score.
        self.assertEqual(sum(ex.values["inscription"] == "i0" for ex in siblings), 1)

    def test_xor_and_rare_conditional_rules_and_train_only_rarity(self):
        for ex in self.examples:
            a, b = (int(ex.cues[key] == "on") for key in ("switch_a", "switch_b"))
            z = int(ex.cues["zone"] == "z1")
            self.assertEqual(ex.values["shape"], ("round", "square")[a ^ b])
            self.assertEqual(ex.values["tone"], f"t{(a ^ b) + 2*z}")
            self.assertEqual(ex.values["badge"] == "rare", a == 1 and ex.cues["beacon"] == "b0")
        train = [ex for ex in self.examples if ex.split == "train"]
        frozen = m.freeze_rare(train, m.synthetic_schema())
        rare_count = sum(ex.values["badge"] == "rare" for ex in train)
        self.assertEqual(frozen["counts"]["badge"]["rare"], rare_count)
        self.assertEqual("rare" in frozen["values"]["badge"], 0 < rare_count / len(train) <= .05)
        with self.assertRaises(ValueError):
            m.freeze_rare([next(ex for ex in self.examples if ex.split == "dev")], m.synthetic_schema())


class NearestMechanismTests(LightMechanismTest):
    def fixture_rows(self, same_anchor=False):
        schema = tiny_schema()
        anchors = ("left", "left" if same_anchor else "right")
        x = np.stack([m.encode({"anchor": anchor, "detail": f"d{i}"},
                               {"anchor": True, "detail": True}, {"switch": "on"}, schema)
                      for i, anchor in enumerate(anchors)])
        y = np.asarray([[0, 0], [int(not same_anchor), 1]], dtype=np.int64)
        return schema, x, y

    def test_superset_matching_uses_only_visible_query_and_reports_support(self):
        schema, x, y = self.fixture_rows()
        model = m.NearestExemplar(schema, max_distance=0).fit_arrays(x, y)
        case = tiny_case(observed_values={"anchor": "left", "detail": "d1"})
        out = reconstruct_case(case, model, selected(model))
        self.assertEqual(out["fields"][1]["value"], "d0")
        self.assertTrue(out["fields"][1]["predictor_supported"])
        self.assertEqual(out["nearest_match_count"], 1)
        collected = m._collect([case], schema, model)
        self.assertEqual(collected.match_counts.tolist(), [1])
        self.assertTrue(collected.supported.all())
        counts = m.aggregate([case], [out], schema, literal_rare(schema))["total"]["all"]
        self.assertEqual((counts["supported_missing"], counts["support_coverage"]), (1, 1.))

    def test_ambiguous_ties_keep_distribution_and_abstain_independent_of_row_order(self):
        schema, x, y = self.fixture_rows(same_anchor=True)
        model = m.NearestExemplar(schema, max_distance=0).fit_arrays(x, y)
        other = m.NearestExemplar(schema, max_distance=0).fit_arrays(x[::-1], y[::-1])
        case = tiny_case()
        out = reconstruct_case(case, model, selected(model, .5, 1.))
        reverse = reconstruct_case(case, other, selected(other, .5, 1.))
        self.assertEqual(out["fields"], reverse["fields"])
        self.assertEqual(out["nearest_match_count"], 2)
        self.assertEqual(out["fields"][1]["probabilities"], {"d0": .5, "d1": .5})
        self.assertEqual((out["fields"][1]["status"], out["fields"][1]["reason"]), ("unknown", "uncertain"))

    def test_no_match_or_missing_query_dimension_has_zero_support(self):
        schema, x, y = self.fixture_rows(same_anchor=True)
        model = m.NearestExemplar(schema, max_distance=0).fit_arrays(x, y)
        case = tiny_case(observed_values={"anchor": "right", "detail": None})
        out = reconstruct_case(case, model, selected(model))
        self.assertEqual(out["nearest_match_count"], 0)
        self.assertEqual(out["fields"][1]["reason"], "unsupported")
        self.assertFalse(out["fields"][1]["predictor_supported"])
        np.testing.assert_array_equal(list(out["fields"][1]["probabilities"].values()), [.5, .5])
        # The stored rows lack the query's cue: a partial overlap is not support.
        x[:, 6:9] = 0
        model.fit_arrays(x, y)
        out = reconstruct_case(tiny_case(), model, selected(model))
        self.assertEqual(out["nearest_match_count"], 0)

    def test_projection_presence_and_no_observation_queries(self):
        schema = tiny_schema(True)
        case = tiny_case()
        projection = m.synthetic_projection(case.observed_values, case.observed_mask, case.cue_values, schema)
        plain = m.encode(case.observed_values, case.observed_mask, case.cue_values, schema)
        with_projection = m.encode(case.observed_values, case.observed_mask, case.cue_values, schema, projection)
        model = m.NearestExemplar(schema, max_distance=0).fit_arrays([plain], [[0, 0]])
        self.assertEqual(model.predict_batch(with_projection[None]).match_counts.tolist(), [0])
        model.fit_arrays([with_projection], [[0, 0]])
        self.assertEqual(model.predict_batch(plain[None]).match_counts.tolist(), [1])
        self.assertEqual(model.predict_batch(with_projection[None]).match_counts.tolist(), [1])
        zero = m.encode(case.observed_values, {"anchor": False, "detail": False}, case.cue_values, schema, projection)
        self.assertFalse(model.predict_batch(zero[None]).supported.any())

    def test_literal_two_row_fit_calibrate_save_load_without_finalize(self):
        schema, x, y = self.fixture_rows()
        model = m.NearestExemplar(schema, max_distance=0).fit_arrays(x, y)
        self.assertEqual(model.model_id, m._model_id(model))
        cases = [tiny_case(), tiny_case("two", observed_values={"anchor": "right", "detail": None},
                                       gold={"anchor": "right", "detail": "d1"})]
        recipe = replace(m.FROZEN_RECIPE, temperatures=(1.,), thresholds=(.9,), min_emitted=1,
                         max_false_detail_rate=0.)
        profile, grid = m.calibrate(model, cases, schema, recipe)
        self.assertEqual(profile.state, "DEV_SELECTED")
        self.assertEqual((grid[0]["missing"], grid[0]["emitted"]), (2, 2))
        with tempfile.TemporaryDirectory() as temp:
            artifact = Path(temp) / "two-row.npz"
            m.save_artifact(artifact, model, profile)
            original_bytes = artifact.read_bytes()
            loaded, loaded_profile = m.load_artifact(artifact, schema)
            self.assertEqual(model.model_id, loaded.model_id)
            self.assertEqual(asdict(profile), asdict(loaded_profile))
            np.testing.assert_array_equal(loaded.x, x)
            np.testing.assert_array_equal(loaded.y, y)
            self.assertEqual(loaded.cost["sample_exposures"], 2)
            self.assertEqual(loaded.cost["model_storage_bytes"], x.nbytes + y.nbytes)
            for case in cases:
                self.assertEqual(reconstruct_case(case, model, profile), reconstruct_case(case, loaded, loaded_profile))
            with self.assertRaises(FileExistsError):
                m.save_artifact(artifact, loaded, loaded_profile)
            self.assertEqual(artifact.read_bytes(), original_bytes)
            with self.assertRaises(ValueError):
                m.load_artifact(artifact, tiny_schema(True))
            loaded.y[0, 1] = 1
            with self.assertRaises(ValueError):
                m.save_artifact(Path(temp) / "changed.npz", loaded, loaded_profile)
            self.assertFalse((Path(temp) / "changed.npz").exists())

    def test_invalid_array_payload_and_cap_are_rejected_without_large_fixtures(self):
        schema, x, y = self.fixture_rows()
        model = m.NearestExemplar(schema)
        with self.assertRaises(ValueError):
            model.fit_arrays(x, y.astype(float) + .2)
        invalid = x.copy()
        invalid[0, 5] = 0  # nonzero categorical payload under an absent flag
        with self.assertRaises(ValueError):
            model.fit_arrays(invalid, y)
        with patch.object(m, "MODEL_STATE_CAP_BYTES", x.nbytes + y.nbytes - 1):
            with self.assertRaises(ValueError):
                model.fit_arrays(x, y)
        self.assertFalse(model.trained)


class MetricCalibrationTests(LightMechanismTest):
    def test_hand_computed_emission_abstention_and_rare_denominators(self):
        schema = tiny_schema()
        cases = [tiny_case("correct", language="zh", scenario="mask-a"),
                 tiny_case("wrong", language="en", scenario="mask-a", gold={"anchor": "left", "detail": "d1"}),
                 tiny_case("unknown", language="ja", scenario="mask-b", gold={"anchor": "left", "detail": "d1"})]
        outputs = []
        for case, probabilities in zip(cases, ((.99, .01), (.99, .01), (.5, .5))):
            model = ControlledPredictor(schema, probabilities)
            outputs.append(reconstruct_case(case, model, selected(model)))
        metrics = m.aggregate(cases, outputs, schema, literal_rare(schema, ("d1",)))
        total = metrics["total"]["all"]
        self.assertEqual((total["missing"], total["emitted"], total["correct_emitted"],
                          total["wrong_emitted"], total["abstained"]), (3, 2, 1, 1, 1))
        self.assertAlmostEqual(total["masked_fidelity"], 1 / 3)
        self.assertAlmostEqual(total["coverage"], 2 / 3)
        self.assertEqual(total["conditional_false_detail_rate"], .5)
        self.assertAlmostEqual(total["false_per_missing"], 1 / 3)
        self.assertEqual((total["rare_missing"], total["rare_correct"], total["rare_recall"]), (2, 0, 0.))
        self.assertAlmostEqual(total["nll"], (-math.log(.99) - math.log(.01) - math.log(.5)) / 3)
        self.assertAlmostEqual(total["brier"], (2 * .01**2 + 2 * .99**2 + .5) / 3)
        self.assertEqual(total["observed_preservation"], 1.)
        self.assertEqual({k: v["missing"] for k, v in metrics["language"].items()}, {"zh": 1, "en": 1, "ja": 1})
        self.assertEqual({k: v["missing"] for k, v in metrics["scenario"].items()}, {"mask-a": 2, "mask-b": 1})
        self.assertEqual(metrics["field"]["detail"]["missing"], 3)
        self.assertEqual(metrics["field"]["anchor"]["missing"], 0)
        self.assertIsNone(metrics["field"]["anchor"]["nll"])
        self.assertIsNone(metrics["language"]["zh"]["rare_recall"])

    def test_all_abstain_keeps_missing_scores_and_null_empty_rare_denominator(self):
        schema, case = tiny_schema(), tiny_case()
        model = ControlledPredictor(schema, (.5, .5), supported=False)
        output = reconstruct_case(case, model, selected(model))
        counts = m.aggregate([case], [output], schema, literal_rare(schema))["total"]["all"]
        self.assertEqual((counts["missing"], counts["emitted"], counts["abstained"]), (1, 0, 1))
        self.assertEqual((counts["masked_fidelity"], counts["coverage"], counts["false_per_missing"]), (0., 0., 0.))
        self.assertIsNone(counts["conditional_false_detail_rate"])
        self.assertIsNone(counts["rare_recall"])
        self.assertAlmostEqual(counts["nll"], math.log(2))
        self.assertAlmostEqual(counts["brier"], .5)
        self.assertEqual(counts["support_coverage"], 0.)
        broken = deepcopy(output)
        broken["fields"][1]["probabilities"] = {"d0": -.1, "d1": 1.1}
        with self.assertRaises(ValueError):
            m.aggregate([case], [broken], schema, literal_rare(schema))
        with self.assertRaises(ValueError):
            m.aggregate([replace(case, language="es")], [output], schema, literal_rare(schema))

    def test_calibration_counts_canonical_missing_and_gated_zero_observations(self):
        schema, model = tiny_schema(), ControlledPredictor(tiny_schema())
        case = tiny_case()
        zero = tiny_case("zero", observed_values={}, observed_mask={"anchor": False, "detail": False})
        clones = [replace(case, case_id="translation-" + language, language=language) for language in ("zh", "ja")]
        recipe = replace(m.FROZEN_RECIPE, temperatures=(1.,), thresholds=(.9,), min_emitted=1)
        profile, grid = m.calibrate(model, [case, zero, *clones], schema, recipe)
        self.assertEqual(profile.state, "DEV_SELECTED")
        self.assertEqual(len(grid), 1)
        self.assertEqual((grid[0]["missing"], grid[0]["emitted"], grid[0]["wrong"]), (3, 1, 0))
        self.assertAlmostEqual(grid[0]["coverage"], 1 / 3)
        self.assertAlmostEqual(grid[0]["nll"], (-math.log(.99) + 2 * math.log(2)) / 3)
        self.assertEqual(sum(len(x) for x in model.inputs), 1)
        no_profile, _ = m.calibrate(model, [case, zero, *clones], schema, replace(recipe, min_emitted=2))
        self.assertEqual(no_profile.state, "NO_ELIGIBLE_PROFILE")
        self.assertEqual(reconstruct_case(case, model, no_profile)["fields"][1]["status"], "unknown")
        none_emitted, grid = m.calibrate(model, [zero], schema, replace(recipe, min_emitted=0))
        self.assertEqual(none_emitted.state, "NO_ELIGIBLE_PROFILE")
        self.assertIsNone(grid[0]["conditional_false_detail_rate"])

    def test_dev_only_profile_identity_and_no_translation_count_inflation(self):
        schema, model = tiny_schema(), ControlledPredictor(tiny_schema())
        for split in ("train", "validation", "sealed"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                m.calibrate(model, [tiny_case(split=split)], schema)
        with self.assertRaises(ValueError):
            m.calibrate(model, [tiny_case(language="zh")], schema)
        with self.assertRaises(ValueError):
            m.calibrate(model, [tiny_case(), tiny_case("invalid-label", language="es")], schema)
        with self.assertRaises(ValueError):
            m.calibrate(model, [tiny_case(), tiny_case()], schema)
        with self.assertRaises(ValueError):
            reconstruct_case(tiny_case(), model, replace(selected(model), model_id="another-fit"))


class RecipeAndArtifactPlanTests(LightMechanismTest):
    def test_planned_real_parameter_and_numeric_state_arithmetic(self):
        for projection, width, mlp, linear, capacity in (
                (False, 55, 177044, 1120, 4096), (True, 440, 324884, 8820, 2212)):
            schema = m.synthetic_schema(projection)
            with self.subTest(projection=projection):
                self.assertEqual(schema.input_width, width)
                self.assertEqual(schema.output_width, 20)
                self.assertEqual(m.planned_parameters(schema, "mlp"), mlp)
                self.assertEqual(m.planned_parameters(schema, "linear"), linear)
                self.assertTrue(100000 <= mlp <= 1000000)
                self.assertLessEqual(mlp * 4, m.MODEL_STATE_CAP_BYTES)
                self.assertEqual(m.nearest_capacity(schema), capacity)
                row_bytes = width * 4 + 6 * 8
                self.assertLessEqual(capacity * row_bytes, 4_000_000)
                if projection:
                    self.assertGreater(4096 * row_bytes, 4_000_000)
                    self.assertGreater((capacity + 1) * row_bytes, 4_000_000)
        self.assertEqual(m.FROZEN_RECIPE.seeds, (17, 29, 43))
        self.assertEqual(m.FROZEN_RECIPE.updates * m.FROZEN_RECIPE.batch_size, 64000)
        self.assertEqual(m.FROZEN_RECIPE.mask_rates, (.25, .5, .75))

    def test_import_and_recipe_cli_never_import_torch(self):
        # Independent interpreter: catches eager imports even if a parent happened
        # to have torch loaded. -B and inherited TEMP keep writes out of source.
        code = textwrap.dedent("""
            import builtins, sys
            original_import = builtins.__import__
            def guarded(name, *args, **kwargs):
                if name == 'torch' or name.startswith('torch.'):
                    raise AssertionError('torch import during recipe')
                return original_import(name, *args, **kwargs)
            builtins.__import__ = guarded
            sys.path.insert(0, sys.argv[1])
            import reconstruct
            reconstruct.main(['recipe', *sys.argv[2:]])
            assert not any(k == 'torch' or k.startswith('torch.') for k in sys.modules)
        """)
        for args in ([], ["--synthetic-projection"]):
            result = subprocess.run([sys.executable, "-B", "-c", code, str(Path(m.__file__).parent), *args],
                                    capture_output=True, text=True, check=True,
                                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"})
            recipe = json.loads(result.stdout)
            self.assertEqual(recipe["state"], "NOT_RUN")
            for name in ("actual_parameters", "training_results", "quality"):
                self.assertIsNone(recipe[name])
            self.assertEqual(recipe["formal_evaluation"], "EXTERNAL_NOT_RUN")
            self.assertFalse(recipe["language_understanding_claim"])
            self.assertEqual(recipe["languages"], ["zh", "en", "ja"])
        # Direct callable entry also prints only a plan.
        capture = io.StringIO()
        with redirect_stdout(capture):
            m.main(["recipe"])
        self.assertEqual(json.loads(capture.getvalue())["state"], "NOT_RUN")

    def test_exclusive_plan_is_frozen_in_existing_root_before_any_fit(self):
        schema = m.synthetic_schema()
        example = m.Example("plan-fixture-family", "train", 0,
                            {v.key: v.categories[0] for v in schema.fields},
                            {v.key: v.categories[0] for v in schema.cues})

        class StopBeforeFit(Exception):
            pass

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "INDEX").write_text("parent-owned fixture marker", encoding="utf-8")

            def inspect_plan(*args, **kwargs):
                plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
                self.assertEqual((plan["state"], plan["seed"], plan["device"]), ("NOT_RUN", 17, "cpu"))
                self.assertEqual(plan["recipe"]["updates"], 1000)
                self.assertEqual(plan["schema_fingerprint"], schema.fingerprint)
                self.assertEqual(plan["data_digest"], m.digest([asdict(example)]))
                self.assertEqual(plan["family_digest"], m.digest({"train": [example.family], "dev": [], "validation": []}))
                self.assertEqual(set(plan["source_sha256"]), {"reconstruct.py", "test_reconstruct.py", "PROTOCOL.md"})
                for name, sha in plan["source_sha256"].items():
                    self.assertEqual(sha, hashlib.sha256((Path(m.__file__).parent / name).read_bytes()).hexdigest())
                raise StopBeforeFit

            with patch.object(m, "make_examples", return_value=[example]), \
                    patch.object(m, "make_cases", return_value=[]), \
                    patch.object(m, "fit_nearest", side_effect=inspect_plan) as fit:
                with self.assertRaises(StopBeforeFit):
                    m.run_experiment(root, 17)
                plan_bytes = (root / "plan.json").read_bytes()
                with self.assertRaises(FileExistsError):
                    m.run_experiment(root, 17)
                self.assertEqual(fit.call_count, 1)
                self.assertEqual((root / "plan.json").read_bytes(), plan_bytes)
                self.assertEqual((root / "INDEX").read_text(encoding="utf-8"), "parent-owned fixture marker")
                self.assertEqual({p.name for p in root.iterdir()}, {"INDEX", "plan.json"})


if __name__ == "__main__":
    unittest.main()
