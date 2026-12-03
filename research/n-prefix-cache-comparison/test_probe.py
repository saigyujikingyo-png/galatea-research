"""Only stdlib/synthetic fixtures and owned localhost HTTP, never a model service."""
import copy
import json
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import probe

UUID1 = "12345678-1234-4234-8234-123456789abc"
UUID2 = "23456789-2345-4345-8345-23456789abcd"


def event(value):
    return b"data: " + probe.encoded(value) + b"\r\n\r\n"


def chunk(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def usage(cached=0, prompt=100, completion=2):
    return {"choices": [], "system_fingerprint": "synthetic-same-server",
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                      "total_tokens": prompt + completion,
                      "prompt_tokens_details": {"cached_tokens": cached}}}


def complete(cached=0, content="SYNTHETIC", total=8):
    parser = probe.SSEAccumulator()
    parser.feed(event(chunk({"role": "assistant", "content": ""})), 1)
    parser.feed(event(chunk({"reasoning": "thought"})), 2)
    parser.feed(event(chunk({"content": content}, "stop")), 4)
    parser.feed(event(usage(cached)) + b"data: [DONE]\n\n", 5)
    return parser.result(200, total)


def fixture(root):
    report = {"status": "MECHANICS_COLLECTED", "actualModelRequests": 0,
              "promptLayout": "stable-prefix", "sourceUnchanged": True, "rounds": []}
    for index in range(6):
        now = {"heard": [{"heard": f"Synthetic heard {index}", "context_role": "new_observation"}]}
        messages = [{"role": "system", "content": "SYNTHETIC PROTOCOL"},
                    {"role": "system", "content": "SYNTHETIC LEGEND"},
                    {"role": "user", "content": json.dumps({"version": 1,
                        "purpose": "bounded-cognitive-cycle-context", "identity": {"english": "Synthetic identity"},
                        "currentInput": None}, separators=(",", ":"))},
                    {"role": "user", "content": json.dumps({"now": now, "earlier": []})},
                    {"role": "system", "content": f"Synthetic now {index}"}]
        body = json.dumps({"model": "synthetic-native", "messages": messages, "max_tokens": 512,
                           "temperature": 0, "top_p": 1, "response_format": {"type": "json_schema",
                           "json_schema": {"name": "synthetic-schema", "schema": {"type": "object"}}},
                           "chat_template_kwargs": {"enable_thinking": False}}, ensure_ascii=False)
        report["rounds"].append({"requestBody": body, "requestSha256": probe.sha(body.encode()),
                                 "countedSameMessages": True})
    report_path = root / "native.json"
    probe.write_json(report_path, report)
    evidence_path = root / "owner-runtime.json"
    probe.write_json(evidence_path, {"scope": "synthetic-only; not an image attestation"})
    ref = {"path": report_path.name, "sha256": probe.sha(report_path.read_bytes())}
    plan = {"schema": probe.SCHEMA, "syntheticOnly": True, "model": "synthetic-served",
            "runtimeBinding": {"vllm": "0.31.0", "imageSha256": probe.B0_IMAGE,
                               "evidence": {"path": evidence_path.name,
                                            "sha256": probe.sha(evidence_path.read_bytes())}},
            "pairs": [{"warmer": {**ref, "round": i * 2},
                       "measured": {**ref, "round": i * 2 + 1}} for i in range(3)]}
    path = root / "plan.json"
    probe.write_json(path, plan)
    return path, probe.sha(path.read_bytes())


@contextmanager
def server(mode="normal"):
    received = []
    salts = set()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            body = probe.strict_json(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body)
            if mode == "slow-headers":
                try:
                    for byte in b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n":
                        self.connection.sendall(bytes([byte]))
                        time.sleep(0.015)
                except OSError:
                    pass
                return
            if mode == "error":
                data = b'{"error":"synthetic failure"}'
                self.send_response(500)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            cached = 80 if body["cache_salt"] in salts else 0
            salts.add(body["cache_salt"])
            data = (event(chunk({"role": "assistant", "content": ""})) +
                    event(chunk({"reasoning": "synthetic thought"})) +
                    event(chunk({"content": "synthetic answer"}, "stop")) +
                    event(usage(cached)) + b"data: [DONE]\n\n")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions", received
    finally:
        httpd.shutdown()
        httpd.server_close()
        worker.join(timeout=2)
        if worker.is_alive():
            raise AssertionError("owned synthetic server did not settle")


class PlanTests(unittest.TestCase):
    def test_exact_eighteen_balanced_salts_messages_and_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            path, pin = fixture(Path(directory))
            loaded = probe.load_plan(path, pin)
            before = copy.deepcopy(loaded)
            jobs = probe.compile_requests(loaded, UUID1)
            self.assertEqual(loaded, before)
            self.assertEqual(len(jobs), 18)
            self.assertEqual(sum(j["arm"] == "warmer" for j in jobs), 6)
            self.assertEqual([jobs[i + 1]["arm"] for i in range(0, 18, 3)].count("hit"), 3)
            for offset in range(0, 18, 3):
                warmer = jobs[offset]
                by_arm = {j["arm"]: j for j in jobs[offset + 1:offset + 3]}
                hit, miss = by_arm["hit"]["request"], by_arm["miss"]["request"]
                self.assertEqual(warmer["request"]["cache_salt"], hit["cache_salt"])
                self.assertNotEqual(hit["cache_salt"], miss["cache_salt"])
                self.assertEqual({k: v for k, v in hit.items() if k != "cache_salt"},
                                 {k: v for k, v in miss.items() if k != "cache_salt"})
                self.assertNotEqual(warmer["request"]["messages"], hit["messages"])
                self.assertEqual(hit["messages"], by_arm["hit"]["nativeRequest"]["messages"])
                self.assertEqual(hit["response_format"], by_arm["hit"]["nativeRequest"]["response_format"])
                self.assertEqual(hit["max_tokens"], 64)
                self.assertEqual(by_arm["hit"]["nativeRequest"]["max_tokens"], 512)
            used = {j["request"]["cache_salt"] for j in jobs}
            self.assertEqual(len(used), 12)
            self.assertFalse(used & {j["request"]["cache_salt"] for j in probe.compile_requests(loaded, UUID2)})

    def test_wrong_pins_native_scope_and_full_prompt_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path, pin = fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "INPUT_SHA256"):
                probe.load_plan(path, "0" * 64)
            original = probe.strict_json(path.read_bytes())
            for change, message in (("same", "FULL_PROMPT"), ("runtime", "B0_RUNTIME"),
                                    ("duplicate", "THREE_DISTINCT")):
                with self.subTest(change=change):
                    plan = copy.deepcopy(original)
                    if change == "same":
                        plan["pairs"][0]["measured"] = plan["pairs"][0]["warmer"]
                    elif change == "runtime":
                        plan["runtimeBinding"]["vllm"] = "unknown"
                    else:
                        plan["pairs"][1] = plan["pairs"][0]
                    candidate = Path(directory) / (change + ".json")
                    probe.write_json(candidate, plan)
                    with self.assertRaisesRegex(ValueError, message):
                        probe.load_plan(candidate, probe.sha(candidate.read_bytes()))

    def test_identity_current_input_and_message_roles_are_not_silently_repaired(self):
        for changed in ("identity", "heard", "role"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path, _ = fixture(root)
                report_path = root / "native.json"
                report = probe.strict_json(report_path.read_bytes())
                request = probe.strict_json(report["rounds"][1]["requestBody"])
                if changed == "identity":
                    request["messages"][2]["content"] = request["messages"][2]["content"].replace("Synthetic identity", "Different synthetic identity")
                elif changed == "heard":
                    first = probe.strict_json(report["rounds"][0]["requestBody"])
                    request["messages"][3] = first["messages"][3]
                else:
                    request["messages"][3]["role"] = "system"
                body = probe.encoded(request).decode()
                report["rounds"][1].update(requestBody=body, requestSha256=probe.sha(body.encode()))
                report_path.write_bytes(probe.encoded(report))
                plan = probe.strict_json(path.read_bytes())
                for pair in plan["pairs"]:
                    for ref in pair.values():
                        ref["sha256"] = probe.sha(report_path.read_bytes())
                path.write_bytes(probe.encoded(plan))
                with self.assertRaisesRegex(ValueError, "STABLE_IDENTITY|CURRENT_INPUT|PERCEPTION_ROLE"):
                    probe.load_plan(path, probe.sha(path.read_bytes()))

    def test_loopback_full_sequence_and_before_after_bindings(self):
        with tempfile.TemporaryDirectory() as directory, server() as (endpoint, seen):
            root = Path(directory)
            plan, pin = fixture(root)
            deadline = (datetime.now(timezone.utc) + timedelta(seconds=10)).isoformat()
            result = probe.run(plan, pin, endpoint, deadline, root / "run")
            self.assertEqual(result["status"], "RECORDED")
            self.assertEqual(len(seen), 18)
            self.assertEqual(result["notRun"], [])
            self.assertTrue(result["inputsUnchanged"])
            self.assertTrue(all(p["cacheContrast"] == "ACCEPT" for p in result["comparisons"]))
            self.assertEqual(result["sameOutputDescriptiveHitMinusMissMs"]["firstDeltaMs"]["n"], 6)
            self.assertEqual(len(list((root / "run").glob("*.sse"))), 18)
            with self.assertRaises(FileExistsError):
                probe.run(plan, pin, endpoint, deadline, root / "run")
            self.assertEqual(len(seen), 18, "refused replay made zero additional requests")

    def test_http_error_is_preserved_once_and_remaining_not_run(self):
        with tempfile.TemporaryDirectory() as directory, server("error") as (endpoint, seen):
            root = Path(directory)
            plan, pin = fixture(root)
            deadline = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
            result = probe.run(plan, pin, endpoint, deadline, root / "run")
            self.assertEqual(len(seen), 1)
            self.assertEqual(result["status"], "FAILED_OR_INCOMPLETE")
            self.assertEqual(len(result["notRun"]), 17)
            raw = next((root / "run").glob("*.sse")).read_bytes()
            self.assertIn(b"synthetic failure", raw)
            self.assertTrue(all(p["cacheContrast"] == "UNKNOWN" for p in result["comparisons"]))

    def test_slow_headers_cannot_extend_absolute_request_deadline(self):
        with tempfile.TemporaryDirectory() as directory, server("slow-headers") as (endpoint, seen):
            start = time.monotonic()
            result = probe.post_sse(endpoint, {"synthetic": True}, start + 0.12, Path(directory) / "raw.sse")
            self.assertEqual(result["status"], "ERROR")
            self.assertIn("DEADLINE", result["error"])
            self.assertLess(time.monotonic() - start, 0.8)
            self.assertEqual(len(seen), 1)


class StreamTests(unittest.TestCase):
    def test_role_reasoning_content_and_utf8_partial_are_distinct(self):
        s = probe.SSEAccumulator()
        s.feed(event(chunk({"role": "assistant", "content": ""})), 1)
        s.feed(event(chunk({"reasoning": "reason"})), 5)
        data = event(chunk({"content": "合成"}, "stop"))
        cut = data.index("合".encode()) + 1
        s.feed(data[:cut], 6)
        s.feed(data[cut:], 7)
        s.feed(event(usage(0)) + b"data: [DONE]\n\n", 8)
        result = s.result(200, 9)
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["times"], dict(roleOnlyMs=1, firstDeltaMs=5, firstContentMs=7,
                                              finishMs=7, doneMs=8, totalMs=9))
        self.assertEqual(result["content"], "合成")
        self.assertEqual(probe.usage_counts(result)["cached"], 0)

    def test_unknown_usage_is_never_zero_and_bad_types_are_not_counts(self):
        h, m = complete(80), complete(0)
        for value in (None, {}, {"prompt_tokens": 100, "completion_tokens": 2},
                      {"prompt_tokens": 100, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": False}},
                      {"prompt_tokens": 100, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 101}}):
            with self.subTest(value=value):
                changed = copy.deepcopy(m)
                changed["usage"] = value
                self.assertEqual(probe.assess_pair(complete(), h, changed)["cacheContrast"], "UNKNOWN")

    def test_cache_mechanism_is_separate_from_speed_and_same_output(self):
        warm, hit, miss = complete(), complete(80, total=15), complete(0, total=10)
        pair = probe.assess_pair(warm, hit, miss)
        self.assertEqual(pair["cacheContrast"], "ACCEPT")
        self.assertEqual(pair["hitMinusMissMs"]["totalMs"], 5, "a slower hit remains a negative latency result")
        self.assertEqual(pair["performanceAcceptance"], "NOT_ASSERTED")
        hit["content"] = "DIFFERENT SYNTHETIC ANSWER"
        pair = probe.assess_pair(warm, hit, miss)
        self.assertEqual(pair["cacheContrast"], "ACCEPT")
        self.assertEqual(pair["sameOutput"], "DIFFERENT")
        self.assertEqual(pair["performance"], "NOT_COMPARABLE")
        self.assertEqual(pair["hitMinusMissMs"]["totalMs"], 5)

    def test_prompt_cache_and_server_mismatch_reject_observed_contrast(self):
        for mutation in ("hit-zero", "miss-positive", "prompt", "fingerprint"):
            with self.subTest(mutation=mutation):
                h, m = complete(80), complete(0)
                if mutation == "hit-zero":
                    h["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
                elif mutation == "miss-positive":
                    m["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
                elif mutation == "prompt":
                    m["usage"]["prompt_tokens"] = 101
                    m["usage"]["total_tokens"] = 103
                else:
                    m["fingerprints"] = ["different-server"]
                self.assertEqual(probe.assess_pair(complete(), h, m)["cacheContrast"], "REJECTED")

    def test_missing_done_truncation_empty_and_stream_error_preserved(self):
        s = probe.SSEAccumulator()
        s.feed(event(chunk({"content": "partial"})), 1)
        self.assertEqual(s.result(200, 2)["status"], "INCOMPLETE")
        s.feed(event(chunk({}, "length")) + event(usage()) + b"data: [DONE]\n\n", 3)
        self.assertEqual(s.result(200, 4)["status"], "TRUNCATED")
        self.assertEqual(probe.assess_pair(complete(), s.result(200, 4), complete())["cacheContrast"], "UNKNOWN")
        empty = probe.SSEAccumulator()
        empty.feed(event(chunk({}, "stop")) + event(usage()) + b"data: [DONE]\n\n", 2)
        self.assertEqual(empty.result(200, 3)["status"], "EMPTY")
        with self.assertRaisesRegex(ValueError, "SSE_ERROR"):
            probe.SSEAccumulator().feed(event({"error": "synthetic"}), 1)

    def test_ambiguous_or_out_of_order_stream_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "DUPLICATE_JSON"):
            probe.SSEAccumulator().feed(b'data: {"choices":[],"choices":[]}\n\n', 1)
        with self.assertRaisesRegex(ValueError, "FINAL_USAGE_ORDER"):
            probe.SSEAccumulator().feed(event(usage()), 1)
        for invalid in (0, False, [], {}):
            with self.assertRaisesRegex(ValueError, "TEXT_DELTA"):
                probe.SSEAccumulator().feed(event(chunk({"content": invalid})), 1)
        s = probe.SSEAccumulator()
        s.feed(b"data: [DONE]\n\n", 1)
        with self.assertRaisesRegex(ValueError, "DATA_AFTER_DONE"):
            s.feed(event(chunk({"content": "late"})), 2)

    def test_even_median_and_missing_pairs_keep_fixed_denominator(self):
        jobs = [{"id": f"p{i}-{arm}", "pair": f"p{i}", "arm": arm}
                for i in range(6) for arm in ("warmer", "hit", "miss")]
        results = []
        for i, diff in enumerate((-1, 3)):
            for arm, record in (("warmer", complete()), ("hit", complete(80, total=10 + diff)),
                                ("miss", complete(0, total=10))):
                results.append({"id": f"p{i}-{arm}", **record})
        summary = probe.summarize(jobs, results)
        self.assertEqual(len(summary["comparisons"]), 6)
        self.assertEqual(len(summary["notRun"]), 12)
        stats = summary["sameOutputDescriptiveHitMinusMissMs"]["totalMs"]
        self.assertEqual(stats, {"n": 2, "median": 1.0, "min": -1, "max": 3})



def junction_fixture(root, arm="B0"):
    old_path, _ = fixture(root)
    old = probe.strict_json(old_path.read_bytes())
    common = {"tensor_parallel_size": 2, "max_model_len": 4096,
              "enable_prefix_caching": True}
    manifest = {"schema": "n-prefix-junction-runtime-v1", "model": old["model"],
                "vllm": "0.32.0", "imageSha256": probe.JUNCTION_IMAGE,
                "patchSha256": probe.JUNCTION_PATCH,
                "arms": {"B0": {**common, "speculative_config": None},
                         "MTP5": {**common, "speculative_config": {
                             "method": "mtp", "num_speculative_tokens": 5}}}}
    manifest_path = root / "manifest.json"
    probe.write_json(manifest_path, manifest)
    ref = old["pairs"][0]["warmer"]
    plan = {"schema": probe.JUNCTION_SCHEMA, "syntheticOnly": True, "model": old["model"],
            "decode": probe.JUNCTION_DECODE,
            "runtimeBinding": {k: manifest[k] for k in ("vllm", "imageSha256", "patchSha256")},
            "inputs": {key: {**ref, "round": i} for i, key in enumerate(("W", "A", "B"))}}
    plan["runtimeBinding"].update(arm=arm, configSha256=probe.config_digest(manifest["arms"][arm]),
                                  manifest={"path": manifest_path.name,
                                            "sha256": probe.sha(manifest_path.read_bytes())})
    path = root / "junction.json"
    probe.write_json(path, plan)
    return path, probe.sha(path.read_bytes())


def junction_records(cached=(0, 0, 80, 0, 80)):
    return [{"id": role, **complete(value)}
            for (role, _, _), value in zip(probe.JUNCTION_STEPS, cached)]


class JunctionTests(unittest.TestCase):
    def test_five_jobs_preserve_three_frames_and_exact_two_namespaces(self):
        with tempfile.TemporaryDirectory() as directory:
            path, pin = junction_fixture(Path(directory), "MTP5")
            loaded = probe.load_plan(path, pin)
            original = copy.deepcopy(loaded)
            jobs = probe.compile_requests(loaded, UUID1)
            self.assertEqual(loaded, original)
            self.assertEqual([j["id"] for j in jobs], [r for r, _, _ in probe.JUNCTION_STEPS])
            self.assertEqual([j["inputKey"] for j in jobs], ["W", "A", "B", "B", "B"])
            salts = [j["request"]["cache_salt"] for j in jobs]
            self.assertEqual(salts[:3], [salts[0]] * 3)
            self.assertEqual(salts[3:], [salts[3]] * 2)
            self.assertNotEqual(salts[0], salts[3])
            self.assertFalse(set(salts) & {j["request"]["cache_salt"]
                                          for j in probe.compile_requests(loaded, UUID2)})
            for job in jobs:
                self.assertEqual(job["request"]["messages"], job["nativeRequest"]["messages"])
                self.assertEqual(job["request"]["response_format"], job["nativeRequest"]["response_format"])
                self.assertEqual({k: job["request"][k] for k in probe.JUNCTION_DECODE},
                                 {"seed": 1701, "temperature": 0, "top_p": 1, "max_tokens": 128, "n": 1})
                self.assertEqual(job["engineArm"], "MTP5")
            self.assertEqual(jobs[3]["request"], jobs[4]["request"])
            self.assertEqual({k: v for k, v in jobs[2]["request"].items() if k != "cache_salt"},
                             {k: v for k, v in jobs[3]["request"].items() if k != "cache_salt"})
            self.assertEqual(len({j["messagesSha256"] for j in jobs}), 3)

    def test_runtime_manifest_rejects_image_patch_arm_configuration_and_decode_drift(self):
        for mutation, error in (("image", "RUNTIME_BINDING"), ("version", "RUNTIME_BINDING"),
                                ("patch", "RUNTIME_BINDING"), ("selected", "CONFIG_SHA256"),
                                ("common", "COMMON_CONFIG"), ("tp", "COMMON_CONFIG"),
                                ("mtp", "MTP5_SPECULATIVE"), ("b0", "B0_SPECULATIVE"),
                                ("decode", "FIXED_DECODE")):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path, _ = junction_fixture(root)
                plan = probe.strict_json(path.read_bytes())
                manifest_path = root / "manifest.json"
                manifest = probe.strict_json(manifest_path.read_bytes())
                if mutation in ("image", "version", "patch"):
                    field = {"image": "imageSha256", "version": "vllm", "patch": "patchSha256"}[mutation]
                    plan["runtimeBinding"][field] = manifest[field] = "old-or-different"
                elif mutation == "selected":
                    plan["runtimeBinding"]["configSha256"] = "0" * 64
                elif mutation == "common":
                    manifest["arms"]["MTP5"]["max_model_len"] = 8192
                elif mutation == "tp":
                    for config in manifest["arms"].values():
                        config["tensor_parallel_size"] = 1
                elif mutation == "mtp":
                    manifest["arms"]["MTP5"]["speculative_config"]["num_speculative_tokens"] = 7
                elif mutation == "b0":
                    manifest["arms"]["B0"]["speculative_config"] = {}
                else:
                    plan["decode"]["max_tokens"] = 64
                manifest_path.write_bytes(probe.encoded(manifest))
                plan["runtimeBinding"]["manifest"]["sha256"] = probe.sha(manifest_path.read_bytes())
                path.write_bytes(probe.encoded(plan))
                with self.assertRaisesRegex(ValueError, error):
                    probe.load_plan(path, probe.sha(path.read_bytes()))

    def test_three_distinct_current_frames_and_their_stable_prefix_are_required(self):
        for mutation, error in (("same", "THREE_DISTINCT"), ("identity", "STABLE_IDENTITY"),
                                ("prefix", "STABLE_PROTOCOL"), ("envelope", "ENVELOPES")):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path, _ = junction_fixture(root)
                plan = probe.strict_json(path.read_bytes())
                if mutation == "same":
                    plan["inputs"]["A"] = plan["inputs"]["W"]
                else:
                    report_path = root / "native.json"
                    report = probe.strict_json(report_path.read_bytes())
                    row = report["rounds"][2]
                    request = probe.strict_json(row["requestBody"])
                    if mutation == "identity":
                        request["messages"][2]["content"] = request["messages"][2]["content"].replace(
                            "Synthetic identity", "Other synthetic identity")
                    elif mutation == "prefix":
                        request["messages"][1]["content"] = "Changed synthetic legend"
                    else:
                        request["chat_template_kwargs"] = {"enable_thinking": True}
                    row["requestBody"] = probe.encoded(request).decode()
                    row["requestSha256"] = probe.sha(row["requestBody"].encode())
                    report_path.write_bytes(probe.encoded(report))
                    for ref in plan["inputs"].values():
                        ref["sha256"] = probe.sha(report_path.read_bytes())
                path.write_bytes(probe.encoded(plan))
                with self.assertRaisesRegex(ValueError, error):
                    probe.load_plan(path, probe.sha(path.read_bytes()))

    def test_optional_target_numbers_are_bound_not_invented(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, pin = junction_fixture(root)
            loaded = probe.load_plan(path, pin)
            self.assertIsNone(loaded["targetObservations"])
            plan = probe.strict_json(path.read_bytes())
            observation = {"runtimeManifestSha256": plan["runtimeBinding"]["manifest"]["sha256"],
                           "arm": "B0", "messagesSha256": {
                               k: probe.sha(probe.encoded(r["messages"])) for k, r in loaded["requests"].items()},
                           "tokenCounts": {"W": 1000}, "lcpTokens": {"WA": None},
                           "cacheConfig": {"mambaCacheMode": "align", "retentionInterval": 0,
                                           "groupBlockSizes": [512, 512]}}
            target = root / "target-observations.json"
            for mutation, error in ((None, None), ("arm", "OBSERVATIONS_BINDING"),
                                    ("input", "OBSERVATIONS_BINDING"), ("bool", "TOKEN_COUNTS"),
                                    ("text", "OBSERVATIONS_FIELDS")):
                with self.subTest(mutation=mutation):
                    candidate = copy.deepcopy(observation)
                    if mutation == "arm": candidate["arm"] = "MTP5"
                    if mutation == "input": candidate["messagesSha256"]["B"] = "0" * 64
                    if mutation == "bool": candidate["lcpTokens"]["WA"] = False
                    if mutation == "text": candidate["rawPrompt"] = "NOT ALLOWED"
                    target.write_bytes(probe.encoded(candidate))
                    plan["targetObservations"] = {"path": target.name, "sha256": probe.sha(target.read_bytes())}
                    path.write_bytes(probe.encoded(plan))
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            probe.load_plan(path, probe.sha(path.read_bytes()))
                    else:
                        actual = probe.load_plan(path, probe.sha(path.read_bytes()))
                        self.assertEqual(actual["targetObservations"], candidate)
                        self.assertNotIn("B", actual["targetObservations"]["tokenCounts"])
                        self.assertEqual(probe.summarize(probe.compile_requests(actual, UUID1), [])[
                            "cacheBoundaryEligibility"], "UNKNOWN_NOT_COMPUTED")

    def test_first_cross_later_cross_and_full_repeat_are_separate_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            path, pin = junction_fixture(Path(directory))
            jobs = probe.compile_requests(probe.load_plan(path, pin), UUID1)
            records = junction_records()
            records[2]["times"]["totalMs"] = 15
            result = probe.summarize(jobs, records)
            self.assertEqual([r["cacheObservation"] for r in result["observations"]],
                             ["ZERO", "ZERO", "HIT", "ZERO", "HIT"])
            self.assertEqual(result["laterCrossContrast"]["cacheContrast"], "ACCEPT")
            self.assertEqual(result["laterCrossContrast"]["hitMinusMissMs"]["totalMs"], 7)
            self.assertEqual(result["fullPromptPositive"]["cacheContrast"], "ACCEPT")
            self.assertEqual(result["observations"][2]["uncachedInputEstimate"], 20)
            self.assertTrue(all(r["actualPrefillTokens"] is None for r in result["observations"]))
            self.assertEqual(result["rootCause"], "NOT_ATTRIBUTED")
            only_full = probe.summarize(jobs, junction_records((0, 0, 0, 0, 80)))
            self.assertEqual(only_full["laterCrossContrast"]["cacheContrast"], "REJECTED")
            self.assertEqual(only_full["fullPromptPositive"]["cacheContrast"], "ACCEPT")

    def test_unknown_usage_and_truncation_never_pass_performance(self):
        with tempfile.TemporaryDirectory() as directory:
            path, pin = junction_fixture(Path(directory))
            jobs = probe.compile_requests(probe.load_plan(path, pin), UUID1)
            for role_index in range(5):
                with self.subTest(role_index=role_index):
                    records = junction_records()
                    records[role_index]["status"] = "TRUNCATED"
                    records[role_index]["finishReason"] = "length"
                    summary = probe.summarize(jobs, records)
                    if role_index < 4:
                        self.assertEqual(summary["laterCrossContrast"]["performance"], "NOT_COMPARABLE")
                    if role_index >= 3:
                        self.assertEqual(summary["fullPromptPositive"]["cacheContrast"], "UNKNOWN")
            records = junction_records()
            records[2]["usage"] = None
            summary = probe.summarize(jobs, records)
            self.assertIsNone(summary["observations"][2]["usage"])
            self.assertIsNone(summary["observations"][2]["uncachedInputEstimate"])
            self.assertEqual(summary["observations"][2]["cacheObservation"], "UNKNOWN")
            self.assertEqual(summary["laterCrossContrast"]["cacheContrast"], "UNKNOWN")

    def test_five_fixed_rows_survive_failure_and_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path, pin = junction_fixture(Path(directory))
            jobs = probe.compile_requests(probe.load_plan(path, pin), UUID1)
            summary = probe.summarize(jobs, junction_records()[:1])
            self.assertEqual((summary["planned"], summary["recorded"], len(summary["notRun"])), (5, 1, 4))
            self.assertEqual(len(summary["observations"]), 5)
            for mutation in ("server", "cap", "output"):
                with self.subTest(mutation=mutation):
                    records = junction_records()
                    if mutation == "server": records[0]["fingerprints"] = ["different-startup"]
                    if mutation == "cap":
                        records[2]["usage"].update(completion_tokens=129, total_tokens=229)
                    if mutation == "output": records[2]["content"] = "OTHER SYNTHETIC"
                    result = probe.summarize(jobs, records)
                    self.assertEqual(result["laterCrossContrast"]["performance"], "NOT_COMPARABLE")
                    self.assertEqual(result["laterCrossContrast"]["cacheContrast"],
                                     "ACCEPT" if mutation == "output" else "REJECTED")

    def test_loopback_five_only_and_exclusive_output_refuses_replay(self):
        with tempfile.TemporaryDirectory() as directory, server() as (endpoint, seen):
            root = Path(directory)
            path, pin = junction_fixture(root)
            deadline = (datetime.now(timezone.utc) + timedelta(seconds=10)).isoformat()
            result = probe.run(path, pin, endpoint, deadline, root / "run")
            self.assertEqual(result["status"], "RECORDED")
            self.assertEqual(len(seen), 5)
            self.assertEqual(result["notRun"], [])
            self.assertEqual(result["fullPromptPositive"]["cacheContrast"], "ACCEPT")
            self.assertTrue(result["inputsUnchanged"])
            self.assertIsNone(result["targetObservations"])
            sent = probe.strict_json((root / "run" / "batch-inputs.json").read_bytes())
            self.assertEqual(sent["decodeOverride"], probe.JUNCTION_DECODE)
            with self.assertRaises(FileExistsError):
                probe.run(path, pin, endpoint, deadline, root / "run")
            self.assertEqual(len(seen), 5)

    def test_loopback_error_keeps_original_and_four_not_run(self):
        with tempfile.TemporaryDirectory() as directory, server("error") as (endpoint, seen):
            root = Path(directory)
            path, pin = junction_fixture(root)
            deadline = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
            result = probe.run(path, pin, endpoint, deadline, root / "run")
            self.assertEqual(len(seen), 1)
            self.assertEqual(result["status"], "FAILED_OR_INCOMPLETE")
            self.assertEqual(len(result["notRun"]), 4)
            self.assertIn(b"synthetic failure", (root / "run" / "warmer.sse").read_bytes())
            self.assertEqual(result["fullPromptPositive"]["cacheContrast"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
