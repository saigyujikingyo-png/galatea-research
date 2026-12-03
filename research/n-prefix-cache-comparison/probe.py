"""Finite, synthetic-only prefix-cache comparison. No service lifecycle or retries."""
from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import ipaddress
import json
import math
import platform
import socket
import statistics
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

SCHEMA = "n-prefix-cache-comparison-v1"
B0_IMAGE = "bbe7045055707d1027079ed01cca40812578a235c56032d85c16108ad473384c"
JUNCTION_SCHEMA = "n-prefix-junction-diagnostic-v1"
JUNCTION_IMAGE = "4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2"
JUNCTION_PATCH = "171d9d5d34a6015af668b6785bde72d2b1e53f20122fa5e2203e28348757a360"
JUNCTION_DECODE = {"seed": 1701, "temperature": 0, "top_p": 1, "max_tokens": 128, "n": 1}
JUNCTION_STEPS = (("warmer", "W", "S"), ("first-cross", "A", "S"),
                  ("later-cross", "B", "S"), ("cold", "B", "U"),
                  ("full-repeat", "B", "U"))
MAX_INPUT = 2 * 1024 * 1024
MAX_RESPONSE = 4 * 1024 * 1024
DECODE = {"seed": 1701, "temperature": 0, "top_p": 1, "max_tokens": 64}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    def invalid(_):
        raise ValueError("NONFINITE_JSON")
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def write_json(path, value):
    with Path(path).open("xb") as f:
        f.write(encoded(value) + b"\n")


def pinned(path, expected):
    path = Path(path).resolve(strict=True)
    require(path.is_file() and path.stat().st_size <= MAX_INPUT, "INPUT_SIZE")
    raw = path.read_bytes()
    require(sha(raw) == expected, "INPUT_SHA256")
    return raw, {"path": str(path), "sha256": expected, "bytes": len(raw)}


def current_observation(messages):
    found = []
    for message in messages:
        require(isinstance(message, dict) and set(message) == {"role", "content"},
                "TEXT_MESSAGE_SHAPE")
        require(message["role"] in ("system", "user") and
                isinstance(message["content"], str), "TEXT_ONLY_NATIVE_MESSAGES")
        try:
            value = strict_json(message["content"])
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and isinstance(value.get("now"), dict) and \
                isinstance(value.get("earlier"), list):
            require(message["role"] == "user", "PERCEPTION_ROLE")
            found.append(value["now"])
    require(len(found) == 1, "PERCEPTION_NOT_UNIQUE")
    heard = found[0].get("heard")
    require(isinstance(heard, list) and len(heard) == 1 and
            isinstance(heard[0], dict) and isinstance(heard[0].get("heard"), str),
            "SYNTHETIC_CURRENT_HEARD")
    return found[0]



def config_digest(value):
    """Hash typed, key-sorted JSON; not a probe of the running service."""
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8"))


def load_junction_plan(path, plan, binding):
    require(plan.get("syntheticOnly") is True and isinstance(plan.get("model"), str)
            and plan["model"], "JUNCTION_PLAN")
    require(config_digest(plan.get("decode")) == config_digest(JUNCTION_DECODE),
            "JUNCTION_FIXED_DECODE")
    runtime = plan.get("runtimeBinding")
    require(isinstance(runtime, dict) and runtime.get("arm") in ("B0", "MTP5"),
            "JUNCTION_RUNTIME_BINDING")
    ref = runtime.get("manifest")
    require(isinstance(ref, dict) and set(ref) == {"path", "sha256"}, "RUNTIME_MANIFEST")
    raw, manifest_pin = pinned(Path(path).parent / ref["path"], ref["sha256"])
    manifest = strict_json(raw)
    require(isinstance(manifest, dict) and manifest.get("schema") == "n-prefix-junction-runtime-v1"
            and manifest.get("model") == plan["model"], "RUNTIME_MANIFEST")
    for field, expected in (("vllm", "0.32.0"), ("imageSha256", JUNCTION_IMAGE),
                            ("patchSha256", JUNCTION_PATCH)):
        require(runtime.get(field) == expected and manifest.get(field) == expected,
                "JUNCTION_RUNTIME_BINDING")
    arms = manifest.get("arms")
    require(isinstance(arms, dict) and set(arms) == {"B0", "MTP5"}
            and all(isinstance(x, dict) for x in arms.values()), "RUNTIME_ARMS")
    b0, mtp = arms["B0"], arms["MTP5"]
    require("speculative_config" in b0 and b0["speculative_config"] is None,
            "B0_SPECULATIVE_CONFIG")
    spec = mtp.get("speculative_config")
    require(isinstance(spec, dict) and spec.get("method") == "mtp"
            and type(spec.get("num_speculative_tokens")) is int
            and spec["num_speculative_tokens"] == 5, "MTP5_SPECULATIVE_CONFIG")
    common = [{k: v for k, v in arm.items() if k != "speculative_config"}
              for arm in (b0, mtp)]
    require(config_digest(common[0]) == config_digest(common[1])
            and type(common[0].get("tensor_parallel_size")) is int
            and common[0]["tensor_parallel_size"] == 2, "PAIRED_COMMON_CONFIG")
    require(runtime.get("configSha256") == config_digest(arms[runtime["arm"]]),
            "SELECTED_CONFIG_SHA256")
    refs = plan.get("inputs")
    require(isinstance(refs, dict) and set(refs) == {"W", "A", "B"}, "THREE_NATIVE_INPUTS")
    requests, pins, identities, heard = {}, [binding, manifest_pin], [], []
    for key in ("W", "A", "B"):
        ref = refs[key]
        require(isinstance(ref, dict) and set(ref) == {"path", "sha256", "round"}, "REF_SHAPE")
        raw, pin = pinned(Path(path).parent / ref["path"], ref["sha256"])
        report = strict_json(raw)
        require(isinstance(report, dict) and report.get("status") == "MECHANICS_COLLECTED"
                and type(report.get("actualModelRequests")) is int
                and report["actualModelRequests"] == 0 and report.get("sourceUnchanged") is True
                and report.get("promptLayout") == "stable-prefix", "NATIVE_COLLECTION_SCOPE")
        rows, index = report.get("rounds"), ref["round"]
        require(isinstance(rows, list) and type(index) is int and 0 <= index < len(rows), "ROUND")
        row = rows[index]
        require(isinstance(row, dict) and isinstance(row.get("requestBody"), str)
                and sha(row["requestBody"].encode("utf-8")) == row.get("requestSha256")
                and row.get("countedSameMessages") is True, "NATIVE_REQUEST_BINDING")
        request = strict_json(row["requestBody"])
        require(isinstance(request, dict), "NATIVE_MESSAGES")
        messages = request.get("messages")
        require(isinstance(messages, list) and 4 <= len(messages) <= 32, "NATIVE_MESSAGES")
        heard.append(encoded(current_observation(messages)["heard"]))
        require([m["role"] for m in messages[:3]] == ["system", "system", "user"],
                "STABLE_PREFIX_ROLES")
        require("cache_salt" not in request and type(request.get("n", 1)) is int
                and request.get("n", 1) == 1, "SOURCE_INTERVENTION")
        text = messages[2]["content"]
        context = strict_json(text)
        require(isinstance(context, dict) and list(context)[:3] == ["version", "purpose", "identity"]
                and context["version"] == 1 and context["purpose"] == "bounded-cognitive-cycle-context"
                and isinstance(context["identity"], dict) and ',"currentInput":' in text,
                "NATIVE_IDENTITY_PREFIX")
        identities.append(text.split(',"currentInput":', 1)[0])
        requests[key] = request
        pins.append(pin)
    require(len(set(identities)) == 1, "STABLE_IDENTITY_CHANGED")
    require(all(r["messages"][:2] == requests["W"]["messages"][:2] for r in requests.values()),
            "STABLE_PROTOCOL_LEGEND_CHANGED")
    require(len({sha(encoded(r["messages"])) for r in requests.values()}) == 3
            and len(set(heard)) == 3, "THREE_DISTINCT_NATIVE_FRAMES")
    require(len({config_digest({k: v for k, v in r.items() if k != "messages"})
                 for r in requests.values()}) == 1, "NATIVE_ENVELOPES_DIFFER")
    observations = None
    if plan.get("targetObservations") is not None:
        ref = plan["targetObservations"]
        require(isinstance(ref, dict) and set(ref) == {"path", "sha256"}, "TARGET_OBSERVATIONS_REF")
        raw, pin = pinned(Path(path).parent / ref["path"], ref["sha256"])
        observations = strict_json(raw)
        expected = {k: sha(encoded(r["messages"])) for k, r in requests.items()}
        require(isinstance(observations, dict)
                and observations.get("runtimeManifestSha256") == manifest_pin["sha256"]
                and observations.get("arm") == runtime["arm"]
                and observations.get("messagesSha256") == expected, "TARGET_OBSERVATIONS_BINDING")
        # These are owner-supplied target measurements, never inferred from characters.
        for field, keys in (("tokenCounts", {"W", "A", "B"}),
                            ("lcpTokens", {"WA", "WB", "AB"})):
            values = observations.get(field)
            require(values is None or isinstance(values, dict) and set(values) <= keys
                    and all(v is None or type(v) is int and v >= 0 for v in values.values()),
                    "TARGET_TOKEN_COUNTS")
        require(set(observations) <= {"runtimeManifestSha256", "arm", "messagesSha256",
                                      "tokenCounts", "lcpTokens", "cacheConfig"}, "TARGET_OBSERVATIONS_FIELDS")
        cache = observations.get("cacheConfig")
        require(cache is None or isinstance(cache, dict), "TARGET_CACHE_CONFIG")
        integers = {"schedulerBlockSize", "hashBlockSize", "prefillCheckpointAlignment",
                    "retentionInterval", "reprefillTokens", "freeCacheBlocks"}
        for field, value in (cache or {}).items():
            if field in integers:
                valid = value is None or type(value) is int and value >= 0
            elif field in ("enablePrefixCaching", "mambaBlockDrop"):
                valid = value is None or type(value) is bool
            elif field == "mambaCacheMode":
                valid = value in (None, "none", "align", "all")
            elif field == "groupBlockSizes":
                valid = value is None or isinstance(value, list) and bool(value) and all(
                    type(x) is int and x > 0 for x in value)
            else:
                valid = False
            require(valid, "TARGET_CACHE_CONFIG")
        pins.append(pin)
    return {"plan": plan, "requests": requests, "targetObservations": observations,
            "inputs": list({x["path"]: x for x in pins}.values())}


def compile_junction_requests(loaded, run_id):
    require(str(uuid.UUID(run_id)) == run_id, "RUN_UUID")
    jobs = []
    for role, key, namespace in JUNCTION_STEPS:
        original = loaded["requests"][key]
        request = copy.deepcopy(original)
        request.update(JUNCTION_DECODE)
        request.update(model=loaded["plan"]["model"], stream=True,
                       stream_options={"include_usage": True}, cache_salt=f"npj-{run_id}-{namespace}")
        jobs.append({"id": role, "mode": JUNCTION_SCHEMA, "role": role, "inputKey": key,
                     "engineArm": loaded["plan"]["runtimeBinding"]["arm"],
                     "nativeRequest": original, "request": request,
                     "requestSha256": sha(encoded(request)),
                     "messagesSha256": sha(encoded(request["messages"]))})
    return jobs


def load_plan(path, expected_sha):
    raw, binding = pinned(path, expected_sha)
    plan = strict_json(raw)
    if isinstance(plan, dict) and plan.get("schema") == JUNCTION_SCHEMA:
        return load_junction_plan(path, plan, binding)
    require(isinstance(plan, dict) and plan.get("schema") == SCHEMA and
            plan.get("syntheticOnly") is True, "PLAN_KIND")
    require(isinstance(plan.get("model"), str) and plan["model"], "MODEL")
    runtime = plan.get("runtimeBinding")
    require(isinstance(runtime, dict) and runtime.get("vllm") == "0.31.0" and
            runtime.get("imageSha256") == B0_IMAGE, "B0_RUNTIME_BINDING")
    # This is a pinned, owner-supplied public receipt, not an independent server probe.
    evidence = runtime.get("evidence")
    require(isinstance(evidence, dict), "RUNTIME_EVIDENCE")
    evidence_raw, evidence_pin = pinned(Path(path).parent / evidence["path"], evidence["sha256"])
    strict_json(evidence_raw)
    inputs = [binding, evidence_pin]
    pairs = plan.get("pairs")
    require(isinstance(pairs, list) and len(pairs) == 3, "EXACTLY_THREE_PAIRS")
    native_pairs = []
    for pair in pairs:
        require(isinstance(pair, dict) and set(pair) == {"warmer", "measured"}, "PAIR_SHAPE")
        requests = {}
        for role in ("warmer", "measured"):
            ref = pair[role]
            require(isinstance(ref, dict) and set(ref) == {"path", "sha256", "round"}, "REF_SHAPE")
            report_raw, pin = pinned(Path(path).parent / ref["path"], ref["sha256"])
            report = strict_json(report_raw)
            require(report.get("status") == "MECHANICS_COLLECTED" and
                    report.get("actualModelRequests") == 0 and
                    report.get("promptLayout") == "stable-prefix" and
                    report.get("sourceUnchanged") is True, "NATIVE_COLLECTION_SCOPE")
            index = ref["round"]
            require(type(index) is int and 0 <= index < len(report["rounds"]), "ROUND")
            row = report["rounds"][index]
            body = row["requestBody"]
            require(isinstance(body, str) and sha(body.encode("utf-8")) == row["requestSha256"] and
                    row.get("countedSameMessages") is True, "NATIVE_REQUEST_BINDING")
            request = strict_json(body)
            messages = request.get("messages")
            require(isinstance(messages, list) and 4 <= len(messages) <= 32, "NATIVE_MESSAGES")
            current_observation(messages)
            require([m["role"] for m in messages[:3]] == ["system", "system", "user"],
                    "STABLE_PREFIX_ROLES")
            require("cache_salt" not in request and request.get("n", 1) == 1, "SOURCE_INTERVENTION")
            requests[role] = request
            inputs.append(pin)
        a, b = requests["warmer"], requests["measured"]
        require(a["messages"][:2] == b["messages"][:2], "STABLE_PROTOCOL_LEGEND_CHANGED")
        identity_prefixes = []
        for request in (a, b):
            text = request["messages"][2]["content"]
            context = strict_json(text)
            require(isinstance(context, dict) and list(context)[:3] == ["version", "purpose", "identity"]
                    and context["version"] == 1 and context["purpose"] == "bounded-cognitive-cycle-context"
                    and isinstance(context["identity"], dict) and ',"currentInput":' in text,
                    "NATIVE_IDENTITY_PREFIX")
            identity_prefixes.append(text.split(',"currentInput":', 1)[0])
        require(identity_prefixes[0] == identity_prefixes[1], "STABLE_IDENTITY_CHANGED")
        require(a["messages"] != b["messages"], "FULL_PROMPT_WARMING_FORBIDDEN")
        require(current_observation(a["messages"])["heard"] !=
                current_observation(b["messages"])["heard"], "CURRENT_INPUT_MUST_DIFFER")
        require({k: v for k, v in a.items() if k != "messages"} ==
                {k: v for k, v in b.items() if k != "messages"}, "NATIVE_ENVELOPES_DIFFER")
        native_pairs.append(requests)
    require(len({sha(encoded(p["measured"]["messages"])) for p in native_pairs}) == 3,
            "THREE_DISTINCT_MEASURED_PROMPTS")
    return {"plan": plan, "pairs": native_pairs,
            "inputs": list({x["path"]: x for x in inputs}.values())}


def compile_requests(loaded, run_id):
    if loaded["plan"]["schema"] == JUNCTION_SCHEMA:
        return compile_junction_requests(loaded, run_id)
    require(str(uuid.UUID(run_id)) == run_id, "RUN_UUID")
    jobs = []
    for repetition in range(2):
        for pair_index, pair in enumerate(loaded["pairs"]):
            key = f"p{pair_index}-r{repetition}"
            # Separate namespaces per repetition prevent full-prompt reuse in repeat 2.
            salts = {arm: f"npc-{run_id}-{key}-{arm}" for arm in ("hit", "miss")}
            order = ("hit", "miss") if (pair_index + repetition) % 2 == 0 else ("miss", "hit")
            for arm in ("warmer", *order):
                original = pair["warmer" if arm == "warmer" else "measured"]
                request = copy.deepcopy(original)
                request.update(DECODE)
                request.update(model=loaded["plan"]["model"], stream=True,
                               stream_options={"include_usage": True},
                               cache_salt=salts["hit" if arm == "warmer" else arm])
                jobs.append({"id": f"{key}-{arm}", "pair": key, "arm": arm,
                             "nativeRequest": original, "request": request,
                             "requestSha256": sha(encoded(request)),
                             "messagesSha256": sha(encoded(request["messages"]))})
    require(len(jobs) == 18, "FIXED_REQUEST_COUNT")
    return jobs


class SSEAccumulator:
    """Arrival of complete SSE events; not GPU timestamps or independent token counts."""
    def __init__(self):
        self.buffer = b""
        self.lines = []
        self.size = 0
        self.done = False
        self.content = ""
        self.reasoning = ""
        self.finish_reason = None
        self.final_usage = None
        self.fingerprints = set()
        self.events = []
        self.times = dict(roleOnlyMs=None, firstDeltaMs=None, firstContentMs=None,
                          finishMs=None, doneMs=None)

    def feed(self, data, at_ms):
        require(math.isfinite(at_ms) and at_ms >= 0, "ARRIVAL_TIME")
        self.size += len(data)
        require(self.size <= MAX_RESPONSE, "RESPONSE_SIZE")
        self.buffer += data
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            line = line.removesuffix(b"\r")
            if line:
                self.lines.append(line)
            else:
                self._event(at_ms)
                self.lines = []

    def _event(self, at_ms):
        data = [line[5:].removeprefix(b" ") for line in self.lines if line.startswith(b"data:")]
        if not data:
            return
        require(not self.done, "DATA_AFTER_DONE")
        text = b"\n".join(data).decode("utf-8")
        if text == "[DONE]":
            self.done = True
            self.times["doneMs"] = at_ms
            return
        event = strict_json(text)
        require(isinstance(event, dict) and "error" not in event, "SSE_ERROR")
        choices = event.get("choices")
        require(isinstance(choices, list) and len(choices) <= 1, "SINGLE_CHOICE")
        self.events.append({"atMs": at_ms, "event": event})
        fingerprint = event.get("system_fingerprint")
        if isinstance(fingerprint, str):
            self.fingerprints.add(fingerprint)
        if not choices and event.get("usage") is not None:
            require(self.finish_reason is not None and self.final_usage is None, "FINAL_USAGE_ORDER")
            self.final_usage = event["usage"]
        for choice in choices:
            require(choice.get("index") == 0 and self.finish_reason is None, "CHOICE_ORDER")
            delta = choice.get("delta")
            require(isinstance(delta, dict), "DELTA_SHAPE")
            require(not delta.get("tool_calls") and not delta.get("function_call"), "UNEXPECTED_TOOL_OUTPUT")
            content = delta.get("content")
            if content is None:
                content = ""
            # v0.31 uses reasoning; retain compatibility with the explicit older wire alias.
            reasoning = delta.get("reasoning")
            if reasoning is None:
                reasoning = delta.get("reasoning_content")
            if reasoning is None:
                reasoning = ""
            require(isinstance(content, str) and isinstance(reasoning, str), "TEXT_DELTA")
            if content or reasoning:
                require(self.final_usage is None, "TEXT_AFTER_USAGE")
                if self.times["firstDeltaMs"] is None:
                    self.times["firstDeltaMs"] = at_ms
            elif delta.get("role") and self.times["roleOnlyMs"] is None:
                self.times["roleOnlyMs"] = at_ms
            if content and self.times["firstContentMs"] is None:
                self.times["firstContentMs"] = at_ms
            self.content += content
            self.reasoning += reasoning
            reason = choice.get("finish_reason")
            if reason is not None:
                require(isinstance(reason, str), "FINISH_REASON")
                self.finish_reason = reason
                self.times["finishMs"] = at_ms

    def result(self, http_status, total_ms, error=None):
        if error is not None or http_status != 200:
            status = "ERROR"
        elif not self.done or self.finish_reason is None:
            status = "INCOMPLETE"
        elif self.finish_reason == "length":
            status = "TRUNCATED"
        elif self.finish_reason != "stop":
            status = "UNEXPECTED_FINISH"
        elif self.times["firstDeltaMs"] is None:
            status = "EMPTY"
        else:
            status = "COMPLETE"
        return {"status": status, "httpStatus": http_status, "error": error,
                "done": self.done, "finishReason": self.finish_reason,
                "times": {**self.times, "totalMs": total_ms},
                "content": self.content, "reasoning": self.reasoning,
                "usage": self.final_usage, "fingerprints": sorted(self.fingerprints),
                "events": self.events, "wireBytes": self.size,
                "unverifiedServerUsage": True, "serverSettlement": "NOT_OBSERVED"}


def usage_counts(result):
    usage = result.get("usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        return None
    counts = [usage.get("prompt_tokens"), usage.get("completion_tokens"), details.get("cached_tokens")]
    if not all(type(x) is int and x >= 0 for x in counts):
        return None
    prompt, completion, cached = counts
    if prompt <= 0 or cached > prompt:
        return None
    total = usage.get("total_tokens")
    if total is not None and (type(total) is not int or total != prompt + completion):
        return None
    return {"prompt": prompt, "completion": completion, "cached": cached}


def assess_pair(warmer, hit, miss):
    answer = {"cacheContrast": "UNKNOWN", "reason": "MISSING_REQUEST",
              "sameOutput": "UNKNOWN", "performance": "NOT_COMPARABLE",
              "hitMinusMissMs": None}
    if any(x is None for x in (warmer, hit, miss)):
        return answer
    if any(x["status"] != "COMPLETE" for x in (warmer, hit, miss)):
        return {**answer, "reason": "INCOMPLETE_EMPTY_ERROR_OR_TRUNCATED"}
    h, m = usage_counts(hit), usage_counts(miss)
    if h is None or m is None:
        return {**answer, "reason": "MISSING_OR_INVALID_FINAL_USAGE"}
    fingerprints = set(hit["fingerprints"] + miss["fingerprints"] + warmer["fingerprints"])
    valid = h["cached"] > 0 and m["cached"] == 0 and h["prompt"] == m["prompt"] and len(fingerprints) <= 1
    same = (hit["content"], hit["reasoning"], h["completion"]) == \
           (miss["content"], miss["reasoning"], m["completion"])
    differences = {}
    for field in ("firstDeltaMs", "firstContentMs", "totalMs"):
        a, b = hit["times"][field], miss["times"][field]
        differences[field] = None if a is None or b is None else a - b
    return {"cacheContrast": "ACCEPT" if valid else "REJECTED",
            "reason": "OBSERVED_HIT_POSITIVE_MISS_ZERO_EQUAL_PROMPT" if valid else "CACHE_OR_PROMPT_OR_SERVER_MISMATCH",
            "sameOutput": "MATCH" if same else "DIFFERENT",
            "performance": "SAME_OUTPUT_COMPARABLE" if valid and same else "NOT_COMPARABLE",
            "hitMinusMissMs": differences, "hitUsage": h, "missUsage": m,
            "performanceAcceptance": "NOT_ASSERTED"}


def endpoint_parts(endpoint):
    parts = urlsplit(endpoint)
    require(parts.scheme in ("http", "https") and parts.path == "/v1/chat/completions" and
            not parts.username and not parts.password and not parts.query and not parts.fragment,
            "EXPLICIT_CHAT_ENDPOINT")
    ipaddress.ip_address(parts.hostname)  # no DNS/autodiscovery or proxy environment
    return parts


def post_sse(endpoint, request, deadline, raw_path):
    parts = endpoint_parts(endpoint)
    started_utc = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    remaining = deadline - start
    require(remaining > 0, "DEADLINE_BEFORE_POST")
    conn_type = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = conn_type(parts.hostname, parts.port, timeout=remaining)
    stream = SSEAccumulator()
    http_status = None
    error = None
    timer = None
    response = None
    sock = None
    expired = threading.Event()
    with Path(raw_path).open("xb") as raw:
        try:
            conn.connect()
            sock = conn.sock
            def expire():
                expired.set()
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            remaining = deadline - time.monotonic()
            require(remaining > 0, "DEADLINE_AFTER_CONNECT")
            # One timer closes only this request's socket, including slow-drip headers/body.
            timer = threading.Timer(remaining, expire)
            timer.daemon = True
            timer.start()
            conn.request("POST", parts.path, body=encoded(request),
                         headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
            response = conn.getresponse()
            http_status = response.status
            if http_status == 200:
                require(response.getheader("Content-Type", "").split(";")[0].strip() ==
                        "text/event-stream", "RESPONSE_CONTENT_TYPE")
            size = 0
            while True:
                require(time.monotonic() < deadline and not expired.is_set(), "REQUEST_DEADLINE")
                chunk = response.read1(min(65536, MAX_RESPONSE + 1 - size))
                if not chunk:
                    break
                raw.write(chunk)
                raw.flush()
                size += len(chunk)
                require(size <= MAX_RESPONSE, "RESPONSE_SIZE")
                if http_status == 200:
                    stream.feed(chunk, (time.monotonic() - start) * 1000)
                    if stream.done:
                        break
            require(not expired.is_set() and time.monotonic() < deadline, "REQUEST_DEADLINE")
        except Exception as exc:
            error = "REQUEST_DEADLINE" if expired.is_set() else f"{type(exc).__name__}: {exc}"
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            if response is not None:
                response.close()
            conn.close()
            if sock is not None:
                sock.close()
    result = stream.result(http_status, (time.monotonic() - start) * 1000, error)
    result.update(startedUtc=started_utc, startMonotonic=start, rawBytes=Path(raw_path).stat().st_size)
    return result



def summarize_junction(jobs, results):
    by_id = {x["id"]: x for x in results}
    rows = []
    for role, key, _ in JUNCTION_STEPS:
        result = by_id.get(role)
        counts = usage_counts(result) if result is not None else None
        rows.append({"id": role, "inputKey": key,
                     "status": result["status"] if result is not None else "NOT_RUN",
                     "usage": counts,
                     "cacheObservation": "UNKNOWN" if counts is None else
                         ("HIT" if counts["cached"] > 0 else "ZERO"),
                     "uncachedInputEstimate": None if counts is None else counts["prompt"] - counts["cached"],
                     "actualPrefillTokens": None,
                     "times": result["times"] if result is not None else None})
    warmer, first, later, cold, repeat = [by_id.get(role) for role, _, _ in JUNCTION_STEPS]
    contrast = assess_pair(first, later, cold)
    if warmer is None or warmer["status"] != "COMPLETE":
        contrast = {"cacheContrast": "UNKNOWN", "reason": "INITIAL_WARMER_NOT_COMPLETE",
                    "sameOutput": "UNKNOWN", "performance": "NOT_COMPARABLE", "hitMinusMissMs": None}
    positive = assess_pair(cold, repeat, cold)
    for assessment, required in ((contrast, (warmer, first, later, cold)),
                                 (positive, (cold, repeat))):
        fingerprints = {f for r in required if r is not None for f in r["fingerprints"]}
        counts = [usage_counts(r) for r in required if r is not None]
        if len(fingerprints) > 1 or any(c is not None and c["completion"] > 128 for c in counts):
            assessment.update(cacheContrast="REJECTED", reason="SERVER_OR_FIXED_DECODE_MISMATCH",
                              sameOutput="UNKNOWN", performance="NOT_COMPARABLE")
    return {"mode": JUNCTION_SCHEMA, "engineArm": jobs[0]["engineArm"],
            "observations": rows, "laterCrossContrast": contrast,
            "fullPromptPositive": {k: positive[k] for k in ("cacheContrast", "reason")},
            "fullPromptPerformance": "NOT_USED_FOR_CROSS_FRAME_COMPARISON",
            "cacheBoundaryEligibility": "UNKNOWN_NOT_COMPUTED", "rootCause": "NOT_ATTRIBUTED",
            "planned": 5, "recorded": len(results),
            "notRun": [j["id"] for j in jobs if j["id"] not in by_id],
            "performanceAcceptance": "NOT_ASSERTED_SINGLE_PAIR_DIAGNOSTIC"}


def summarize(jobs, results):
    if jobs and jobs[0].get("mode") == JUNCTION_SCHEMA:
        return summarize_junction(jobs, results)
    by_id = {x["id"]: x for x in results}
    comparisons = []
    for key in dict.fromkeys(job["pair"] for job in jobs):
        arms = [by_id.get(f"{key}-{arm}") for arm in ("warmer", "hit", "miss")]
        comparisons.append({"pair": key, **assess_pair(*arms)})
    descriptive = {}
    accepted = [p for p in comparisons if p["performance"] == "SAME_OUTPUT_COMPARABLE"]
    for field in ("firstDeltaMs", "firstContentMs", "totalMs"):
        values = [p["hitMinusMissMs"][field] for p in accepted if p["hitMinusMissMs"][field] is not None]
        descriptive[field] = {"n": len(values), "median": statistics.median(values) if values else None,
                              "min": min(values) if values else None, "max": max(values) if values else None}
    return {"comparisons": comparisons, "sameOutputDescriptiveHitMinusMissMs": descriptive,
            "planned": 18, "recorded": len(results),
            "notRun": [j["id"] for j in jobs if j["id"] not in by_id],
            "performanceAcceptance": "NOT_ASSERTED_SIX_PAIR_PILOT"}


def run(plan_path, plan_sha, endpoint, deadline_utc, output):
    loaded = load_plan(plan_path, plan_sha)
    endpoint_parts(endpoint)
    wall_deadline = datetime.fromisoformat(deadline_utc.replace("Z", "+00:00"))
    require(wall_deadline.tzinfo is not None, "ABSOLUTE_DEADLINE")
    remaining = wall_deadline.timestamp() - time.time()
    require(remaining > 0, "WINDOW_EXPIRED")
    deadline = time.monotonic() + remaining
    root = Path(output)
    root.mkdir(parents=False, exist_ok=False)  # existing/failed attempts are never replayed
    (root / "INDEX.md").write_text("Synthetic prefix-cache probe. Response evidence is not server settlement.\n", encoding="utf-8")
    run_id = str(uuid.uuid4())
    jobs = compile_requests(loaded, run_id)
    source_files = [Path(__file__), Path(__file__).with_name("test_probe.py"), Path(__file__).with_name("README.md")]
    before = loaded["inputs"] + [{"path": str(p.resolve()), "sha256": sha(p.read_bytes())} for p in source_files]
    write_json(root / "inputs-before.json", before)
    # This is the only output containing salts and full HTTP request bodies.
    write_json(root / "batch-inputs.json", {"runId": run_id, "plan": loaded["plan"], "endpoint": endpoint,
               "deadlineUtc": deadline_utc, "jobs": jobs,
               "decodeOverride": JUNCTION_DECODE if loaded["plan"]["schema"] == JUNCTION_SCHEMA else DECODE,
               "runtimeBindingAuthority": "OWNER_SUPPLIED_NOT_INDEPENDENTLY_PROBED"})
    write_json(root / "runtime.json", {"python": sys.version, "executable": sys.executable,
               "platform": platform.platform(), "clock": "time.monotonic", "startedUtc": datetime.now(timezone.utc).isoformat()})
    results = []
    failure = None
    try:
        for job in jobs:
            if time.monotonic() >= deadline:
                failure = "GLOBAL_DEADLINE"
                break
            write_json(root / (job["id"] + ".intent.json"), {"id": job["id"], "requestSha256": job["requestSha256"]})
            result = post_sse(endpoint, job["request"], min(deadline, time.monotonic() + 60),
                              root / (job["id"] + ".sse"))
            result.update(id=job["id"], requestSha256=job["requestSha256"],
                          rawSha256=sha((root / (job["id"] + ".sse")).read_bytes()))
            write_json(root / (job["id"] + ".json"), result)
            results.append(result)
            # A completed capped/empty response is retained; uncertain/error streams stop the batch.
            if result["status"] not in ("COMPLETE", "TRUNCATED", "EMPTY"):
                failure = "RESPONSE_FAILURE_NO_RETRY"
                break
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        after = [{"path": p["path"], "sha256": sha(Path(p["path"]).read_bytes()) if Path(p["path"]).is_file() else None} for p in before]
        unchanged = all(a["sha256"] == b["sha256"] for a, b in zip(before, after))
        write_json(root / "inputs-after.json", after)
        summary = {"runId": run_id, "failure": failure, "inputsUnchanged": unchanged,
                   "status": "RECORDED" if failure is None and unchanged else "FAILED_OR_INCOMPLETE",
                   **summarize(jobs, results)}
        if loaded["plan"]["schema"] == JUNCTION_SCHEMA:
            summary["targetObservations"] = loaded["targetObservations"]
            summary["targetObservationAuthority"] = "OWNER_SUPPLIED_NOT_INDEPENDENTLY_PROBED"
        write_json(root / "result.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "plan-sha256", "endpoint", "deadline", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = run(a.plan, a.plan_sha256, a.endpoint, a.deadline, a.output)
    print(json.dumps({"status": result["status"], "recorded": result["recorded"], "output": a.output}))
    return 0 if result["status"] == "RECORDED" else 1


if __name__ == "__main__":
    sys.exit(main())
