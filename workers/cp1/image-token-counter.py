"""Bounded same-service image tokenization. Standard library only, no disk image/cache/log."""
import hashlib
import http.client
import json
import platform
import re
import sys
from urllib.parse import urlsplit

REQUEST_BYTES = 262144
LINE_BYTES = 2 * REQUEST_BYTES + 4096
RESPONSE_BYTES = 524288

def require(condition):
    if not condition:
        raise ValueError("TOKENIZER_UNAVAILABLE")

def closed_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result

def parse(value):
    return json.loads(value, object_pairs_hook=closed_object,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("TOKENIZER_UNAVAILABLE")))

def emit(value):
    sys.stdout.write(json.dumps(value, separators=(",", ":")) + "\n")
    sys.stdout.flush()

def read_line():
    line = sys.stdin.buffer.readline(LINE_BYTES + 1)
    if not line:
        return None
    require(len(line) <= LINE_BYTES and line.endswith(b"\n"))
    return line

def initialize(value):
    require(set(value) == {"config", "thinking", "maxMissAttempts"})
    config = value["config"]
    require(set(config) == {"endpoint", "model", "maxModelLen", "timeoutMs", "pythonVersion"})
    require(config["pythonVersion"] == platform.python_version())
    require(value["thinking"] in ("off", "medium", "high"))
    require(value["maxMissAttempts"] is None or (type(value["maxMissAttempts"]) is int and 1 <= value["maxMissAttempts"] <= 4096))
    require(type(config["maxModelLen"]) is int and config["maxModelLen"] == 16384)
    require(type(config["timeoutMs"]) is int and 1 <= config["timeoutMs"] <= 15000)
    require(type(config["model"]) is str and 1 <= len(config["model"].encode("utf-8")) <= 128)
    endpoint = urlsplit(config["endpoint"])
    require(endpoint.scheme in ("http", "https") and endpoint.hostname is not None)
    require(endpoint.scheme == "https" or endpoint.hostname in ("127.0.0.1", "::1"))
    require(endpoint.path == "/tokenize" and not endpoint.query and not endpoint.fragment
            and not endpoint.username and not endpoint.password)
    return config, endpoint, value["thinking"], value["maxMissAttempts"]

def count(line, config, endpoint, thinking):
    value = parse(line)
    require(set(value) == {"encoded", "messagesSha256"})
    encoded = value["encoded"]
    require(type(encoded) is str and len(encoded.encode("utf-8")) <= REQUEST_BYTES)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    require(value["messagesSha256"] == digest)
    messages = parse(encoded)
    require(type(messages) is list and 1 <= len(messages) <= 64)
    # The native parent has already captured the closed two-JPEG codec. Do not
    # render a client template or introduce alternate media/processor kwargs.
    body = json.dumps({"model": config["model"], "messages": messages,
                       "add_generation_prompt": True, "continue_final_message": False,
                       "add_special_tokens": False, "return_token_strs": False,
                       "chat_template_kwargs": {"enable_thinking": thinking != "off", "medium_effort": thinking == "medium"}},
                      ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    require(len(body) <= REQUEST_BYTES)
    connection_type = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(endpoint.hostname, endpoint.port, timeout=config["timeoutMs"] / 1000)
    try:
        # http.client has no environment proxy, cookies, redirects, retries or auth discovery.
        connection.request("POST", "/tokenize", body=body,
                           headers={"Content-Type": "application/json", "Accept": "application/json", "Accept-Encoding": "identity"})
        response = connection.getresponse()
        require(response.status == 200 and response.getheader("Content-Type", "").split(";", 1)[0].strip() == "application/json")
        require(response.getheader("Content-Encoding", "identity").strip() == "identity")
        length = response.getheader("Content-Length")
        if length is not None:
            require(re.fullmatch(r"[0-9]+", length) is not None and int(length) <= RESPONSE_BYTES)
        raw = response.read(RESPONSE_BYTES + 1)
        require(len(raw) <= RESPONSE_BYTES and (length is None or len(raw) == int(length)))
        result = parse(raw.decode("utf-8", errors="strict"))
        require(type(result) is dict and set(result) in ({"count", "max_model_len", "tokens"}, {"count", "max_model_len", "tokens", "token_strs"}))
        require(type(result["count"]) is int and 1 <= result["count"] <= config["maxModelLen"])
        require(type(result["max_model_len"]) is int and result["max_model_len"] == config["maxModelLen"])
        ids = result["tokens"]
        require(type(ids) is list and len(ids) == result["count"]
                and all(type(token) is int and 0 <= token <= 2**63 - 1 for token in ids))
        require(result.get("token_strs") is None)
        # Only this scalar and request digest leave the child. IDs/images die with this frame.
        return {"tokens": result["count"], "messagesSha256": digest}
    finally:
        connection.close()

def main():
    initial = read_line()
    require(initial is not None)
    config, endpoint, thinking, cap = initialize(parse(initial))
    del initial
    emit({"ready": True})
    attempts = 0
    while True:
        line = read_line()
        if line is None:
            return
        attempts += 1
        require(cap is None or attempts <= cap)
        result = count(line, config, endpoint, thinking)
        del line
        emit(result)
        del result

if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # No exception text, request, image or token IDs enter stderr or stdout.
        emit({"error": "TOKENIZER_UNAVAILABLE"})
        sys.exit(1)
