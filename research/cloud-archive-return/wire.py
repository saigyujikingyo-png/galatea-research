"""HTTP with fixed origins. Response bodies and bearer/capability URLs never enter diagnostics."""
import http.client
import json
import os
from urllib.parse import urlsplit
from common import ReturnError, canonical, require


class HTTPError(ReturnError):
    def __init__(self, status):
        super().__init__("provider HTTP " + str(status))
        self.status = status


def origin(scope, provider):
    if scope == "physical":
        return {"drive": "https://www.googleapis.com", "vast": "https://console.vast.ai"}[provider]
    url = os.environ.get("GALATEA_LOOPBACK", "")
    value = urlsplit(url)
    require(value.scheme == "http" and value.hostname == "127.0.0.1" and value.port
            and url == "http://127.0.0.1:" + str(value.port), "loopback fixture endpoint required")
    return url


def request(base, method, path, bearer, *, body=None, headers=None, consume=None, accepted=(200,)):
    require(bearer and not any(ch in bearer for ch in "\r\n"), "in-memory credential missing")
    root = urlsplit(base)
    if path.startswith(base + "/"):
        path = path[len(base):]
    require(path.startswith("/") and not path.startswith("//"), "unexpected HTTP origin")
    h = dict(headers or {})
    h["Authorization"] = "Bearer " + bearer
    if isinstance(body, dict):
        body = canonical(body)
        h["Content-Type"] = "application/json"
    cls = http.client.HTTPSConnection if root.scheme == "https" else http.client.HTTPConnection
    connection = cls(root.hostname, root.port, timeout=90)
    try:
        connection.request(method, path, body=body, headers=h)
        response = connection.getresponse()
        if response.status not in accepted:
            raise HTTPError(response.status)
        if consume is not None:
            return consume(response)
        raw = response.read(4 * 1024 * 1024 + 1)
        require(len(raw) <= 4 * 1024 * 1024, "oversize provider metadata")
        return response.status, dict((k.lower(), v) for k, v in response.getheaders()), json.loads(raw) if raw else {}
    finally:
        connection.close()
