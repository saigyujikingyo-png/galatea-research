"""Google Drive v3 on the trusted machine. All media comparisons read actual bytes."""
import hashlib
import os
from urllib.parse import quote, urlencode

from common import digest, require
from wire import HTTPError, origin, request


class Drive:
    def __init__(self, scope):
        self.base = origin(scope, "drive")
        self.credentials = None
        self.fixed = os.environ.get("GALATEA_DRIVE_BEARER")
        if not self.fixed:
            require(scope == "physical", "fixture bearer missing")
            # Existing operator-configured authorization on the trusted controller only.
            import google.auth
            from google.auth.transport.requests import Request
            self.credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.file"])
            self.refresh_request = Request()

    def call(self, method, path, **kw):
        if self.credentials:
            if not self.credentials.valid:
                self.credentials.refresh(self.refresh_request)
            bearer = self.credentials.token
        else:
            bearer = self.fixed
        return request(self.base, method, path, bearer, **kw)

    def private(self, fid):
        if not hasattr(self, "principal"):
            self.principal = self.call("GET", "/drive/v3/about?fields=user(permissionId)")[2]["user"]["permissionId"]
        require(bool(self.principal), "Drive ownership not visible")
        meta = self.metadata(fid)
        require(meta and meta.get("ownedByMe") is True and meta.get("trashed") is False, "private owner unavailable")
        roles = []
        page = ""
        while True:
            qs = {"supportsAllDrives": "true", "fields": "nextPageToken,permissions(id,type,role,deleted)", "pageSize": 100}
            if page:
                qs["pageToken"] = page
            obj = self.call("GET", "/drive/v3/files/" + quote(fid, safe="") + "/permissions?" + urlencode(qs))[2]
            roles.extend((v.get("id"), v.get("type"), v.get("role")) for v in obj["permissions"] if not v.get("deleted"))
            page = obj.get("nextPageToken")
            if not page:
                break
        require(roles == [(self.principal, "user", "owner")], "Drive effective access is not owner-only")

    def ids(self, n):
        result = []
        while len(result) < n:
            number = min(1000, n - len(result))
            _, _, body = self.call("GET", "/drive/v3/files/generateIds?" + urlencode({"count": number, "space": "drive"}))
            ids = body.get("ids", [])
            require(len(ids) == number and all(isinstance(x, str) and x for x in ids), "Drive did not allocate IDs")
            result.extend(ids)
        require(len(set(result)) == n, "duplicate Drive IDs")
        return result

    def metadata(self, fid):
        try:
            return self.call("GET", "/drive/v3/files/" + quote(fid, safe="") +
                             "?supportsAllDrives=true&fields=id,name,parents,trashed,size,mimeType,ownedByMe")[2]
        except HTTPError as error:
            if error.status != 404:
                raise
            return None

    def folder(self, fid, parent, name):
        folder_type = "application/vnd.google-apps.folder"
        self.private(parent)
        meta = self.metadata(fid)
        if meta is None:
            self.call("POST", "/drive/v3/files?supportsAllDrives=true", body={
                "id": fid, "name": name, "mimeType": folder_type, "parents": [parent]}, accepted=(200, 201))
            meta = self.metadata(fid)
        require(meta and meta["id"] == fid and not meta["trashed"] and meta["parents"] == [parent]
                and meta["name"] == name and meta["mimeType"] == folder_type, "Drive folder identity mismatch")
        self.private(fid)

    def verify(self, item, folder):
        meta = self.metadata(item["id"])
        if meta is None:
            return False
        require(meta["id"] == item["id"] and meta["parents"] == [folder] and meta["name"] == item["name"]
                and meta["trashed"] is False and int(meta["size"]) == item["bytes"], "Drive object identity mismatch")

        self.private(item["id"])

        def readback(response):
            h = hashlib.sha256()
            n = 0
            for block in iter(lambda: response.read(1024 * 1024), b""):
                h.update(block)
                n += len(block)
            require(n == item["bytes"] and h.hexdigest() == item["sha256"], "Drive byte readback mismatch")
        self.call("GET", "/drive/v3/files/" + quote(item["id"], safe="") + "?alt=media&supportsAllDrives=true",
                  consume=readback)
        return True

    def receipt_bytes(self, item):
        require(item["bytes"] <= 16 * 1024 * 1024, "registered weight receipt too large")
        def collect(response):
            data = response.read(item["bytes"] + 1)
            require(len(data) == item["bytes"] and digest(data) == item["sha256"], "weight receipt changed")
            return data
        return self.call("GET", "/drive/v3/files/" + quote(item["id"], safe="") + "?alt=media", consume=collect)

    def upload(self, item, folder, src):
        if self.metadata(item["id"]) is not None:
            # A lost transport ACK can be reconciled by the same preallocated ID.
            return
        n = item["bytes"]
        _, headers, _ = self.call("POST", "/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true",
                                 headers={"X-Upload-Content-Type": "application/octet-stream",
                                          "X-Upload-Content-Length": str(n)},
                                 body={"id": item["id"], "parents": [folder], "name": item["name"]})
        location = headers.get("location", "")
        require(location.startswith(self.base + "/"), "unsupported resumable origin")
        offset = 0
        stalled = 0
        while True:
            src.seek(offset)
            block = src.read(min(8 * 1024 * 1024, n - offset))
            require(block or offset == n == 0, "source truncated")
            end = offset + len(block)
            fields = {"Content-Type": "application/octet-stream"}
            if n:
                fields["Content-Range"] = f"bytes {offset}-{end-1}/{n}"
            status, reply, result = self.call("PUT", location, body=block, headers=fields,
                                              accepted=(200, 201, 308))
            if status != 308:
                require(end == n and result.get("id") == item["id"] and not src.read(1),
                        "upload identity or length mismatch")
                return
            import re
            value = reply.get("range")
            match = re.fullmatch(r"bytes=0-(\d+)", value or "", flags=re.IGNORECASE)
            require(value is None or match, "invalid uploaded byte range")
            nxt = int(match[1]) + 1 if match else 0
            require(offset <= nxt <= end and nxt < n, "unexpected uploaded byte range")
            stalled = stalled + 1 if nxt == offset else 0
            require(stalled <= 2, "upload did not make progress")
            offset = nxt
