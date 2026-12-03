"""Build the Codex Windows-writer revision of the four already-issued Spark tickets."""
import argparse
import copy
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile


RELEASES = {
    "native-kv-public-ab-w01-r02": "8e35042bfb4f45fd80381de19006b17830387124ce6f17b71c6cf4afe8a39e45",
    "native-kv-duplex-ab-w02-r02": "0a692076da6c9c25b47f7e827c7ceca2e77c76b4021d3da6050b5cb96b7add91",
    "native-kv-expert-stock-b-w01-r01": "04e58528721c2fd28c432deb22d8565154e7b9599352951157f623975feaa964",
    "native-kv-expert-repair-b-w01-r01": "8bd7cd3050d1cb397d9b02f4ed3464897811bd9978da2c8dfe8506c2071443b6",
}
AUTHORITY = "64e40360f3b905aa0591068efb36da0de551daed43525bedad12147b67606a7d"
WRITER = "Codex"
PREPARATION = "prepare-codex-ledger-01"


def digest(data):
    return sha256(data).hexdigest()


def record(data):
    return {"bytes": len(data), "sha256": digest(data)}


def checked_read(path, pin):
    data = path.read_bytes()
    if digest(data) != pin:
        raise ValueError(f"different original {path}")
    return data


def encoded(obj, expert):
    opts = {"indent": 2} if expert else {"separators": (",", ":")}
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, **opts) + "\n").encode()


def operator_source(name, before, public, expert):
    """Only the current physical job, including its host-side checks, changes identity."""
    role_files = {"physical/duplex_contract.py", "physical/duplex_ticket.py",
                  "physical/duplex_qualification.py", "station/context.py"}
    stage_files = {"physical/duplex_contract.py"}
    if public:
        role_files.update(("public_runner/donors.py", "physical/pack_duplex.py"))
    if expert:
        role_files = {"host/host_common.py", "operator/diagnostic_entry.py"}
        stage_files = role_files | {"host/supervisor.py"}
    if name not in role_files | stage_files:
        return before
    after = before
    if name in role_files:
        if b"Claude" not in after:
            raise ValueError(f"old writer not present in {name}")
        after = after.replace(b"Claude", WRITER.encode())
    if name in stage_files:
        if b"prepare-01" not in after:
            raise ValueError(f"original staging address not present in {name}")
        after = after.replace(b"prepare-01", PREPARATION.encode())
    compile(after, name, "exec")
    return after


def instructions(before):
    text = before.decode()
    text = text.replace("prepare-01", PREPARATION)
    text = text.replace("Ledger writer Claude.", "Ledger writer Codex.")
    text = text.replace("Claude", "Codex")
    text = text.replace("科学修订与本物理绑定经非作者独审后由 Root 核准签发与实窗", "本次由 Codex 实名自验，Root 核准签发与实窗")
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.startswith("独审对象为该候选") or line.startswith("Gauss 候选的 issuer"):
            lines[index] = ("原工程候选沿下列步骤重建。此次物理补正从已签五件和 "
                            "WINDOWS-WRITER-r01.md 调用 amend.py，Codex 自验后签出新五件。\n")
    return "".join(lines).encode()


def build(parent, authority, out):
    release_bytes = (parent / "release.json").read_bytes()
    rel = json.loads(release_bytes)
    tag = rel["ticket"]
    if RELEASES.get(tag) != digest(release_bytes):
        raise ValueError("ticket or original release differs")
    checked_read(authority, AUTHORITY)
    expert = tag.startswith("native-kv-expert-")
    public = tag == "native-kv-public-ab-w01-r02"
    issue_name = "operator/ISSUE.json" if expert else "ISSUE.json"
    run_name = None if expert else "physical/RUN.md"
    book_name = "allocation.json" if public else "wave-inputs.json"
    old_issue_bytes = checked_read(parent / "ISSUE.json", rel["issue_sha256"])
    old_run = checked_read(parent / "RUN.md", rel["run_sha256"])
    book = checked_read(parent / book_name, rel["input_book_sha256"])
    archive_bytes = checked_read(parent / rel["archive"], rel["archive_sha256"])
    issue = json.loads(old_issue_bytes)
    if issue["ledger_writer"] != "Claude" or issue["launcher"] != "Cedar":
        raise ValueError("different prior job roles")
    issue["ledger_writer"] = WRITER
    owners = [issue] if expert else [issue["nodes"][r] for r in ("A", "B")]
    for owner in owners:
        body = owner["reservation_text"]
        if not body.endswith("Ledger writer Claude.") or any(c in body for c in "\r\n|"):
            raise ValueError("unexpected booking body")
        owner["reservation_text"] = body.removesuffix("Ledger writer Claude.") + "Ledger writer Codex."
    new_run = instructions(old_run)
    data, changed = {}, {}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as original:
        infos = original.infolist()
        names = [entry.filename for entry in infos]
        if len(names) != len(set(names)) or set(names) != set(issue["files"]) | {issue_name}:
            raise ValueError("invalid original inventory")
        if original.read(issue_name) != old_issue_bytes or original.testzip() is not None:
            raise ValueError("inner and outer originals differ")
        for name, old_record in issue["files"].items():
            before = original.read(name)
            if record(before) != old_record:
                raise ValueError(f"unverified original member {name}")
            data[name] = new_run if name == run_name else operator_source(name, before, public, expert)
            if before != data[name]:
                changed[name] = {"before": old_record, "after": record(data[name])}
        if run_name and original.read(run_name) != old_run:
            raise ValueError("different operation sheet")
    amendment = {
        "revision": "codex-ledger-r01", "writer": WRITER, "launcher": "Cedar",
        "authority_sha256": AUTHORITY, "prior_release_sha256": digest(release_bytes),
        "prior_issue_sha256": rel["issue_sha256"], "prior_archive_sha256": rel["archive_sha256"],
        "builder_sha256": digest(Path(__file__).read_bytes()), "prepare_name": PREPARATION,
        "changed_members": changed, "original_input_book_sha256": digest(book),
    }
    issue["ledger_amendment"] = amendment
    issue["files"] = {n: record(b) for n, b in sorted(data.items())}
    # The original source pins describe the base; the amendment records its signed delta.
    if not public and not expert:
        history = issue["sources"]
        for name, specs in changed.items():
            inherited = history["inherited_members"].pop(name, None)
            prior = history["changed"].get(name)
            base_record = prior["before"] if prior else inherited
            history["changed"][name] = {"before": base_record, "after": specs["after"]}
    data[issue_name] = encoded(issue, expert)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as new_archive:
        for info in infos:
            new_archive.writestr(copy.copy(info), data[info.filename])
    archive = buffer.getvalue()
    rel.update(bytes=len(archive), archive_sha256=digest(archive),
               issue_sha256=digest(data[issue_name]), run_sha256=digest(new_run))
    rel["ledger_amendment_sha256"] = digest(encoded(amendment, expert))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = {rel["archive"]: archive, "release.json": encoded(rel, expert),
             "ISSUE.json": data[issue_name], "RUN.md": new_run, book_name: book}
    for name, content in files.items():
        with (out / name).open("xb") as target:
            target.write(content)
        checked_read(out / name, digest(content))
    return {name: digest(content) for name, content in files.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "authority", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), sort_keys=True))
