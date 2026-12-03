"""Functions inserted into the original target operator for this A-only release."""


def material(root, pins):
    check(set(pins) == {"ISSUE.json",ZIP,"release.json"} and all(HEX.fullmatch(v) for v in pins.values()), "package pins")
    parts = {name:regular(root,name).read_bytes() for name in pins}
    check(all(sha(raw) == pins[name] for name,raw in parts.items()), "Root physical files")
    issue = parse(parts["ISSUE.json"])
    release = parse(parts["release.json"])
    check(issue["ticket"] == TAG and issue["node"] == NODE and issue["launcher"] == issue["ledger_writer"] == "Codex"
          and issue["launcher_thread"] == CEDAR and issue["image"] == IMAGE and issue["reservation_text"] == BODY
          and issue["input_book_sha256"] == BOOK and issue["science_device_sha256"] == DEVICE
          and release["issue_sha256"] == pins["ISSUE.json"] and release["archive_sha256"] == pins[ZIP], "physical roots")
    with zipfile.ZipFile(io.BytesIO(parts[ZIP])) as z:
        check(sorted(z.namelist()) == sorted([*issue["files"],"operator/ISSUE.json"]), "device inventory")
        for name, m in issue["files"].items():
            raw = regular(root,name).read_bytes()
            check(record(raw) == m and z.read(name) == raw, "staging content "+name)
        check(z.read("operator/ISSUE.json") == regular(root,"operator/ISSUE.json").read_bytes() == parts["ISSUE.json"],
              "mounted ISSUE")
    return parts,issue


def main():
    check(len(sys.argv) == 4 and sys.argv[1] in ("admission","lease","launch"), "phase, request path and external SHA required")
    action,path,pin = sys.argv[1:]
    raw = Path(path).read_bytes()
    check(HEX.fullmatch(pin) and sha(raw) == pin, "Root phase request pin")
    req = parse(raw)
    check(req["ticket"] == TAG and req["action"] == action and req["owner_thread"] == CEDAR and
          socket.gethostname() == NODE and pwd.getpwuid(os.getuid()).pw_name == USER and os.getuid() == 1000 and
          os.environ.get("CEDAR_OWNER_THREAD") == CEDAR and os.environ.get("CEDAR_OPERATOR") == "Codex"
          and JOB.resolve() == JOB and PREP.resolve() == PREP, "station, ticket or acting Codex")
    b = booking(req, action != "admission")
    check(b["role"] == "A" and b["node"] == NODE and b["issue_sha256"] == req["pins"]["ISSUE.json"], "Windows A original")
    result = {"admission":admission,"lease":register_physical,"launch":launch}[action](req)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
