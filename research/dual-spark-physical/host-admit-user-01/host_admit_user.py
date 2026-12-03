"""Cedar host entry for the two original qualifications of native-kv-duplex-ab-w01-r01."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

TAG = "native-kv-duplex-ab-w01-r01"
PREP = Path("site-data/project") / (TAG + "-inputs") / "prepare-01"
RELEASE = "e48bd5df4e35f4bae2fce0c7b60534e6950aa6d2960da853350f029d06a8cfbb"
ISSUE = "8b3e93a4f623fd3f56f0861c4a37104788db76198f0542a18f588252745a739f"
ARCHIVE = "71b3c7532035ee8ebc3a85e928b12678d96a60fa19201139695c5acaab2810a9"
QUALIFIED = {"A": "36ba80837fb1d3de667600877bbca2024133982c25ec4bd525a3dafdcdbc9201",
             "B": "a45f070e7278496f1b371dfe38b98e4b3092e5154edbbecec0de36c28363e7fd"}
SOURCE = "becca721bee33a152d5cca8f04aefc763129ac47eacc4fbae29497539e163bc8"
HOST_SOURCE = "3b39a190444392d3c17637975a320e08cfb8a388fe39f6b855aa90e3d5229edc"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def pinned(path, expected):
    require(path.is_file() and path.resolve() == path, "missing or indirect " + path.name)
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, "different " + path.name)
    return data


def host_source(original):
    require(sha256(original).hexdigest() == SOURCE, "different signed host source")
    # Both insertions are inside the admission-only branch. The original create intent records the actual argv.
    create = b'        prefix+=["--gpus"'
    inspect = b'            need(len(requests)==1 and requests[0]["DeviceIDs"]'
    changed = original.replace(create, b'        prefix+=["--user",f"{os.geteuid()}:{os.getegid()}"]\n' + create)
    changed = changed.replace(inspect, b'            fields(meta["Config"],User=f"{os.geteuid()}:{os.getegid()}")\n' + inspect)
    require(sha256(changed).hexdigest() == HOST_SOURCE, "different rebuilt host source")
    return changed


def load_host(issue):
    # Read the original local import closure before the signed host code imports it.
    for name in ("duplex_contract", "duplex_evidence", "duplex_runtime", "duplex_ticket", "pack_duplex"):
        relative = "physical/" + name + ".py"
        pinned(PREP / relative, issue["files"][relative]["sha256"])
    path = PREP / "physical/duplex_qualification.py"
    changed = host_source(pinned(path, SOURCE))
    namespace = {"__name__": "duplex_host_admit_user", "__file__": str(path)}
    exec(compile(changed, str(path), "exec"), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("cmd", choices=["host-admit"])
    parser.add_argument("--role", choices=QUALIFIED, required=True)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--pair-sha256", required=True)
    parser.add_argument("--release-sha256", choices=[RELEASE], required=True)
    parser.add_argument("--qualified-sha256", required=True)
    args = parser.parse_args()
    require(args.qualified_sha256 == QUALIFIED[args.role], "different role qualification")
    require((os.geteuid(), os.getegid()) == (1000, 1000), "expected original operator UID:GID 1000:1000")
    release = json.loads(pinned(PREP / "release.json", RELEASE))
    issue = json.loads(pinned(PREP / "ISSUE.json", ISSUE))
    require(release["ticket"] == issue["ticket"] == TAG and release["issue_sha256"] == ISSUE and
            release["archive_sha256"] == ARCHIVE, "wrong physical release")
    pinned(PREP / (TAG + ".zip"), ARCHIVE)
    pinned(PREP / "qualified.json", QUALIFIED[args.role])
    namespace = load_host(issue)
    # The signed host checks the site, all five delivery files, the pair, window, CUDA and once receipts.
    result = namespace["host_check"](args)
    sys.stdout.buffer.write(namespace["raw"](result))


if __name__ == "__main__":
    main()
