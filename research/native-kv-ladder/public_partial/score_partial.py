"""Rebuild the registered A2/A3 packets from both original returns and apply the existing scientific gates."""
import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from settled_inputs import ALLOCATION, TICKET, canonical, digest, read_a_intents, scoreable_rows

from return_issue import AUTHORITY, ISSUE, PACKAGE, RELEASE_MANIFEST, ROOT_ISSUE, custody, verified_pair
REGISTRATION = "b55d69cb14d0ef61c8d6dfaa0a9e88cbf45223fdbae40b86e108cbbfa79d6fce"
BOARD_READER = "4d7f15ab291fe53e0aad9d0237d620c1f79c70c79a49f26e572e0d654d65be5d"
ORIGINAL_SCORE = "7706157a89c0a0b73de620be1ef23e4e0b88b06654a480617f41507b1d4687b9"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def checked_file(path, expected):
    stream = path.open("rb")
    try:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "original file SHA differs: " + path.name)
        stream.seek(0)
        return stream
    except BaseException:
        stream.close()
        raise

def member_bytes(archive, name):
    members = [entry for entry in archive.getmembers() if entry.name == name]
    require(len(members) == 1 and members[0].isfile(), "missing, duplicate or non-regular original: " + name)
    return archive.extractfile(members[0]).read()

def read_returns(tmp, args):
    raw_a = None
    originals = {}
    proofs = {}
    for role in ("A", "B"):
        name = role.lower()
        with checked_file(getattr(args, name), getattr(args, name + "_sha256")) as stream:
            with tarfile.open(fileobj=stream, mode="r:*") as archive:
                root = TICKET + "/" + role
                allocation = member_bytes(archive, root + "/allocation.json")
                require(digest(allocation) == ALLOCATION and member_bytes(archive, "public-allocation.json") == allocation,
                        "different physical allocation")
                raw = member_bytes(archive, root + "/original.jsonl")
                used = {root+"/allocation.json":allocation, "public-allocation.json":allocation, root+"/original.jsonl":raw}
                proofs[role] = custody(archive, member_bytes, used)
        folder = tmp / root
        folder.mkdir(parents=True)
        (folder / "allocation.json").write_bytes(allocation)
        (folder / "original.jsonl").write_bytes(raw)
        originals[role] = digest(raw)
        if role == "A":
            raw_a = raw
    return json.loads(allocation), raw_a, originals, proofs

def load_project(package, dest):
    # Load the same public, answer-free device projector. The file handle remains bound through verification and read.
    with checked_file(package, PACKAGE) as stream, ZipFile(stream) as archive:
        issue_bytes = archive.read("ISSUE.json")
        require(digest(issue_bytes) == ISSUE, "package contains a different physical ISSUE")
        for entry in archive.infolist():
            if not entry.filename.endswith(".py"):
                continue
            name = PurePosixPath(entry.filename)
            require(not name.is_absolute() and ".." not in name.parts, "different package layout")
            output = dest / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as target:
                target.write(archive.read(entry))
    sys.path[:0] = [str(dest / item) for item in ("", "physical", "public_science/source", "bridge", "model")]
    from public_runner.receipts import project
    # An embedding process may already have an older physical contract under the public import name.
    # Load this stdlib-only module under its signed package identity to keep the two revisions distinct.
    modname = "_galatea_public_contract_" + PACKAGE
    if modname not in sys.modules:
        spec = spec_from_file_location(modname, dest/"physical/duplex_contract.py")
        require(spec is not None and spec.loader is not None, "missing signed physical contract")
        contract = module_from_spec(spec)
        sys.modules[modname] = contract
        try:
            spec.loader.exec_module(contract)
        except BaseException:
            sys.modules.pop(modname, None)
            raise
    contract = sys.modules[modname]
    issue = contract.parse(issue_bytes)
    contract.issue_check(issue)
    require(issue["issuer"]=="Galatea Ubuntu Root" and issue["operator_amendment"]["authority_sha256"]==AUTHORITY,
            "different physical issuing authority")
    return project, issue, contract

def score(args):
    offline = args.board.resolve() / "offline"
    require(digest((offline / "score.py").read_bytes()) == ORIGINAL_SCORE, "different original score entry")
    sys.path.insert(0, str(offline))
    import score as registered
    require(Path(registered.__file__).resolve() == offline / "score.py", "different imported score module")
    registered.verify(args.board, REGISTRATION, BOARD_READER)
    readings = []
    if args.reading is not None or args.reading_sha256 is not None:
        require(args.reading is not None and args.reading_sha256 is not None, "independent A3 reading requires its SHA")
        with checked_file(args.reading, args.reading_sha256) as source:
            readings = json.load(source)
    with TemporaryDirectory(prefix="public-partial-") as name:
        tmp = Path(name)
        allocation, raw_a, originals, proofs = read_returns(tmp, args)
        attempts = read_a_intents(raw_a, allocation, args.origin)
        project, issue, contract = load_project(args.package, tmp/"frozen")
        binding = verified_pair(proofs, issue, contract, args.origin)
        packets = project(tmp, allocation, args.origin)
        lanes = {}
        for lane in ("A2", "A3"):
            packet = packets[lane]
            require(packet["original_sha256"] == originals, "projector source hash differs")
            rows, states = scoreable_rows(packet, allocation, attempts)
            result = registered.a2(rows) if lane == "A2" else registered.a3(rows, packet["traces"], readings)
            lanes[lane] = dict(packet_sha256=digest(canonical(packet)), disposition=states, result=result)
    return dict(ticket=TICKET, origin=args.origin, reader=args.reader, package_sha256=PACKAGE,
                board_registration_sha256=REGISTRATION, inherited_reader_sha256=BOARD_READER,
                allocation_sha256=ALLOCATION, first_tars={"A":args.a_sha256, "B":args.b_sha256},
                root_issue_sha256=ROOT_ISSUE, issue_sha256=ISSUE, physical_release_manifest_sha256=RELEASE_MANIFEST,
                operator_authority_sha256=AUTHORITY, physical_return_binding=binding,
                original_logs=originals, reading_sha256=args.reading_sha256, lanes=lanes)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("board", "package", "a", "b", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key in ("a-sha256", "b-sha256", "reader"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--origin", choices=("target","synthetic"), required=True)
    parser.add_argument("--reading", type=Path)
    parser.add_argument("--reading-sha256")
    args = parser.parse_args()
    result = score(args)
    with args.out.open("xb") as output:
        output.write(canonical(result))

if __name__ == "__main__":
    main()
