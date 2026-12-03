"""Verify the B′ add-on and its unmodified B1 operator after unpacking a release."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


B1_MANIFEST_SHA256 = "0f57e3f2260e2efd571aee955520a9442b7f1556f5a8e9911b1a42d7f2ca62e2"
B1_COMMIT = "315ccd9736d6068a272ae7ef6b7a3fe8ab288a5f"


def verified_manifest(path, expected_sha256):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"manifest digest differs: {path.name}")
    return json.loads(data)


def check_files(root, records, *, addon):
    if not isinstance(records, dict) or not records:
        raise ValueError("empty file manifest")
    for name, record in records.items():
        relative = PurePosixPath(name)
        if (relative.is_absolute() or relative.as_posix() != name or ".." in relative.parts
                or "\\" in name or ":" in name or relative.parts[:1] != ("research",)):
            raise ValueError(f"invalid source path: {name}")
        if (relative.parts[:2] == ("research", "c2c-bprime")) != addon:
            raise ValueError(f"unexpected source directory: {name}")
        path = root.joinpath(*relative.parts)
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"missing or redirected source: {name}")
        data = path.read_bytes()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"source differs: {name}")


def verify(root, expected_addon):
    root = root.resolve(strict=True)
    base = verified_manifest(root / "PACKAGE.json", B1_MANIFEST_SHA256)
    addon = verified_manifest(root / "BPRIME.json", expected_addon)
    if base.get("commit") != B1_COMMIT or base.get("schema") != "galatea.c2c.operator-package.v1":
        raise ValueError("B1 operator identity differs")
    if (addon.get("schema") != "galatea.c2c.bprime-release.v1"
            or addon.get("base_package_sha256") != B1_MANIFEST_SHA256):
        raise ValueError("B′ release does not reference this B1 operator")
    check_files(root, base["files"], addon=False)
    check_files(root, addon["files"], addon=True)
    expected_sources = {name for name in base["files"] | addon["files"] if name.endswith(".py")}
    actual_sources = {path.relative_to(root).as_posix() for path in (root / "research").rglob("*.py")}
    if expected_sources != actual_sources:
        raise ValueError("unlisted or missing Python source in research directory")
    return {"base_commit": B1_COMMIT, "addon_commit": addon["commit"],
            "base_files": len(base["files"]), "addon_files": len(addon["files"]),
            "addon_manifest_sha256": expected_addon}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", type=Path, required=True, help="unpacked operator root")
    parser.add_argument("--manifest-sha256", required=True, help="issued SHA-256 of BPRIME.json")
    args = parser.parse_args()
    print(json.dumps(verify(args.operator, args.manifest_sha256), ensure_ascii=False))


if __name__ == "__main__":
    main()
