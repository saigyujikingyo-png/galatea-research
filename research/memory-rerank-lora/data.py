"""Strict fit-only and label-free native4 projections. Standard library only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

OLD_WORKER_SHA256 = "8cff850289111c313d0f341707514cb314dc176a7d77a30a7b3f57e532b4215d"
FAMILY_MAP_SHA256 = "760b8d05558e9f2f499211768e511c529b13057b1b03088d86e46ef858b37d31"
SPLIT = "MEM-RET-v1:20261105:"
SAFE_FIELDS = ("queryId", "querySha256", "grant4", "pairs")
SOURCE_FIELDS = ("queriesSha256", "pairsSha256", "grantsSha256")
FIT_SOURCE_FIELDS = SOURCE_FIELDS + ("familyMapSha256", "requiredGroupsSha256")
MAX_INPUT_BYTES = 64 * 1024 * 1024


class ContractError(Exception):
    pass


def require(ok, code):
    if not ok:
        raise ContractError(code)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def digest(value):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            "SHA256_REQUIRED")
    return value


def keys(value, expected, code):
    require(type(value) is dict and set(value) == set(expected), code)


def identifier(value):
    require(type(value) is str and
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,119}", value) is not None,
            "IDENTIFIER")
    return value


def _object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _nonfinite(_):
    raise ContractError("NONFINITE_JSON")


def parse(data):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_object,
                          parse_constant=_nonfinite)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ContractError("INVALID_JSON") from exc


def read_bound(path, expected_sha256, max_bytes=MAX_INPUT_BYTES):
    digest(expected_sha256)
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and
            not (getattr(path.lstat(), "st_file_attributes", 0) & 0x400), "INPUT_REGULAR")
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    require(0 < len(raw) <= max_bytes, "INPUT_SIZE")
    require(sha(raw) == expected_sha256, "INPUT_SHA256")
    return parse(raw)


def old_worker():
    path = Path(__file__).resolve().parents[2] / "scripts" / "memory-reranker-worker.py"
    raw = path.read_bytes()
    require(sha(raw) == OLD_WORKER_SHA256, "OLD_WORKER_SHA256")
    # Execute exactly the hashed bytes; a second path read cannot race verification.
    spec = importlib.util.spec_from_loader("memory_rerank_original", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    require(sha(module._json_bytes(module.TEMPLATES)) == module.TEMPLATE_SHA256,
            "TEMPLATE_SHA256")
    return module


def ref(value):
    keys(value, ("memoryId", "revision"), "REF_FIELDS")
    identifier(value["memoryId"])
    require(type(value["revision"]) is int and value["revision"] == 1, "REF_REVISION")
    return (value["memoryId"], value["revision"])


def is_fit(family_id):
    identifier(family_id)
    return int.from_bytes(hashlib.sha256((SPLIT + family_id).encode("utf-8")).digest()[:4],
                          "big") % 10 < 7


def safe_query(query):
    return {key: query[key] for key in SAFE_FIELDS}


def group_indices(query):
    """Original required groups, intersected with this query's complete grant4."""
    refs = [ref(item) for item in query["grant4"]]
    groups = []
    for group in query["requiredGroups"]:
        positive = {ref(item) for item in group}
        indices = [i for i, item in enumerate(refs) if item in positive]
        require(bool(indices), "REQUIRED_GROUP_MISSING")
        groups.append(indices)
    return groups


def validate(value, training, native_counts=True):
    keys(value, ("format", "source", "queries"), "PROJECTION_FIELDS")
    expected_format = "memory-rerank-lora-" + ("fit" if training else "inference") + "-v1"
    require(value["format"] == expected_format, "PROJECTION_FORMAT")
    keys(value["source"], FIT_SOURCE_FIELDS if training else SOURCE_FIELDS, "SOURCE_FIELDS")
    for item in value["source"].values():
        digest(item)
    if training:
        require(value["source"]["familyMapSha256"] == FAMILY_MAP_SHA256, "FAMILY_MAP_SHA256")
    queries = value["queries"]
    require(type(queries) is list and 0 < len(queries) <= 298, "QUERY_COUNT")
    old = old_worker()
    query_ids, pair_ids, families = set(), set(), set()
    answerable = 0
    for query in queries:
        keys(query, SAFE_FIELDS + (("familyId", "requiredGroups") if training else ()),
             "QUERY_FIELDS")
        query_id = identifier(query["queryId"])
        require(query_id not in query_ids, "DUPLICATE_QUERY")
        query_ids.add(query_id)
        grant, pairs = query["grant4"], query["pairs"]
        require(type(grant) is list and len(grant) == 4 and
                type(pairs) is list and len(pairs) == 4, "ORIGINAL_GRANT4_REQUIRED")
        refs = [ref(item) for item in grant]
        require(len(set(refs)) == 4, "DUPLICATE_REF")
        query_content = None
        for position, pair in enumerate(pairs):
            try:
                old.validate_pair(pair)
            except old.WorkerFailure as exc:
                raise ContractError(exc.code) from exc
            require(pair["queryId"] == query_id and
                    (pair["memoryId"], pair["revision"]) == refs[position], "PAIR_GRANT_BINDING")
            content = [pair["queryText"], pair["asOf"]]
            if query_content is None:
                query_content = content
            require(content == query_content, "QUERY_CONTENT_BINDING")
            require(pair["pairId"] not in pair_ids, "DUPLICATE_PAIR")
            pair_ids.add(pair["pairId"])
        require(digest(query["querySha256"]) == sha(canonical(query_content)), "QUERY_SHA256")
        if training:
            family = identifier(query["familyId"])
            require(is_fit(family), "CALIBRATION_FAMILY_REJECTED")
            families.add(family)
            groups = query["requiredGroups"]
            require(type(groups) is list and len(groups) <= 64, "REQUIRED_GROUPS")
            seen_groups = set()
            for group in groups:
                require(type(group) is list and 0 < len(group) <= 1024, "REQUIRED_GROUP")
                group_refs = [ref(item) for item in group]
                require(len(group_refs) == len(set(group_refs)), "DUPLICATE_GROUP_REF")
                normalized = tuple(sorted(group_refs))
                require(normalized not in seen_groups, "DUPLICATE_GROUP")
                seen_groups.add(normalized)
            group_indices(query)
            answerable += bool(groups)
    if native_counts:
        if training:
            require((len(queries), len(families), answerable, len(queries) - answerable,
                     len(pair_ids)) == (209, 128, 172, 37, 836), "NATIVE4_FIT_COUNTS")
        else:
            require((len(queries), len(pair_ids)) == (298, 1192), "NATIVE4_INFERENCE_COUNTS")
    return value


def load_projection(path, expected_sha256, training):
    return validate(read_bound(path, expected_sha256), training, native_counts=True)


def match_fit_inference(fit, inference):
    require(all(fit["source"][key] == inference["source"][key] for key in SOURCE_FIELDS),
            "SOURCE_PROJECTION_MISMATCH")
    by_id = {query["queryId"]: query for query in inference["queries"]}
    ids = [query["queryId"] for query in fit["queries"]]
    require(ids == [query["queryId"] for query in inference["queries"]
                    if query["queryId"] in set(ids)], "FIT_QUERY_ORDER")
    for query in fit["queries"]:
        require(query["queryId"] in by_id and safe_query(query) == by_id[query["queryId"]],
                "FIT_SAFE_PROJECTION_MISMATCH")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("validate-fit", "validate-inference"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--input-sha256", required=True)
    args = parser.parse_args(argv)
    value = load_projection(args.input, args.input_sha256, args.mode == "validate-fit")
    print(canonical({"status": "VALID_DECLARATIONS_ONLY", "format": value["format"],
                     "sha256": args.input_sha256, "queries": len(value["queries"]),
                     "pairs": 4 * len(value["queries"])}).decode("utf-8"))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(canonical({"status": "FAILED", "error": str(exc) if isinstance(exc, ContractError)
                         else type(exc).__name__}).decode("utf-8"), file=sys.stderr)
        sys.exit(1)
