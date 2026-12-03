#!/usr/bin/env python3
"""/0.2 export to receiver adapter (experiment acceptance tool, not project code), 2026-11-02.

Turns a pinned CorpusMessagesExport/0.2 handoff package into, per split, the JSONL file the receiving trainer reads and
the neutral ReceiverPreflightManifest/0.1 that receiver_preflight.py (PR #78) checks against it. It verifies everything
it relies on and invents nothing. The package is a pinned engineering handoff: it creates no live source capability,
no current permission and no training authority; trainingReady stays false and trainingJobPolicy NOT_AUTHORIZED.

Checks, in order. Every failure is a fixed code; any failure writes the report only, never data files.
  1. Package: the file's sha256 equals the externally pinned value; closed top-level shape; synthetic qualification;
     no native model calls; receiverAcceptance NOT_RUN, trainingReady false, trainingJobPolicy NOT_AUTHORIZED.
  2. Artifacts: closed {ref, plaintextUtf8}; refs are unique. ArtifactRef.digest/bytes bind the encrypted artifact and
     are never used to check plaintext.
  3. Receipt /0.2 and manifest /0.2: closed shapes and evidence fields; sha256(manifest plaintext) = manifestDigest;
     sha256(canonical(sourceBinding)) = sourceBindingDigest and sha256(canonical(profile)) = profileDigest (the
     profile holds host paths: only its digest is used); receipt and manifest agree on every shared field.
  4. Batches: closed shape, index = position, split-separated (train before dev), excluded rows EXCLUDED_TOO_LONG with
     more than 2048 tokens.
  5. Rows: closed shape; split matches; the JSONL line is found by its shard ref and line number and every shard line
     is used exactly once, in order; sha256(line) = messagesDigest. Token arrays are rebuilt from the label chunks by
     offset (contiguous from 0); the padded inputIds/labels/attentionMask digests are checked; positions are checked
     (mask = 1 exactly below fullTokens; labels -100 before promptTokens, equal to the ids up to fullTokens, -100 in
     padding; padding ids 11; one EOS 11, last); every row of a batch has the batch width; then the arrays are cut to
     fullTokens and the unpadded digests computed.
  6. Totals: rows, fullTokens, lossTokens (answer tokens) and paddingTokens per split equal the manifest and receipt;
     eligible = exported + excluded.

Output (only when nothing failed) into a new directory created exclusively: train.jsonl, train.manifest.json,
dev.jsonl, dev.manifest.json, and always adapter-report.json. Reports and manifests hold digests, counts and fixed
codes only: no text, no host paths. Exit codes: 0 adapted; 1 rejected; 2 usage or environment (fixed code).
usage: export_to_receiver.py --package PACKAGE.json --package-sha256 HEX --out-dir NEW_DIR
"""
import argparse
import hashlib
import json
import os
import re
import sys

PACKAGE_VERSIONS = ("SyntheticFormalReceiverPackage/0.1",)
MANIFEST_OUT_VERSION = "ReceiverPreflightManifest/0.1"
REPORT_VERSION = "ReceiverAdapterReport/0.1"
DIGEST = re.compile(r"[0-9a-f]{64}")
OPAQUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
GATE, EOS, PAD = 2048, 11, 11
KINDS = ("corpus-messages-manifest", "corpus-messages-batch", "corpus-messages-labels", "corpus-messages-jsonl")
EVIDENCE = {"actualTrainerParity": "NOT_RUN", "attentionMaskEvidence": "LOCALLY_DERIVED_NOT_RECEIVER_PRODUCED",
            "trainingReady": False, "trainingJobPolicy": "NOT_AUTHORIZED", "packing": "OFF"}
TOTALS = ("rows", "fullTokens", "lossTokens", "paddingTokens")
ROW_KEYS = {"metadata", "messagesDigest", "promptTokens", "answerTokens", "fullTokens", "paddingTokens",
            "inputIdsDigest", "labelsDigest", "attentionMaskDigest", "jsonlRef", "line", "tokenChunks"}
ENV_CODES = ("USAGE", "PACKAGE_UNREADABLE", "OUTPUT_EXISTS", "OUTPUT_UNWRITABLE", "INTERNAL")


class Rejected(Exception):
    """A fixed rejection code; no message text reaches the report."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def require(condition, code):
    if not condition:
        raise Rejected(code)


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def canonical(value):
    """The exporter's canonical JSON (wf1-json canonical()): sorted keys, no spaces, UTF-8."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def is_digest(x):
    return isinstance(x, str) and DIGEST.fullmatch(x) is not None


def is_int(x, minimum=0, maximum=None):
    return type(x) is int and x >= minimum and (maximum is None or x <= maximum)


def closed(value, keys, code):
    require(isinstance(value, dict) and set(value) == set(keys), code)
    return value


def no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def parse(text, code):
    try:
        return json.loads(text, object_pairs_hook=no_duplicates)
    except (ValueError, TypeError):
        raise Rejected(code)


def ref_key(ref, code="ARTIFACT_SHAPE"):
    closed(ref, ("bytes", "digest", "id", "kind", "partition"), code)
    require(is_int(ref["bytes"], 1) and is_digest(ref["digest"]) and ref["kind"] in KINDS
            and isinstance(ref["id"], str) and OPAQUE.fullmatch(ref["id"])
            and isinstance(ref["partition"], str) and OPAQUE.fullmatch(ref["partition"]), code)
    return (ref["id"], ref["kind"], ref["partition"], ref["digest"], ref["bytes"])


class Store:
    """The package's artifacts by full ref. Each ref may be used at most as often as the export references it."""

    def __init__(self, artifacts):
        require(isinstance(artifacts, list) and artifacts, "ARTIFACT_SHAPE")
        self.items = {}
        for a in artifacts:
            closed(a, ("plaintextUtf8", "ref"), "ARTIFACT_SHAPE")
            require(isinstance(a["plaintextUtf8"], str), "ARTIFACT_SHAPE")
            key = ref_key(a["ref"])
            require(key not in self.items, "ARTIFACT_DUPLICATE")
            self.items[key] = a["plaintextUtf8"]
        self.used = set()

    def get(self, ref, kind):
        key = ref_key(ref, "ARTIFACT_SHAPE")
        require(key[1] == kind, "ARTIFACT_KIND")
        require(key in self.items, "ARTIFACT_MISSING")
        self.used.add(key)
        return self.items[key]


def check_totals(t):
    closed(t, TOTALS, "TOTALS_SHAPE")
    require(all(is_int(t[k]) for k in TOTALS), "TOTALS_SHAPE")
    return t


def rebuild(store, chunk_refs):
    """Token arrays from the label chunks, in offset order, contiguous from 0."""
    require(isinstance(chunk_refs, list) and 1 <= len(chunk_refs) <= 8, "CHUNK_SHAPE")
    ids, labels, mask = [], [], []
    for ref in chunk_refs:
        c = parse(store.get(ref, "corpus-messages-labels"), "CHUNK_SHAPE")
        closed(c, ("attentionMask", "inputIds", "labels", "offset", "version"), "CHUNK_SHAPE")
        require(c["version"] == "CorpusMessagesLabelChunk/0.1", "CHUNK_SHAPE")
        require(is_int(c["offset"]) and c["offset"] == len(ids), "CHUNK_OFFSET")
        n = len(c["inputIds"]) if isinstance(c["inputIds"], list) else -1
        require(1 <= n <= GATE and isinstance(c["labels"], list) and isinstance(c["attentionMask"], list)
                and len(c["labels"]) == n and len(c["attentionMask"]) == n, "CHUNK_SHAPE")
        require(all(is_int(x) for x in c["inputIds"]) and all(type(x) is int for x in c["labels"])
                and all(x in (0, 1) and type(x) is int for x in c["attentionMask"]), "CHUNK_SHAPE")
        ids += c["inputIds"]
        labels += c["labels"]
        mask += c["attentionMask"]
    return ids, labels, mask


def check_row(store, row, split, shards):
    """Returns the neutral manifest entry (without line number) and the JSONL line for one exported row."""
    require(isinstance(row, dict) and set(row) == ROW_KEYS, "ROW_SHAPE")
    require(isinstance(row["metadata"], dict) and row["metadata"].get("split") == split, "ROW_SPLIT")
    for k in ("messagesDigest", "inputIdsDigest", "labelsDigest", "attentionMaskDigest"):
        require(is_digest(row[k]), "ROW_SHAPE")
    p, a, f, pad = row["promptTokens"], row["answerTokens"], row["fullTokens"], row["paddingTokens"]
    require(is_int(p, 1) and is_int(a, 2) and is_int(f, 1, GATE) and is_int(pad) and p + a == f, "ROW_SHAPE")
    require(is_int(row["line"]), "ROW_SHAPE")
    shard_key = ref_key(row["jsonlRef"], "ROW_SHAPE")
    if shard_key not in shards:
        text = store.get(row["jsonlRef"], "corpus-messages-jsonl")
        require(text.endswith("\n"), "SHARD_LINE")
        shards[shard_key] = {"lines": text[:-1].split("\n"), "next": 0}
    shard = shards[shard_key]
    require(row["line"] == shard["next"] and row["line"] < len(shard["lines"]), "SHARD_LINE")
    shard["next"] += 1
    line = shard["lines"][row["line"]]
    require(sha256(line) == row["messagesDigest"], "MESSAGES_DIGEST")
    ids, labels, mask = rebuild(store, row["tokenChunks"])
    width = f + pad
    require(len(ids) == width, "CHUNK_SHAPE")
    require(sha256(canonical(ids)) == row["inputIdsDigest"] and sha256(canonical(labels)) == row["labelsDigest"]
            and sha256(canonical(mask)) == row["attentionMaskDigest"], "PADDED_DIGEST")
    require(all(mask[i] == (1 if i < f else 0) for i in range(width)), "POSITION_RULE")
    require(all(ids[i] == PAD for i in range(f, width)), "POSITION_RULE")
    require(all(labels[i] == -100 for i in range(p)) and all(labels[i] == ids[i] for i in range(p, f))
            and all(labels[i] == -100 for i in range(f, width)), "LABEL_RULE")
    require(ids[f - 1] == EOS and ids[p:f].count(EOS) == 1, "EOS_RULE")
    entry = {"messagesDigest": row["messagesDigest"], "promptTokens": p, "answerTokens": a, "fullTokens": f,
             "inputIdsDigest": sha256(canonical(ids[:f])), "labelsDigest": sha256(canonical(labels[:f]))}
    return entry, line, width, pad


def adapt(pkg_bytes, pinned_sha):
    """Returns (report, outputs). outputs maps file name -> bytes, empty when rejected."""
    report = {"version": REPORT_VERSION, "packageSha256": sha256(pkg_bytes), "codes": [],
              "trainingReady": False, "trainingJobPolicy": "NOT_AUTHORIZED", "receiverAcceptance": "NOT_RUN"}
    try:
        require(report["packageSha256"] == pinned_sha, "PACKAGE_SHA256_MISMATCH")
        pkg = parse(pkg_bytes.decode("utf-8"), "PACKAGE_SHAPE")
        closed(pkg, ("artifacts", "exportReceipt", "nativeModelCalls", "qualification", "readerBuildDigest",
                     "receiverAcceptance", "sourceCommit", "syntheticFetches", "trainingJobPolicy", "trainingReady",
                     "version"), "PACKAGE_SHAPE")
        require(pkg["version"] in PACKAGE_VERSIONS and is_digest(pkg["readerBuildDigest"])
                and isinstance(pkg["sourceCommit"], str) and re.fullmatch(r"[0-9a-f]{40}", pkg["sourceCommit"])
                and is_int(pkg["syntheticFetches"]), "PACKAGE_SHAPE")
        require(pkg["qualification"] == "SYNTHETIC_FIXTURE" and pkg["nativeModelCalls"] == 0
                and pkg["receiverAcceptance"] == "NOT_RUN" and pkg["trainingReady"] is False
                and pkg["trainingJobPolicy"] == "NOT_AUTHORIZED", "PACKAGE_AUTHORITY")
        store = Store(pkg["artifacts"])
        r = closed(pkg["exportReceipt"], ("version", "exportId", "manifestRef", "manifestDigest", "sourceBindingDigest",
                                          "profileDigest", "receiverMaxSequenceTokens", "eligible", "excluded", "train",
                                          "dev", *EVIDENCE), "RECEIPT_SHAPE")
        require(r["version"] == "CorpusMessagesExportReceipt/0.2" and isinstance(r["exportId"], str)
                and OPAQUE.fullmatch(r["exportId"]) and is_digest(r["manifestDigest"])
                and is_digest(r["sourceBindingDigest"]) and is_digest(r["profileDigest"])
                and r["receiverMaxSequenceTokens"] == GATE, "RECEIPT_SHAPE")
        require(all(r[k] == v and type(r[k]) is type(v) for k, v in EVIDENCE.items()), "RECEIPT_EVIDENCE")
        for k in ("eligible", "excluded"):
            closed(r[k], ("train", "dev"), "RECEIPT_SHAPE")
            require(is_int(r[k]["train"]) and is_int(r[k]["dev"]), "RECEIPT_SHAPE")
        check_totals(r["train"])
        check_totals(r["dev"])
        text = store.get(r["manifestRef"], "corpus-messages-manifest")
        require(sha256(text) == r["manifestDigest"], "MANIFEST_DIGEST")
        m = parse(text, "MANIFEST_SHAPE")
        closed(m, ("version", "exportId", "sourceBinding", "sourceBindingDigest", "profile", "profileDigest",
                   "workerDigest", "receiverMaxSequenceTokens", "batches", "eligible", "excluded", "train", "dev",
                   *EVIDENCE), "MANIFEST_SHAPE")
        require(m["version"] == "CorpusMessagesExport/0.2" and is_digest(m["workerDigest"])
                and isinstance(m["sourceBinding"], dict) and isinstance(m["profile"], dict)
                and isinstance(m["batches"], list), "MANIFEST_SHAPE")
        require(sha256(canonical(m["sourceBinding"])) == m["sourceBindingDigest"], "SOURCE_BINDING_DIGEST")
        require(sha256(canonical(m["profile"])) == m["profileDigest"], "PROFILE_DIGEST")
        require(all(m[k] == r[k] for k in ("exportId", "sourceBindingDigest", "profileDigest",
                                           "receiverMaxSequenceTokens", "eligible", "excluded", "train", "dev",
                                           *EVIDENCE)), "MANIFEST_BINDING")
        splits = {s: {"lines": [], "rows": [], "padding": 0, "excluded": 0} for s in ("train", "dev")}
        shards, seen_dev = {}, False
        for index, bref in enumerate(m["batches"]):
            b = parse(store.get(bref, "corpus-messages-batch"), "BATCH_SHAPE")
            closed(b, ("version", "index", "split", "rows", "excluded"), "BATCH_SHAPE")
            require(b["version"] == "CorpusMessagesExportBatch/0.1" and b["index"] == index
                    and b["split"] in ("train", "dev") and isinstance(b["rows"], list)
                    and isinstance(b["excluded"], list) and len(b["rows"]) + len(b["excluded"]) <= 32, "BATCH_SHAPE")
            require(not (seen_dev and b["split"] == "train"), "BATCH_ORDER")
            seen_dev = seen_dev or b["split"] == "dev"
            target = splits[b["split"]]
            widths = set()
            for row in b["rows"]:
                entry, line, width, pad = check_row(store, row, b["split"], shards)
                widths.add(width)
                target["rows"].append(entry)
                target["lines"].append(line)
                target["padding"] += pad
            require(len(widths) <= 1, "BATCH_WIDTH")
            for x in b["excluded"]:
                closed(x, ("metadata", "fullTokens", "reason"), "EXCLUDED_SHAPE")
                require(x["reason"] == "EXCLUDED_TOO_LONG" and is_int(x["fullTokens"], GATE + 1)
                        and isinstance(x["metadata"], dict) and x["metadata"].get("split") == b["split"],
                        "EXCLUDED_SHAPE")
                target["excluded"] += 1
        require(all(s["next"] == len(s["lines"]) for s in shards.values()), "SHARD_COVERAGE")
        require(store.used == set(store.items), "ARTIFACT_UNUSED")
        outputs, summary = {}, {}
        source = {"kind": "CorpusMessagesExport/0.2", "qualification": pkg["qualification"], "exportId": r["exportId"],
                  "manifestDigest": r["manifestDigest"], "sourceBindingDigest": r["sourceBindingDigest"],
                  "profileDigest": r["profileDigest"], "packageSha256": report["packageSha256"]}
        for split, s in splits.items():
            got = {"rows": len(s["rows"]), "fullTokens": sum(e["fullTokens"] for e in s["rows"]),
                   "lossTokens": sum(e["answerTokens"] for e in s["rows"]), "paddingTokens": s["padding"]}
            require(got == m[split] == r[split], "TOTALS_MISMATCH")
            require(m["eligible"][split] == got["rows"] + s["excluded"] and m["excluded"][split] == s["excluded"],
                    "ELIGIBLE_MISMATCH")
            data = "".join(line + "\n" for line in s["lines"]).encode("utf-8")
            manifest = {"version": MANIFEST_OUT_VERSION, "source": source, "split": split,
                        "file": {"bytes": len(data), "sha256": sha256(data), "rows": len(s["rows"])},
                        "rows": [dict(line=k, **e) for k, e in enumerate(s["rows"])],
                        "totals": {k: got[k] for k in ("rows", "fullTokens", "lossTokens")}}
            manifest_bytes = (canonical(manifest) + "\n").encode("utf-8")
            outputs[split + ".jsonl"] = data
            outputs[split + ".manifest.json"] = manifest_bytes
            summary[split] = dict(got, excluded=s["excluded"], fileSha256=sha256(data),
                                  manifestSha256=sha256(manifest_bytes))
        report.update(exportId=r["exportId"], manifestDigest=r["manifestDigest"],
                      sourceBindingDigest=r["sourceBindingDigest"], profileDigest=r["profileDigest"],
                      qualification=pkg["qualification"], splits=summary, verdict="ADAPTED", exitCode=0)
        return report, outputs
    except Rejected as e:
        report.update(codes=[e.code], verdict="REJECTED", exitCode=1)
        return report, {}


def write_outputs(out_dir, report, outputs):
    """Creates out_dir exclusively and writes every file exclusively. Returns an environment code or None."""
    try:
        os.mkdir(out_dir, 0o700)
    except FileExistsError:
        return "OUTPUT_EXISTS"
    except OSError:
        return "OUTPUT_UNWRITABLE"
    try:
        for name, data in sorted(outputs.items()):
            with open(os.path.join(out_dir, name), "xb") as f:
                f.write(data)
        with open(os.path.join(out_dir, "adapter-report.json"), "x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    except OSError:
        return "OUTPUT_UNWRITABLE"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "export to receiver adapter").split("\n\n")[0])
    ap.add_argument("--package", required=True)
    ap.add_argument("--package-sha256", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    if not is_digest(args.package_sha256):
        print("ENVIRONMENT_ERROR exit 2 USAGE")
        return 2
    if os.path.lexists(args.out_dir):
        print("ENVIRONMENT_ERROR exit 2 OUTPUT_EXISTS")
        return 2
    try:
        with open(args.package, "rb") as f:
            pkg_bytes = f.read()
    except OSError:
        print("ENVIRONMENT_ERROR exit 2 PACKAGE_UNREADABLE")
        return 2
    try:
        report, outputs = adapt(pkg_bytes, args.package_sha256)
    except Exception:  # noqa: BLE001 - nothing unknown reaches the report
        report, outputs = {"version": REPORT_VERSION, "verdict": "ENVIRONMENT_ERROR", "exitCode": 2,
                           "codes": ["INTERNAL"], "trainingReady": False, "trainingJobPolicy": "NOT_AUTHORIZED",
                           "receiverAcceptance": "NOT_RUN"}, {}
    problem = write_outputs(args.out_dir, report, outputs)
    if problem:
        print("ENVIRONMENT_ERROR exit 2", problem)
        return 2
    print(report["verdict"], "exit", report["exitCode"], *report["codes"])
    return report["exitCode"]


if __name__ == "__main__":
    sys.exit(main())
