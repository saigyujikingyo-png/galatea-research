#!/usr/bin/env python3
"""Local tests for export_to_receiver.py (stdlib only, CPU, synthetic data), 2026-11-02.

A builder writes synthetic packages in the /0.2 export shape: rows of different lengths right-padded to their batch
width, optional multi-chunk label arrays, excluded rows and ciphertext-style artifact refs. The tests check the
adapter's output against independently computed unpadded digests and that every rule refuses with its fixed code.
Optional arguments: the pinned Root package and its sha256 (a real-tokenizer synthetic handoff, read only), and the
path of receiver_preflight.py (PR #78) to check the adapter's output with its static checks.
usage: test_export_to_receiver.py [--package PATH --package-sha256 HEX] [--preflight PATH]
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export_to_receiver as A  # noqa: E402

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--package")
ap.add_argument("--package-sha256")
ap.add_argument("--preflight")
OPTS, rest = ap.parse_known_args()
sys.argv = sys.argv[:1] + rest
MARKER = "SYNTHETIC_PRIVATE_ASSET_ROOT_MARKER"


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode("utf-8")).hexdigest()


def cref(kind, plaintext, n, partition="train"):
    """A ciphertext-style ref: digest and bytes bind an encrypted object, not the plaintext."""
    return {"bytes": len(plaintext.encode("utf-8")) + 28, "digest": sha("cipher:" + kind + ":" + plaintext),
            "id": f"{kind}-{n}", "kind": kind, "partition": partition}


def build(rows=None, *, chunk=2048, excluded=(), row_hook=None, manifest_hook=None, after_manifest=None,
          package_hook=None):
    """rows: [(split, prompt_tokens, answer_tokens)]; excluded: [(split, full_tokens)]. Returns (bytes, expected)."""
    rows = rows or [("train", 5, 3), ("train", 9, 4), ("train", 20, 7), ("dev", 6, 2), ("dev", 12, 5)]
    artifacts, n, expected = [], [0], {"train": [], "dev": []}

    def add(kind, text, partition="train"):
        n[0] += 1
        ref = cref(kind, text, n[0], partition)
        artifacts.append({"ref": ref, "plaintextUtf8": text})
        return ref
    batch_refs, totals = [], {s: {"rows": 0, "fullTokens": 0, "lossTokens": 0, "paddingTokens": 0} for s in ("train", "dev")}
    eligible = {"train": 0, "dev": 0}
    excl = {"train": 0, "dev": 0}
    for index, split in enumerate(("train", "dev")):
        mine = [(i, p, a) for i, (s, p, a) in enumerate(rows) if s == split]
        ex = [f for s, f in excluded if s == split]
        if not mine and not ex:
            continue
        width = max((p + a for _, p, a in mine), default=0)
        lines, out_rows = [], []
        for k, (i, p, a) in enumerate(mine):
            line = A.canonical({"messages": [{"role": "user", "content": f"synthetic question {i}"},
                                             {"role": "assistant", "content": f"synthetic answer {i}"}]})
            f = p + a
            ids = [3] + [1000 + i] * (p - 3) + [EOS_IN_PROMPT, 5] + [2000 + i] * (a - 1) + [11]
            ids = ids[:p] + ids[p:]
            labels = [-100] * p + ids[p:f]
            pad = width - f
            ids_p, labels_p, mask_p = ids + [11] * pad, labels + [-100] * pad, [1] * f + [0] * pad
            if row_hook:
                ids_p, labels_p, mask_p, pad = row_hook(i, ids_p, labels_p, mask_p, pad)
            chunks = [add("corpus-messages-labels", A.canonical({"version": "CorpusMessagesLabelChunk/0.1", "offset": o,
                                                                 "inputIds": ids_p[o:o + chunk],
                                                                 "labels": labels_p[o:o + chunk],
                                                                 "attentionMask": mask_p[o:o + chunk]}), split)
                      for o in range(0, len(ids_p), chunk)]
            lines.append(line)
            out_rows.append({"metadata": {"split": split, "rowKey": f"row-{i}"}, "messagesDigest": sha(line),
                             "promptTokens": p, "answerTokens": a, "fullTokens": f, "paddingTokens": pad,
                             "inputIdsDigest": sha(A.canonical(ids_p)), "labelsDigest": sha(A.canonical(labels_p)),
                             "attentionMaskDigest": sha(A.canonical(mask_p)), "jsonlRef": None, "line": k,
                             "tokenChunks": chunks})
            expected[split].append({"inputIdsDigest": sha(A.canonical(ids[:f])),
                                    "labelsDigest": sha(A.canonical(labels[:f])), "fullTokens": f})
            totals[split]["rows"] += 1
            totals[split]["fullTokens"] += f
            totals[split]["lossTokens"] += a
            totals[split]["paddingTokens"] += pad
        if lines:
            shard = add("corpus-messages-jsonl", "".join(x + "\n" for x in lines), split)
            for r in out_rows:
                r["jsonlRef"] = shard
        ex_rows = [{"metadata": {"split": split, "rowKey": f"long-{j}"}, "fullTokens": f, "reason": "EXCLUDED_TOO_LONG"}
                   for j, f in enumerate(ex)]
        eligible[split] = len(mine) + len(ex)
        excl[split] = len(ex)
        batch_refs.append(add("corpus-messages-batch", A.canonical({"version": "CorpusMessagesExportBatch/0.1",
                                                                    "index": len(batch_refs), "split": split,
                                                                    "rows": out_rows, "excluded": ex_rows}), split))
    binding = {"version": "MessagesLiveSource/0.2", "scopeDigest": sha("scope")}
    profile = {"version": "CorpusMessagesTokenizer/0.1", "assetRoot": MARKER, "eosTokenId": 11, "padTokenId": 11}
    manifest = {"version": "CorpusMessagesExport/0.2", "exportId": "synthetic-test", "sourceBinding": binding,
                "sourceBindingDigest": sha(A.canonical(binding)), "profile": profile,
                "profileDigest": sha(A.canonical(profile)), "workerDigest": sha("worker"),
                "receiverMaxSequenceTokens": 2048, "batches": batch_refs, "eligible": eligible, "excluded": excl,
                "train": totals["train"], "dev": totals["dev"], **A.EVIDENCE}
    if manifest_hook:
        manifest_hook(manifest)
    receipt_fields = {k: manifest[k] for k in ("exportId", "sourceBindingDigest", "profileDigest",
                                               "receiverMaxSequenceTokens", "eligible", "excluded", "train", "dev",
                                               *A.EVIDENCE)}
    if after_manifest:
        after_manifest(manifest)
    text = A.canonical(manifest)
    mref = add("corpus-messages-manifest", text)
    receipt = {"version": "CorpusMessagesExportReceipt/0.2", "manifestRef": mref, "manifestDigest": sha(text),
               **copy.deepcopy(receipt_fields)}
    pkg = {"version": "SyntheticFormalReceiverPackage/0.1", "sourceCommit": "0" * 40, "readerBuildDigest": sha("reader"),
           "qualification": "SYNTHETIC_FIXTURE", "nativeModelCalls": 0, "syntheticFetches": len(rows),
           "receiverAcceptance": "NOT_RUN", "trainingReady": False, "trainingJobPolicy": "NOT_AUTHORIZED",
           "exportReceipt": receipt, "artifacts": artifacts}
    if package_hook:
        package_hook(pkg)
    data = json.dumps(pkg, ensure_ascii=False).encode("utf-8")
    return data, expected


EOS_IN_PROMPT = 11  # the template's own <|im_end|> tokens sit inside real prompts


def adapt(data, pinned=None):
    return A.adapt(data, pinned or sha(data))


class Positive(unittest.TestCase):
    def test_unequal_lengths_with_real_padding(self):
        data, expected = build()
        report, out = adapt(data)
        self.assertEqual((report["verdict"], report["codes"]), ("ADAPTED", []))
        self.assertGreater(report["splits"]["train"]["paddingTokens"], 0)
        for split in ("train", "dev"):
            m = json.loads(out[split + ".manifest.json"])
            self.assertEqual([{k: r[k] for k in ("inputIdsDigest", "labelsDigest", "fullTokens")} for r in m["rows"]],
                             expected[split])
            self.assertEqual(m["file"]["sha256"], sha(out[split + ".jsonl"]))
            self.assertEqual(m["totals"]["rows"], len(expected[split]))

    def test_multi_chunk_rebuild_gives_the_same_digests(self):
        one, _ = build()
        many, _ = build(chunk=4)
        a = {k: json.loads(v) for k, v in adapt(one)[1].items() if k.endswith(".json")}
        b = {k: json.loads(v) for k, v in adapt(many)[1].items() if k.endswith(".json")}
        strip = lambda m: [{k: r[k] for k in A.ROW_KEYS & set(r) | {"inputIdsDigest", "labelsDigest"}} for r in m["rows"]]  # noqa: E731
        self.assertEqual(strip(a["train.manifest.json"]), strip(b["train.manifest.json"]))

    def test_excluded_rows_are_counted_not_exported(self):
        data, _ = build(excluded=[("train", 2100)])
        report, out = adapt(data)
        self.assertEqual(report["verdict"], "ADAPTED")
        self.assertEqual(report["splits"]["train"]["excluded"], 1)
        self.assertEqual(json.loads(out["train.manifest.json"])["file"]["rows"], 3)

    def test_no_host_path_or_text_in_outputs(self):
        data, _ = build()
        report, out = adapt(data)
        blob = json.dumps(report) + "".join(v.decode("utf-8") for k, v in out.items() if k.endswith(".json"))
        self.assertNotIn(MARKER, blob)
        self.assertNotIn("synthetic question", blob)

    def test_ciphertext_ref_digest_is_not_a_plaintext_check(self):
        data, _ = build()
        pkg = json.loads(data)
        self.assertTrue(all(a["ref"]["digest"] != sha(a["plaintextUtf8"]) for a in pkg["artifacts"]))
        self.assertEqual(adapt(data)[0]["verdict"], "ADAPTED")


class Negative(unittest.TestCase):
    def assert_rejected(self, data, code, pinned=None):
        report, out = adapt(data, pinned)
        self.assertEqual((report["verdict"], report["codes"], out), ("REJECTED", [code], {}))

    def test_package_digest_and_authority(self):
        data, _ = build()
        self.assert_rejected(data, "PACKAGE_SHA256_MISMATCH", pinned="0" * 64)
        self.assert_rejected(build(package_hook=lambda p: p.update(trainingReady=True))[0], "PACKAGE_AUTHORITY")
        self.assert_rejected(build(package_hook=lambda p: p.update(qualification="LIVE"))[0], "PACKAGE_AUTHORITY")
        self.assert_rejected(build(package_hook=lambda p: p.update(extra=1))[0], "PACKAGE_SHAPE")

    def test_receipt_and_manifest_bindings(self):
        def tamper_manifest(p):
            a = next(x for x in p["artifacts"] if x["ref"]["kind"] == "corpus-messages-manifest")
            a["plaintextUtf8"] = a["plaintextUtf8"].replace('"exportId":"synthetic-test"', '"exportId":"synthetic-tesT"')
        self.assert_rejected(build(package_hook=tamper_manifest)[0], "MANIFEST_DIGEST")
        self.assert_rejected(build(after_manifest=lambda m: m["sourceBinding"].update(scopeDigest="0" * 64))[0],
                             "SOURCE_BINDING_DIGEST")
        self.assert_rejected(build(after_manifest=lambda m: m["profile"].update(eosTokenId=12))[0], "PROFILE_DIGEST")
        self.assert_rejected(build(after_manifest=lambda m: m.update(exportId="other"))[0], "MANIFEST_BINDING")
        self.assert_rejected(build(package_hook=lambda p: p["exportReceipt"].update(trainingReady=True))[0],
                             "RECEIPT_EVIDENCE")

    def test_row_and_token_rules(self):
        def tamper_chunk(p):
            a = next(x for x in p["artifacts"] if x["ref"]["kind"] == "corpus-messages-labels")
            c = json.loads(a["plaintextUtf8"])
            c["inputIds"][0] += 1
            a["plaintextUtf8"] = A.canonical(c)
        self.assert_rejected(build(package_hook=tamper_chunk)[0], "PADDED_DIGEST")

        def mask_hook(i, ids, labels, mask, pad):
            if i == 0:
                mask = mask[:]
                mask[len(mask) - pad - 1] = 0
            return ids, labels, mask, pad
        self.assert_rejected(build(row_hook=mask_hook)[0], "POSITION_RULE")

        def label_hook(i, ids, labels, mask, pad):
            if i == 1:
                labels = labels[:]
                labels[0] = ids[0]
            return ids, labels, mask, pad
        self.assert_rejected(build(row_hook=label_hook)[0], "LABEL_RULE")

        def eos_hook(i, ids, labels, mask, pad):
            if i == 2:
                f = len(ids) - pad
                ids, labels = ids[:], labels[:]
                ids[f - 1] = labels[f - 1] = 7
            return ids, labels, mask, pad
        self.assert_rejected(build(row_hook=eos_hook)[0], "EOS_RULE")

        def short_pad(i, ids, labels, mask, pad):
            if i == 0 and pad:
                return ids[:-1], labels[:-1], mask[:-1], pad - 1
            return ids, labels, mask, pad
        self.assert_rejected(build(row_hook=short_pad)[0], "BATCH_WIDTH")

    def test_chunk_offsets(self):
        def gap(p):
            for a in p["artifacts"]:
                if a["ref"]["kind"] == "corpus-messages-labels":
                    c = json.loads(a["plaintextUtf8"])
                    if c["offset"] == 4:
                        c["offset"] = 5
                        a["plaintextUtf8"] = A.canonical(c)
                        return
        self.assert_rejected(build(chunk=4, package_hook=gap)[0], "CHUNK_OFFSET")

    def test_shards_and_messages(self):
        def extra_line(p):
            a = next(x for x in p["artifacts"] if x["ref"]["kind"] == "corpus-messages-jsonl")
            a["plaintextUtf8"] += A.canonical({"messages": []}) + "\n"
        self.assert_rejected(build(package_hook=extra_line)[0], "SHARD_COVERAGE")

        def changed_text(p):
            a = next(x for x in p["artifacts"] if x["ref"]["kind"] == "corpus-messages-jsonl")
            a["plaintextUtf8"] = a["plaintextUtf8"].replace("synthetic answer 0", "synthetic answer O")
        self.assert_rejected(build(package_hook=changed_text)[0], "MESSAGES_DIGEST")

    def test_totals_and_eligible(self):
        def more_tokens(m):
            m["train"] = dict(m["train"], fullTokens=m["train"]["fullTokens"] + 1)
        self.assert_rejected(build(manifest_hook=more_tokens)[0], "TOTALS_MISMATCH")
        self.assert_rejected(build(manifest_hook=lambda m: m.update(eligible={"train": 9, "dev": 2}))[0],
                             "ELIGIBLE_MISMATCH")

    def test_artifact_set(self):
        self.assert_rejected(build(package_hook=lambda p: p["artifacts"].append(copy.deepcopy(p["artifacts"][0])))[0],
                             "ARTIFACT_DUPLICATE")

        def drop_chunk(p):
            p["artifacts"] = [a for a in p["artifacts"] if a["ref"]["id"] != "corpus-messages-labels-1"]
        self.assert_rejected(build(package_hook=drop_chunk)[0], "ARTIFACT_MISSING")

        def extra(p):
            p["artifacts"].append({"ref": cref("corpus-messages-labels", "{}", 999), "plaintextUtf8": "{}"})
        self.assert_rejected(build(package_hook=extra)[0], "ARTIFACT_UNUSED")

    def test_batches_and_excluded(self):
        def dev_first(m):
            m["batches"] = m["batches"][::-1]
        self.assert_rejected(build(manifest_hook=dev_first)[0], "BATCH_SHAPE")  # index no longer equals position

        def dev_first_reindexed(p):  # a dev batch listed before a train batch, with consistent indexes
            m_art = next(a for a in p["artifacts"] if a["ref"]["kind"] == "corpus-messages-manifest")
            m = json.loads(m_art["plaintextUtf8"])
            m["batches"] = m["batches"][::-1]
            for k, ref in enumerate(m["batches"]):
                b_art = next(a for a in p["artifacts"] if a["ref"] == ref)
                b = json.loads(b_art["plaintextUtf8"])
                b["index"] = k
                b_art["plaintextUtf8"] = A.canonical(b)
            m_art["plaintextUtf8"] = A.canonical(m)
            p["exportReceipt"]["manifestDigest"] = sha(m_art["plaintextUtf8"])
        self.assert_rejected(build(package_hook=dev_first_reindexed)[0], "BATCH_ORDER")
        self.assert_rejected(build(excluded=[("train", 2048)])[0], "EXCLUDED_SHAPE")

    def test_unknown_row_key(self):
        def extra_key(p):
            for a in p["artifacts"]:
                if a["ref"]["kind"] == "corpus-messages-batch":
                    b = json.loads(a["plaintextUtf8"])
                    b["rows"][0]["extra"] = 1
                    a["plaintextUtf8"] = A.canonical(b)
                    return
        self.assert_rejected(build(package_hook=extra_key)[0], "ROW_SHAPE")


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="receiver-adapter-test-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_cli(self, data, out, pinned=None):
        path = os.path.join(self.tmp, "pkg.json")
        with open(path, "wb") as f:
            f.write(data)
        return subprocess.run([sys.executable, "-I", os.path.join(HERE, "export_to_receiver.py"), "--package", path,
                               "--package-sha256", pinned or sha(data), "--out-dir", out],
                              capture_output=True, text=True)

    def test_existing_out_dir_is_refused(self):
        out = os.path.join(self.tmp, "out")
        os.mkdir(out)
        r = self.run_cli(build()[0], out)
        self.assertEqual(r.returncode, 2)
        self.assertIn("OUTPUT_EXISTS", r.stdout)
        self.assertEqual(os.listdir(out), [])

    def test_rejection_writes_only_the_report(self):
        out = os.path.join(self.tmp, "out")
        r = self.run_cli(build()[0], out, pinned="0" * 64)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(os.listdir(out), ["adapter-report.json"])

    @unittest.skipUnless(OPTS.preflight, "receiver_preflight.py not given")
    def test_output_passes_preflight_static_checks(self):
        out = os.path.join(self.tmp, "out")
        self.assertEqual(self.run_cli(build()[0], out).returncode, 0)
        profile = os.path.join(os.path.dirname(OPTS.preflight), "receiver-profile-S1.json")
        for split in ("train", "dev"):
            r = subprocess.run([sys.executable, "-I", OPTS.preflight, "--profile", profile, "--data",
                                os.path.join(out, split + ".jsonl"), "--manifest",
                                os.path.join(out, split + ".manifest.json"), "--out",
                                os.path.join(self.tmp, split + ".pre.json"), "--split", split, "--static-only"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 4, (split, r.stdout))


class RootPackage(unittest.TestCase):
    @unittest.skipUnless(OPTS.package and OPTS.package_sha256, "Root's pinned package not given")
    def test_root_synthetic_package(self):
        with open(OPTS.package, "rb") as f:
            data = f.read()
        report, out = A.adapt(data, OPTS.package_sha256)
        self.assertEqual((report["verdict"], report["codes"]), ("ADAPTED", []))
        self.assertEqual({s: report["splits"][s]["rows"] for s in ("train", "dev")}, {"train": 9, "dev": 3})


if __name__ == "__main__":
    unittest.main(verbosity=1)
