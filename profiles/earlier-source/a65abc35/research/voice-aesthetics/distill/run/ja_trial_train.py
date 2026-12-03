"""Prepare or run the registered two-by-two Japanese conditioning experiment on one rented GPU."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import unicodedata

ARMS = ("full-auto", "full-ja", "lora-auto", "lora-ja")
QUOTAS = {"ja": 800, "zh": 640, "en": 160}
MASTER = "8c272d5359311d44de653141bd22e94c4d28a3c567d02f06a53326d3b31c3427"
BASE_REV = "fd4b254389122332181a7c3db7f27e918eec64e3"
KNOWN_PANEL = "8b1d69cd74bd50a940135b9d421a70e619a90b6ee10023ebfc2b26a5345beffb"
NEW_PANEL = "204fcfe39f47f6caff9f754db842c32b073524fde53b7d52446503f197e332e6"
PROTECTED = "9df5dec5af432550fbd05d318143e80ba0a2cd005d239777dbc0e67b85dceb49"
ASSETS = "9816eec6b8ae63bc337a32a3650dbb517d5a2e5f1e63b503045b36ffcd32b0b9"
ORIGINAL_TRAIN = "23cea3dc0b52e5340a84a0f22f1804d9295473abdf2a599cff9c8d2edb75adda"
ORIGINAL_DEV = "0c5ff853088a0246f38bd6db775f8330e44cc0cb4f26fe5768790c11816afd15"
REGISTERED_REFERENCE = "@registered-d1-master@"
HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent / "student"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def key(text):
    return "".join(unicodedata.normalize("NFKC", text).split()).casefold()


def signed(path, expected):
    need(sha(path) == expected, "identity mismatch: " + path.name)


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def select(train, excluded_ids, excluded_text, quotas):
    pools = collections.defaultdict(list)
    seen_jobs = {}
    for row in train:
        lang, jid, rid = row["lang"], row["job_id"], row["row_id"]
        need(row["split"] == "train", "unexpected source split")
        # The original pack can repeat an identical Japanese example to rebalance its audio hours.
        if jid in seen_jobs:
            need(row == seen_jobs[jid], "same source job carries conflicting examples")
            continue
        seen_jobs[jid] = row
        if rid in excluded_ids or key(row["text"]) in excluded_text:
            continue
        bucket = "zh" if lang == "zh-en" else lang
        if bucket in quotas:
            order = hashlib.sha256(("ja-trial/17/" + jid).encode()).digest()
            pools[bucket].append((order, row))
    result, chosen_ids, chosen_text = [], set(), set()
    for lang, count in quotas.items():
        selected = 0
        for _, row in sorted(pools[lang], key=lambda item: item[0]):
            rid, text = row["row_id"], key(row["text"])
            if rid in chosen_ids or text in chosen_text:
                continue
            chosen_ids.add(rid)
            chosen_text.add(text)
            result.append(row)
            selected += 1
            if selected == count:
                break
        need(selected == count, "insufficient disjoint approved rows for " + lang)
    random.Random(17).shuffle(result)
    return result


def prepare(a):
    need(a.train_sha == ORIGINAL_TRAIN and a.dev_sha == ORIGINAL_DEV, "use the signed mixed SFT-2 sources")
    for p, h in ((a.train, a.train_sha), (a.dev, a.dev_sha), (a.panel, KNOWN_PANEL), (a.holdout, NEW_PANEL), (a.protected, PROTECTED), (a.master, MASTER)):
        signed(p, h)
    panel = json.loads(a.panel.read_bytes())["items"]
    need(len(panel) == 39 and len({v["id"] for v in panel}) == 39, "wrong diagnostic panel")
    dev = list(rows(a.dev))
    need(dev and all(x["split"] == "dev" for x in dev), "expected original packed development rows")
    excluded = {r["row_id"] for r in dev} | {v["id"] for v in panel}
    phrases = {key(r["text"]) for r in [*dev, *panel]}
    protected = list(rows(a.protected))
    excluded.update(item["id"] for item in protected)
    phrases.update(key(item["text"]) for item in protected)
    fresh = json.loads(a.holdout.read_bytes())["items"]
    fresh_ids = {item["id"] for item in fresh}
    fresh_phrases = {key(item["text"]) for item in fresh}
    need(len(fresh) == len(fresh_ids) == len(fresh_phrases) == 36, "invalid held-out rows")
    need(not (fresh_ids & excluded or fresh_phrases & phrases), "holdout overlaps known dev or diagnostic panel")

    def audited_train():
        for row in rows(a.train):
            need(row["row_id"] not in fresh_ids and key(row["text"]) not in fresh_phrases,
                 "held-out text or identity in original training source")
            yield row

    selected = select(audited_train(), excluded, phrases, QUOTAS)
    a.out.mkdir(parents=True, exist_ok=False)
    proof = a.out / "holdout-proof.json"
    write(proof, {"panel_sha256": NEW_PANEL, "count": 36, "known_panel_sha256": KNOWN_PANEL,
                  "original_train_sha256": a.train_sha, "original_dev_sha256": a.dev_sha, "protected_sha256": PROTECTED,
                  "overlapping_ids": 0, "overlapping_normalized_texts": 0})
    samples = a.out / "train.jsonl"
    localized = collections.Counter()
    with samples.open("x", encoding="utf-8", newline="\n") as out:
        for original in selected:
            codes = original.get("audio_codes")
            need(codes and all(isinstance(v, list) and len(v) == 16 and all(type(i) is int and 0 <= i < 2048 for i in v)
                               for v in codes), "bad registered 16-code target")
            # Only the 24 kHz project-owned D1 master is opened by the trainer. Targets use saved codec IDs.
            row = {k: original[k] for k in ("text", "audio_codes", "style", "job_id", "row_id", "lang")}
            row["audio"] = "codec:" + row["job_id"]
            row["ref_audio"] = REGISTERED_REFERENCE
            localized[row["lang"]] += 1
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    write(a.out / "plan.json", {"schema":"galatea.voice.ja-trial.v1", "arms":list(ARMS), "base_revision":BASE_REV,
          "source_train_sha256":a.train_sha, "source_dev_sha256":a.dev_sha, "known_panel_sha256":KNOWN_PANEL,
          "heldout_panel_sha256":NEW_PANEL, "holdout_proof_sha256":sha(proof),
          "master_sha256":MASTER, "speaker":"galatea_vd_d1", "train_sha256":sha(samples), "quotas":QUOTAS,
          "real_languages":dict(localized), "examples":len(selected), "batch_size":8, "accumulate":4,
          "epochs":4, "updates_per_arm":200, "seed":17, "lr":2e-5, "style_lr":1e-4})
    print("PLAN", sha(a.out / "plan.json"), flush=True)


def validate_manifest(path, expected, train, master, base, assets):
    signed(path, expected)
    plan = json.loads(path.read_bytes())
    need(plan["schema"] == "galatea.voice.ja-trial.v1" and plan["arms"] == list(ARMS) and plan["quotas"] == QUOTAS
         and plan["examples"] == 1600 and plan["epochs"] == 4 and plan["updates_per_arm"] == 200 and plan["base_revision"] == BASE_REV,
         "different trial")
    need(plan.get("known_panel_sha256") == KNOWN_PANEL and plan.get("heldout_panel_sha256") == NEW_PANEL
         and plan.get("source_train_sha256") == ORIGINAL_TRAIN and plan.get("source_dev_sha256") == ORIGINAL_DEV,
         "panel identity differs")
    signed(train, plan["train_sha256"])
    signed(master, MASTER)
    info = json.loads(assets.read_bytes())
    need(info["base"]["revision"] == BASE_REV and info["master_sha256"] == MASTER, "different base/D1")
    from ja_language_render import check_assets
    check_assets(info, "base", base, master)
    counts = collections.Counter()
    ids, phrases = set(), set()
    for row in rows(train):
        need(row["ref_audio"] == REGISTERED_REFERENCE, "unregistered speaker reference")
        ids.add(row["row_id"])
        phrases.add(key(row["text"]))
        counts[row["lang"]] += 1
    need(len(ids) == len(phrases) == plan["examples"] and dict(counts) == plan["real_languages"]
         and counts["ja"] == QUOTAS["ja"] and counts["en"] == QUOTAS["en"]
         and counts["zh"]+counts["zh-en"] == QUOTAS["zh"], "wrong selected language rows")
    return plan


def execute(cmd, env, log_path, deadline):
    left = deadline - time.monotonic()
    need(left > 0, "training wall allowance exhausted")
    with log_path.open("xb") as log:
        job = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = job.wait(timeout=left)
        except BaseException:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGTERM)
                try:
                    job.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(job.pid, signal.SIGKILL)
                    job.wait()
            raise
    need(code == 0, f"{log_path.stem} exited {code}")


def verify_endpoint(directory, arm, record, code_sha):
    """Reopen the actual style, speaker row and LoRA factors of the deployable checkpoint."""
    sys.path.insert(0, str(STUDENT))
    from safetensors import safe_open
    from style_adapter import load_style_adapter, tensor_sha256, verify_checkpoint
    from style_infer import verify_speaker_row

    _, sidecar = load_style_adapter(str(directory), map_location="cpu")
    need(sidecar["checkpoint"]["model_sha256"] == record["model_sha256"]
         and sidecar["weights_sha256"] == record["style_adapter_sha256"]
         and sidecar["g6_code_commit"] == code_sha and sidecar["speaker_row"]["index"] == 3000,
         "trained checkpoint and style sidecar differ")
    verify_checkpoint(str(directory), sidecar)
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as weights:
        speaker = weights.get_slice("talker.model.codec_embedding.weight")[3000]
    verify_speaker_row(speaker, sidecar)
    row_sha = tensor_sha256(speaker)
    need(row_sha == record["speaker_row_sha256"]["bfloat16"], "D1 checkpoint row differs")
    if arm.startswith("lora-"):
        signed(directory / "ja_lora.safetensors", record["ja_lora_sha256"])
    return {"speaker_row_sha256": row_sha, "sidecar_sha256": sha(directory / "style_adapter.json")}


def fit(a):
    from ja_trial_host import verify
    release = verify(HERE.parents[3], a.release_sha256)
    need(a.code_sha == release["code_commit"], "trainer revision differs from issued release")
    signed(a.assets, ASSETS)
    plan = validate_manifest(a.plan, a.plan_sha, a.train, a.master, a.base, a.assets)
    # Device selection is inherited from the already rented single-GPU process.
    import torch
    need(torch.cuda.device_count() == 1 and "RTX PRO 6000 Blackwell" in torch.cuda.get_device_name()
         and torch.cuda.get_device_capability() == (12, 0) and torch.cuda.get_device_properties(0).total_memory >= 90 * 2**30,
         "one 96 GB RTX PRO 6000 Blackwell required")
    need(math.isfinite(a.max_seconds) and a.max_seconds > 0, "positive bounded job time required")
    a.out.mkdir(parents=True, exist_ok=False)
    need(len(a.code_sha) == 40 and all(ch in "0123456789abcdef" for ch in a.code_sha), "register the issued trainer Git commit")
    start = time.monotonic()
    opened = {}
    try:
        local_train = a.out / "train-local.jsonl"
        with local_train.open("x", encoding="utf-8", newline="\n") as f:
            for row in rows(a.train):
                row["ref_audio"] = str(a.master.resolve())
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
        import torch
        import transformers
        binding = {"plan_sha256": a.plan_sha, "selected_sha256": plan["train_sha256"],
                   "localized_sha256": sha(local_train), "assets_sha256": ASSETS, "code_commit": a.code_sha}
        gate = a.alignment
        if gate is None:
            need(a.alignment_sha is None, "provide both alignment report and digest")
            raw_gate = a.out / "alignment.json"
            execute([sys.executable, "-B", str(STUDENT / "check_alignment_pretrained.py"),
                     "--model_path", str(a.base.resolve()), "--jsonl", str(local_train), "--n", "20",
                     "--device", "cuda:0", "--dtype", "fp32", "--attn_implementation", "sdpa",
                     "--out", str(raw_gate)], env, a.out / "alignment.log", start + a.max_seconds)
            gate = a.out / "alignment-bound.json"
            write(gate, {**json.loads(raw_gate.read_bytes()), "trial_binding": binding,
                         "source_report_sha256": sha(raw_gate)})
        else:
            need(a.alignment_sha is not None, "register the external alignment report digest")
            signed(gate, a.alignment_sha)
        gate_info = json.loads(gate.read_bytes())
        need(gate_info["verdict"] == "pass" and gate_info["exit_code"] == 0
             and gate_info["model_path"] == str(a.base.resolve())
             and gate_info.get("trial_binding") == binding and gate_info.get("dtype") == "fp32"
             and gate_info.get("attn_implementation") == "sdpa"
             and gate_info["summary"]["n_utterances"] == len(gate_info["per_utterance"]) == 20
             and gate_info["versions"]["torch"] == str(torch.__version__)
             and gate_info["versions"]["transformers"] == transformers.__version__,
             "teacher-forcing check differs from this corpus, model or execution")
        for arm in ARMS:
            dest = a.out / arm
            cmd = [sys.executable, "-B", str(STUDENT / "sft_12hz.py"), "--ja-trial", arm,
                   "--init_model_path", str(a.base.resolve()), "--output_model_path", str(dest.resolve()),
                   "--train_jsonl", str(local_train.resolve()), "--base_revision", BASE_REV, "--batch_size", "8", "--lr", "2e-5", "--style_lr", "1e-4",
                   "--num_epochs", str(plan["epochs"]), "--speaker_name", plan["speaker"], "--alignment", "inference",
                   "--attn_implementation", "sdpa", "--alignment_gate_json", str(gate.resolve()),
                   "--code_commit", a.code_sha]
            execute(cmd, env, a.out / (arm + ".log"), start + a.max_seconds)
            receipt = json.loads((dest / "g6_run_receipt.json").read_bytes())
            r = receipt["checkpoints"][-1]
            need(receipt["outcome"] == "completed" and receipt["exit_code"] == 0 and len(receipt["checkpoints"]) == plan["epochs"] and r["epoch"] == plan["epochs"]-1,
                 "incomplete G6 run")
            source = receipt["run"]["ja_trial"]
            need(source["arm"] == arm and source["train_sha256"] == sha(local_train), "trainer consumed another input")
            actual = r["trial_readback"]
            counts = {f"{lang}/{'Japanese' if arm.endswith('-ja') and lang == 'ja' else 'Auto'}": plan["epochs"]*n
                      for lang, n in plan["real_languages"].items()}
            need(actual["actual_examples"] == 6400 and actual["optimizer_steps"] == 200
                 and actual["physical_prefixes"] == counts, "different physical training workload")
            model = dest / r["dir"] / r["model_file"]
            evidence = verify_endpoint(model.parent, arm, r, a.code_sha)
            opened[arm] = {"checkpoint_sha256":r["model_sha256"], "style_sha256":r["style_adapter_sha256"],
                           "receipt_sha256":sha(dest / "g6_run_receipt.json"), "readback":actual,
                           "checkpoint":str(model.parent.resolve()), **evidence}
            write(dest / "arm-result.json", opened[arm])
        need(len({r["speaker_row_sha256"] for r in opened.values()}) == 1, "different D1 checkpoint rows")
        need(len({r["readback"]["order_sha256"] for r in opened.values()}) == 1, "unpaired batch sequence")
        write(a.out / "complete.json", {"plan_sha256":a.plan_sha, "release_sha256":a.release_sha256, "arms":opened, "elapsed_seconds":time.monotonic()-start})
    except BaseException as exc:
        write(a.out / "failure.json", {"plan_sha256":a.plan_sha,"settled_arms":list(opened),"error":str(exc)})
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for action, fields in (("prepare", ("train","dev","panel","holdout","protected","master")),
                           ("fit", ("train","plan","master","base","assets"))):
        p = sub.add_parser(action)
        for field in (*fields, "out"):
            p.add_argument("--" + field, required=True, type=Path)
        for field in (("train","dev") if action == "prepare" else ("plan","code")):
            p.add_argument("--" + field + "-sha", required=True)
        if action == "fit":
            p.add_argument("--release-sha256", required=True)
            p.add_argument("--alignment", type=Path)
            p.add_argument("--alignment-sha")
            p.add_argument("--max-seconds", type=float, required=True)
    a = ap.parse_args()
    (prepare if a.action == "prepare" else fit)(a)


if __name__ == "__main__":
    main()
