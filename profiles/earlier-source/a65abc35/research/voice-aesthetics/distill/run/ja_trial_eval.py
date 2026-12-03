"""Frozen Japanese checkpoint trial: matched generation, offline masked scoring and listening material."""

import argparse
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import json
import os
import secrets
import shutil
import unicodedata
import wave

import ja_language_render as render_base
import ja_language_score as historical

ARMS = ("full-auto", "full-ja", "lora-auto", "lora-ja")
TIE_ORDER = ("lora-auto", "lora-ja", "full-auto", "full-ja")
HIST39 = "8b1d69cd74bd50a940135b9d421a70e619a90b6ee10023ebfc2b26a5345beffb"
NEW36 = "204fcfe39f47f6caff9f754db842c32b073524fde53b7d52446503f197e332e6"
OLD_RETURN = "cca18f1fbd1304d1dd198a4cc08dac957678a335626b46161d3f4a6720cc3555"
OLD_SCORE = "afadaca3607b20d7df424ebb40deea0b41c3ced017301abb2460af77732c9f24"
BASE = "fd4b254389122332181a7c3db7f27e918eec64e3"
MASTER = "8c272d5359311d44de653141bd22e94c4d28a3c567d02f06a53326d3b31c3427"
sha = historical.file_sha
read = historical.read
need = historical.require


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    historical.publish(path, historical.json_bytes(obj))


def checked(path, expected):
    need(sha(path) == expected, "file digest differs: " + path.name)
    return read(path)


def key(s):
    return "".join(unicodedata.normalize("NFKC", s).split()).casefold()


def freeze(a):
    train = checked(a.train_plan, a.train_sha)
    p, r = checked(a.known, a.known_sha), checked(a.fresh, a.fresh_sha)
    proof = checked(a.proof, a.proof_sha)
    assets = checked(a.assets, a.assets_sha)
    need(train["epochs"] > 0 and type(train["epochs"]) is int, "unknown last training epoch")
    need(
        p["schema"] == r["schema"] == "galatea.ja-language-panel.v1" and train["arms"] == list(ARMS),
        "wrong panel or arms",
    )
    for x in (p, r):
        render_base.prepare_items(x, read(render_base.VA / "candidates.json")["max_new_tokens_policy"])
        need(
            len({key(render_base.textnorm.normalize(i["text"], "ja")) for i in x["items"]}) == len(x["items"]),
            "duplicate normalized source",
        )
    need(
        not {key(render_base.textnorm.normalize(i["text"], "ja")) for i in p["items"]}
        & {key(render_base.textnorm.normalize(i["text"], "ja")) for i in r["items"]}
        and not {i["id"] for i in p["items"]} & {i["id"] for i in r["items"]},
        "known/new overlap",
    )
    need(
        train["known_panel_sha256"] == a.known_sha
        and train["heldout_panel_sha256"] == a.fresh_sha
        and train["holdout_proof_sha256"] == a.proof_sha
        and proof["known_panel_sha256"] == a.known_sha
        and proof["overlapping_ids"] == proof["overlapping_normalized_texts"] == 0
        and proof["count"] == len(r["items"])
        and proof["panel_sha256"] == a.fresh_sha
        and proof["original_train_sha256"] == train["source_train_sha256"]
        and proof["original_dev_sha256"] == train["source_dev_sha256"],
        "new sentence screen refers to different data",
    )
    if not a.cpu_fixture:
        need(
            (a.known_sha, a.fresh_sha, a.old_return_sha, a.old_score_sha) == (HIST39, NEW36, OLD_RETURN, OLD_SCORE)
            and (len(p["items"]), len(r["items"])) == (39, 36)
            and train["base_revision"] == assets["base"]["revision"] == BASE
            and train["master_sha256"] == assets["master_sha256"] == MASTER,
            "wrong frozen trial, baseline or speaker",
        )
    need(
        assets["terms_sha256"] == historical.lg.sha_lf(render_base.VA / "tools/ja_terms.json"),
        "different Japanese terms",
    )
    plan = {
        "schema": "galatea.ja-trial-eval.v1",
        "scope": "cpu_fixture" if a.cpu_fixture else "registered",
        "train_plan_sha256": a.train_sha,
        "train_languages": train["real_languages"],
        "train_examples": train["examples"],
        "updates_per_arm": train["updates_per_arm"],
        "epochs": train["epochs"],
        "known_sha256": a.known_sha,
        "fresh_sha256": a.fresh_sha,
        "proof_sha256": a.proof_sha,
        "assets_sha256": a.assets_sha,
        "known_count": len(p["items"]),
        "fresh_count": len(r["items"]),
        "old_return_sha256": a.old_return_sha,
        "old_score_sha256": a.old_score_sha,
        "terms_sha256": assets["terms_sha256"],
        "candidate_config": sha(render_base.VA / "candidates.json"),
        "languages": ["Japanese", "Auto"] if a.with_auto else ["Japanese"],
        "ties": list(TIE_ORDER),
        "sources": sources(),
    }
    write(a.out, plan)
    return {"plan_sha256": sha(a.out)}


def sources():
    lg = historical.lg
    return {
        p.name: lg.sha_lf(p)
        for p in (
            Path(__file__),
            Path(render_base.__file__),
            Path(historical.__file__),
            Path(lg.__file__),
            Path(lg.qc_ja.__file__),
            Path(lg.qc_v1.__file__),
            Path(lg.ja_reading.__file__),
            Path(lg.ja_numnorm.__file__),
            Path(lg.textnorm.__file__),
        )
    }


def openplan(a):
    p = checked(a.plan, a.plan_sha)
    need(
        p["schema"] == "galatea.ja-trial-eval.v1"
        and p["scope"] in ("registered", "cpu_fixture")
        and p["ties"] == list(TIE_ORDER)
        and p["languages"] in (["Japanese"], ["Japanese", "Auto"])
        and p["sources"] == sources()
        and p["candidate_config"] == sha(render_base.VA / "candidates.json"),
        "different evaluation implementation",
    )
    if p["scope"] == "registered":
        need(
            (p["known_sha256"], p["fresh_sha256"], p["old_return_sha256"], p["old_score_sha256"])
            == (HIST39, NEW36, OLD_RETURN, OLD_SCORE),
            "wrong registered comparison",
        )
    return p


def prepared(a, p):
    data = checked(a.panel, p[a.phase + "_sha256"])
    samp = read(render_base.VA / "candidates.json")
    cases = render_base.prepare_items(data, samp["max_new_tokens_policy"])
    need(len(cases) == p[a.phase + "_count"], "different panel denominator")
    sampling = {k: samp["sampling"]["qwen_default"][k] for k in render_base.SAMPLING}
    return cases, sampling


def fit_record(a, p):
    f = checked(a.fit_dir / "complete.json", a.fit_sha)
    need(f["plan_sha256"] == p["train_plan_sha256"] and set(f["arms"]) == set(ARMS), "different training run")
    orders = set()
    for arm, record in f["arms"].items():
        # Locate the preserved directory after transfer by its registered relative role.
        ck = a.fit_dir / arm
        g = checked(ck / "g6_run_receipt.json", record["receipt_sha256"])
        last = g["checkpoints"][-1]
        tr = record["readback"]
        counts = {
            lang + "/" + ("Japanese" if arm.endswith("-ja") and lang == "ja" else "Auto"): p["epochs"] * n
            for lang, n in p["train_languages"].items()
        }
        epoch_dir = "checkpoint-epoch-" + str(p["epochs"] - 1)
        need(
            g["run"]["ja_trial"]["arm"] == arm
            and g["outcome"] == "completed"
            and g["exit_code"] == 0
            and len(g["checkpoints"]) == p["epochs"]
            and last["epoch"] == p["epochs"] - 1
            and last["dir"] == epoch_dir
            and last["model_file"] == "model.safetensors"
            and last["model_sha256"] == record["checkpoint_sha256"]
            and last["style_adapter_sha256"] == record["style_sha256"]
            and last["trial_readback"] == tr
            and tr["optimizer_steps"] == p["updates_per_arm"]
            and tr["actual_examples"] == p["epochs"] * p["train_examples"]
            and tr["physical_prefixes"] == counts
            and Path(str(record["checkpoint"]).replace(chr(92), "/")).name == epoch_dir,
            "wrong training endpoint " + arm,
        )
        need(bool(last.get("ja_lora_sha256")) == arm.startswith("lora-"), "wrong trained adapter family " + arm)
        orders.add((tr["order_sha256"], g["run"]["ja_trial"]["train_sha256"]))
    need(len(orders) == 1, "training arms consumed different source orders")
    return f


def select_proof(a):
    doc = checked(a.selection, a.selection_sha)
    need(
        doc["phase"] == "known"
        and doc["plan_sha256"] == a.plan_sha
        and doc["fit_sha256"] == a.fit_sha
        and doc["recommended"] is False
        and doc["selected"] in ARMS
        and doc["complete"],
        "wrong registered selection",
    )
    need(
        doc["schema"] == "galatea.ja-trial-decision.v1"
        and doc["selected"] == choose({m: doc["arms"][m + "-japanese"] for m in ARMS})
        and historical.file_sha(a.selection) == a.selection_sha,
        "inconsistent full diagnostic selection",
    )
    return doc["selected"]


def model_ids(a, p):
    return ARMS if a.phase == "known" else (select_proof(a), "base", "epoch8")


def new_assets(a, p, assets, fit):
    arm = a.model
    if arm in ("base", "epoch8"):
        model_dir = a.base if arm == "base" else a.epoch8
        files = render_base.check_assets(assets, arm, model_dir, a.master)
        return model_dir, files, arm
    endpoint = fit["arms"][arm]
    loc = a.fit_dir / arm / ("checkpoint-epoch-" + str(p["epochs"] - 1))
    if arm.startswith("lora-"):
        last = checked(a.fit_dir / arm / "g6_run_receipt.json", endpoint["receipt_sha256"])["checkpoints"][-1]
        need(sha(loc / "ja_lora.safetensors") == last["ja_lora_sha256"], "wrong exported LoRA factors")
    base_config = checked(a.base / "config.json", assets["base"]["files"]["config.json"])
    base_config["tts_model_type"] = "custom_voice"
    base_config["talker_config"]["spk_id"] = {render_base.SPEAKER: 3000}
    base_config["talker_config"]["spk_is_dialect"] = {render_base.SPEAKER: False}
    need(
        read(loc / "config.json") == base_config, "trained CustomVoice configuration diverges from the signed base"
    )
    files = dict(assets["base"]["files"])
    files.update(
        {
            "config.json": sha(loc / "config.json"),
            "model.safetensors": endpoint["checkpoint_sha256"],
            "style_adapter.safetensors": endpoint["style_sha256"],
            "style_adapter.json": sha(loc / "style_adapter.json"),
        }
    )
    side = read(loc / "style_adapter.json")
    need(
        side["checkpoint"]["model_sha256"] == files["model.safetensors"]
        and side["weights_sha256"] == files["style_adapter.safetensors"],
        "style sidecar does not belong to the selected checkpoint",
    )
    render_base.check_assets({"epoch8": {"files": files}}, "epoch8", loc, None)
    return loc, files, "epoch8"


def render(a, p, loader=None):
    import numpy as np
    import soundfile as sf

    need(a.model in model_ids(a, p), "unselected model or historical control scheduled on diagnostic panel")
    scope = p["scope"]
    if loader is None:
        need(scope == "registered", "physical generation needs the registered plan")
        loader = render_base.load_model
    else:
        need(scope == "cpu_fixture", "only synthetic tests use the fixture loader")
    cases, sampling = prepared(a, p)
    assets = checked(a.assets, p["assets_sha256"])
    fit = fit_record(a, p)
    location, files, route = new_assets(a, p, assets, fit)
    allowed = p["languages"] if a.phase == "known" else ["Japanese"]
    need(a.language in allowed, "unregistered inference language")
    label = a.model + "-" + a.language.lower()
    header = {
        "schema": "galatea.ja-trial-render.v1",
        "scope": scope,
        "model": a.model,
        "arm": label,
        "phase": a.phase,
        "language": a.language,
        "plan_sha256": a.plan_sha,
        "fit_sha256": a.fit_sha,
        "panel_sha256": p[a.phase + "_sha256"],
        "selection_sha256": getattr(a, "selection_sha", None),
        "files": files,
        "sampling": sampling,
        "non_streaming_mode": True,
    }
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    folder = out / label
    with render_base.model_lock(out, label):
        if folder.exists():
            v = read(folder / "render.json") if (folder / "render.json").exists() else {}
            need(
                v.get("complete") and all(v[k] == val for k, val in header.items()),
                "incomplete prior render; examine its original identity before any replay",
            )
            read_arm(folder, p, cases, header, a.phase)
            return {"render_sha256": sha(folder / "render.json"), "disposition": "verified_existing"}
        folder.mkdir()
        (folder / "wav").mkdir()
        runtime, generate = loader(route, location, a.master, files)
        if scope == "registered":
            need(runtime["model_size"] == "1b7" and not runtime.get("synthetic"), "wrong actual checkpoint runtime")
        header["runtime"] = runtime
        rows = []
        render_base.save_render(folder, header, rows)
        for item in cases:
            row = {**item, "language": a.language}
            w, trace = generate(
                text=row["normalized_text"],
                language=a.language,
                seed=row["seed"],
                cap=row["cap"],
                sampling=sampling,
            )
            w = np.asarray(w)
            need(w.ndim == 1 and len(w) > 0 and np.isfinite(w).all(), "invalid generated PCM")
            dest = folder / row["file"]
            with dest.open("xb") as out_wav:
                sf.write(out_wav, np.clip(w, -1, 1), render_base.RATE, format="WAV", subtype="PCM_16")
                out_wav.flush()
                os.fsync(out_wav.fileno())
            row.update(
                trace,
                samples=len(w),
                seconds=len(w) / render_base.RATE,
                sample_rate=render_base.RATE,
                wav_sha256=sha(dest),
                clipped_samples=int(np.count_nonzero(np.abs(w) > 1)),
            )
            render_base.check_trace(row, header)
            rows.append(row)
            render_base.save_render(folder, header, rows)
        render_base.write_atomic(folder / "items-ja.jsonl", render_base.manifest(folder, rows))
        render_base.save_render(folder, header, rows, complete=True)
        return {"render_sha256": sha(folder / "render.json"), "items": len(rows)}


def wav_ok(path, row):
    need(sha(path) == row["wav_sha256"], "rendered WAV bytes differ")
    with wave.open(str(path), "rb") as f:
        need(
            (f.getframerate(), f.getsampwidth(), f.getnchannels(), f.getcomptype()) == (24000, 2, 1, "NONE")
            and f.getnframes() == row["samples"] > 0
            and row["seconds"] == f.getnframes() / 24000,
            "wrong WAV duration or format",
        )


def read_arm(folder, p, cases, expected, phase):
    h = read(folder / "render.json")
    by_id = historical.by_id(h["rows"], "id")
    jobs = historical.by_id(historical.lg.read_jsonl(folder / "items-ja.jsonl"), "job_id")
    need(
        h["schema"] == "galatea.ja-trial-render.v1"
        and h["scope"] == p["scope"]
        and h["complete"] is True
        and h["phase"] == phase
        and all(h[k] == v for k, v in expected.items())
        and h["non_streaming_mode"] is True
        and list(by_id) == list(jobs) == [x["id"] for x in cases],
        "render belongs to a different job, condition or panel",
    )
    runtime = h["runtime"]
    kind = h["model"]
    sp = runtime["speaker"]
    prefix = runtime["codec_prefills"]
    need(
        len(prefix["Japanese"]) == 4
        and len(prefix["Auto"]) == 3
        and prefix["Japanese"][0] != prefix["Auto"][0]
        and prefix["Auto"][1:] == [prefix["Japanese"][1], prefix["Japanese"][-1]],
        "wrong physical language controls",
    )
    if p["scope"] == "registered":
        need(
            runtime["model_size"] == "1b7"
            and runtime["dtype"] == "bfloat16"
            and runtime["attention"] == "sdpa"
            and not runtime.get("synthetic")
            and runtime["model_type"] == ("base" if kind == "base" else "custom_voice"),
            "wrong model execution",
        )
    if kind == "base":
        need(sp["mode"] == "x_vector_only" and sp["dimension"] == 2048, "wrong base speaker mode")
    else:
        need(
            sp["mode"] == "custom_voice"
            and sp["name"] == render_base.SPEAKER
            and sp["row"] == 3000
            and sp["style"] == [0, 0, 0, 0],
            "wrong frozen CustomVoice speaker or style",
        )
    need(
        {entry.name for entry in (folder / "wav").iterdir()} == {x["id"] + ".wav" for x in cases},
        "unexpected or missing output WAV",
    )
    records = []
    for x in cases:
        i = x["id"]
        raw = by_id[i]
        job = jobs[i]
        need(
            all(raw[k] == v for k, v in x.items())
            and raw["language"] == h["language"]
            and raw["sample_rate"] == 24000
            and job["text"] == x["normalized_text"]
            and job["lang"] == "ja"
            and historical.duration_ok(job["seconds"], raw["seconds"])
            and Path(str(job["path"]).replace(chr(92), "/")).parts[-3:] == (h["arm"], "wav", i + ".wav"),
            "changed render identity or source",
        )
        render_base.check_trace(raw, h)
        path = folder / x["file"]
        wav_ok(path, raw)
        records.append(
            {
                **raw,
                "arm": h["arm"],
                "text": x["normalized_text"],
                "path": str(path),
                "job_id": h["arm"] + "/" + i + "/" + raw["wav_sha256"],
            }
        )
    return h, records


def coverage(a, p):
    cases, _ = prepared(a, p)
    ids = {r["id"] for r in cases}
    arms = {}
    for m in model_ids(a, p):
        for lang in p["languages"] if a.phase == "known" else ["Japanese"]:
            label = m + "-" + lang.lower()
            folder = a.renders / label
            path = folder / "render.json"
            h = read(path) if path.is_file() else {}
            if h:
                need(
                    h["arm"] == label
                    and h["phase"] == a.phase
                    and h["plan_sha256"] == a.plan_sha
                    and h["fit_sha256"] == a.fit_sha
                    and h["panel_sha256"] == p[a.phase + "_sha256"],
                    "coverage found another trial",
                )
            rows = historical.by_id(h.get("rows", []), "id")
            missing = sorted(ids - rows.keys())
            non_natural = sorted(k for k, r in rows.items() if not r["natural_eos"])
            need(rows.keys() <= ids, "unknown sentence in partial render")
            arms[label] = {
                "render_complete": bool(h.get("complete")),
                "returned": len(rows),
                "expected": len(ids),
                "missing_ids": missing,
                "non_natural_ids": non_natural,
            }
    result = {
        "phase": a.phase,
        "plan_sha256": a.plan_sha,
        "fit_sha256": a.fit_sha,
        "panel_sha256": p[a.phase + "_sha256"],
        "arms": arms,
        "all_present_natural": all(
            x["render_complete"] and not x["missing_ids"] and not x["non_natural_ids"] for x in arms.values()
        ),
        "graded": False,
    }
    write(a.out, result)
    return result


def collect(a, p):
    cases, sampling = prepared(a, p)
    assets = checked(a.assets, p["assets_sha256"])
    fit = fit_record(a, p)
    models = model_ids(a, p)
    langs = p["languages"] if a.phase == "known" else ["Japanese"]
    bind = {
        "plan_sha256": a.plan_sha,
        "fit_sha256": a.fit_sha,
        "panel_sha256": p[a.phase + "_sha256"],
        "phase": a.phase,
        "renders": {},
        "selection_sha256": getattr(a, "selection_sha", None),
    }
    records = []
    first = {}
    common = None
    for m in models:
        for lang in langs:
            label = m + "-" + lang.lower()
            folder = a.renders / label
            want = {
                "model": m,
                "arm": label,
                "language": lang,
                "sampling": sampling,
                "plan_sha256": a.plan_sha,
                "fit_sha256": a.fit_sha,
                "panel_sha256": p[a.phase + "_sha256"],
                "selection_sha256": bind["selection_sha256"],
            }
            h, rows = read_arm(folder, p, cases, want, a.phase)
            files = h["files"]
            if m in ARMS:
                f = fit["arms"][m]
                need(
                    files["model.safetensors"] == f["checkpoint_sha256"]
                    and files["style_adapter.safetensors"] == f["style_sha256"],
                    "trained output was replaced with another arm",
                )
            else:
                need(files == assets[m]["files"], "wrong frozen control weights or tokenizer")
                if m == "base":
                    need(h["runtime"]["speaker"]["master_sha256"] == assets["master_sha256"], "wrong D1 master")
            meta = {
                k: h["runtime"][k]
                for k in (
                    "sdk_sources",
                    "versions",
                    "device",
                    "cuda",
                    "attention",
                    "dtype",
                    "codec_decoder",
                    "qwen_python_sources_sha256",
                    "sdk_non_streaming_defaults",
                )
            }
            if common is None:
                common = meta
            need(meta == common, "new render arms used different implementation, device type or precision")
            for r in rows:
                need(
                    first.setdefault(r["id"], r["input_ids_sha256"]) == r["input_ids_sha256"],
                    "different actual prompt tokens",
                )
            bind["renders"][label] = {
                "render_sha256": sha(folder / "render.json"),
                "items_sha256": sha(folder / "items-ja.jsonl"),
            }
            records.extend(rows)
    return records, bind, assets


def transcribe(a, p):
    records, binding, assets = collect(a, p)
    files = historical.whisper_files(assets)
    root = a.out
    with historical.writer(root):
        template = {
            "schema": historical.WIRE,
            **binding,
            "whisper_files": files,
            "recognizer_sha256_lf": historical.lg.sha_lf(historical.lg.qc_ja.__file__),
        }
        if (root / "receipt.json").exists():
            return historical.asr_result(root, records, binding, files)[0]
        need(
            not (root / "inputs.json").exists() and not list(root.glob("attempt-*")),
            "incomplete ASR run; preserve its original attempt",
        )
        historical.verify_whisper(a.asr_model, files)
        template["recognition"] = historical.recognition_settings(a.device)
        write(root / "inputs.json", template)
        fd = root / "attempt-00001"
        fd.mkdir()
        items = [
            {"job_id": r["job_id"], "path": r["path"], "text": r["text"], "lang": "ja", "seconds": r["seconds"]}
            for r in records
        ]
        historical.publish(fd / "items.jsonl", b"".join(historical.json_bytes(x) for x in items))
        historical.lg.qc_ja.cmd_asr(
            SimpleNamespace(
                items=fd / "items.jsonl",
                out=fd / "asr.jsonl",
                asr_model=str(a.asr_model),
                device=a.device,
                force_scores=False,
                terms=None,
            )
        )
        ret, _ = historical.asr_result(root, records, binding, files, False)
        need(ret is not None, "incomplete original Whisper transcripts")
        return ret


def historical_rows(a, p):
    """Read the original four conditions, WAVs and committed attempts without rendering or transcribing."""
    r = a.history
    ret = checked(r / "RETURN_READY.json", p["old_return_sha256"])
    old = checked(a.old_score, p["old_score_sha256"])
    need(
        ret["schema"] == "galatea.ja-language-return.v1"
        and ret["panel_size"] == p["known_count"]
        and ret["expected_utterances"] == 4 * p["known_count"]
        and set(ret["render_sha256"]) == set(historical.ARMS),
        "wrong original experiment completion",
    )
    assets, bind, rows = historical.read_inputs(a.known, a.assets, r / "renders")
    need(
        bind["panel_sha256"] == p["known_sha256"]
        and bind["assets_sha256"] == p["assets_sha256"]
        and {k: v["render_sha256"] for k, v in bind["renders"].items()} == ret["render_sha256"]
        and sha(r / "asr/receipt.json") == ret["asr_receipt_sha256"] == old["asr_receipt_sha256"],
        "historical identity mismatch",
    )
    evidence, transcripts = historical.asr_result(r / "asr", rows, bind, historical.whisper_files(assets))
    need(
        evidence["asr_sha256"] == old["asr_sha256"] and all(old[k] == v for k, v in bind.items()),
        "wrong original Fable score or ASR",
    )
    oldrows = {x["job_id"]: x for x in old["rows"]}
    out = []
    for x in rows:
        k = x["job_id"]
        score = oldrows[k]
        need(
            score["arm"] == x["arm"]
            and all(score[f] == x[f] for f in ("id", "seed", "wav_sha256", "natural_eos", "cap_hit")),
            "historical score substituted an utterance",
        )
        out.append({**x, "transcript": transcripts[k]["transcript"], "prior_original": score})
    return out


def blind(a, p):
    records, binding, assets = collect(a, p)
    receipt, asr = historical.asr_result(a.asr_dir, records, binding, historical.whisper_files(assets))
    need(sha(a.asr_dir / "receipt.json") == a.asr_sha, "different new recognition return")
    for r in records:
        r["transcript"] = asr[r["job_id"]]["transcript"]
    if a.phase == "known":
        records.extend(historical_rows(a, p))
    names = sorted({r["arm"] for r in records})
    labels = ["voice-%02d" % i for i in range(1, len(names) + 1)]
    secrets.SystemRandom().shuffle(labels)
    codes = dict(zip(names, labels))
    samples = []
    dest = a.out.resolve()
    key_path = a.key.resolve()
    need(
        not key_path.exists() and not key_path.is_relative_to(dest),
        "keep the identity key solely with the coordinator",
    )
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "wav").mkdir()
    raw_binding = {
        "phase": a.phase,
        "plan_sha256": a.plan_sha,
        "fit_sha256": a.fit_sha,
        "selection_sha256": binding["selection_sha256"],
        "panel_sha256": p[a.phase + "_sha256"],
        "asr_receipt_sha256": a.asr_sha,
        "data_sha256": receipt["asr_sha256"],
        "renders": binding["renders"],
    }
    mapping = {
        "schema": "galatea.ja-trial-private-key.v1",
        **raw_binding,
        "labels": codes,
        "original_return_sha256": p["old_return_sha256"] if a.phase == "known" else None,
        "original_score_sha256": p["old_score_sha256"] if a.phase == "known" else None,
    }
    for row in sorted(records, key=lambda r: (codes[r["arm"]], r["id"])):
        alias = codes[row["arm"]]
        rel = "wav/" + alias + "-" + row["id"] + ".wav"
        src = Path(row["path"])
        target = dest / rel
        with src.open("rb") as f, target.open("xb") as o:
            shutil.copyfileobj(f, o)
        need(sha(target) == row["wav_sha256"], "blinded sample bytes changed")
        item = {
            k: row[k]
            for k in ("id", "seed", "text", "transcript", "wav_sha256", "seconds", "natural_eos", "cap_hit")
        }
        samples.append({**item, "label": alias, "file": rel})
    mapping["rows_sha256"] = historical.sha(historical.json_bytes(samples))
    write(key_path, mapping)
    # The judge's package has no model names, prior scores, private return paths or trial outcomes.
    write(
        dest / "manifest.json",
        {
            "schema": "galatea.ja-trial-blind.v1",
            "phase": a.phase,
            "scope": p["scope"],
            "plan_sha256": a.plan_sha,
            "fit_sha256": a.fit_sha,
            "panel_sha256": p[a.phase + "_sha256"],
            "key_sha256": sha(key_path),
            "asr_receipt_sha256": a.asr_sha,
            "terms_sha256": p["terms_sha256"],
            "count": p[a.phase + "_count"],
            "expected_voices": len(names),
            "rows": samples,
        },
    )
    return {
        "blind_manifest_sha256": sha(dest / "manifest.json"),
        "key_sha256": sha(key_path),
        "items": len(samples),
    }


def blind_inputs(a):
    m = checked(a.blind_root / "manifest.json", a.manifest_sha)
    need(m["schema"] == "galatea.ja-trial-blind.v1" and m["plan_sha256"] == a.plan_sha, "wrong judge packet")
    terms_path = a.terms
    need(
        sha(terms_path) == m["terms_sha256"] == historical.lg.sha_lf(render_base.VA / "tools/ja_terms.json"),
        "wrong terms",
    )
    return m


def score(a):
    doc = blind_inputs(a)
    lg = historical.lg
    info = historical.reading_identity()
    terms, _ = lg.qc_ja.load_terms(a.terms)
    pron = lru_cache(None)(lg.ja_reading.pron)
    labels = sorted({r["label"] for r in doc["rows"]})
    need(
        len(labels) == doc["expected_voices"] and labels == ["voice-%02d" % i for i in range(1, len(labels) + 1)],
        "unexpected blind labels",
    )
    reference_panel = checked(a.panel, doc["panel_sha256"])
    registered = {
        i["id"]: (i["normalized_text"], i["seed"])
        for i in render_base.prepare_items(
            reference_panel, read(render_base.VA / "candidates.json")["max_new_tokens_policy"]
        )
    }
    source = {}
    rows = []
    keys = set()
    panel = {}
    for r in doc["rows"]:
        ident, alias = r["id"], r["label"]
        need(
            render_base.ID_RE.fullmatch(ident)
            and (alias, ident) not in keys
            and r["file"] == "wav/" + alias + "-" + ident + ".wav"
            and type(r["natural_eos"]) is bool
            and type(r["cap_hit"]) is bool
            and isinstance(r["transcript"], str)
            and type(r["seed"]) is int,
            "wrong blind member",
        )
        keys.add((alias, ident))
        path = a.blind_root / r["file"]
        need(sha(path) == r["wav_sha256"], "different original wave")
        with wave.open(str(path), "rb") as w:
            need(
                (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) == (24000, 1, 2, "NONE")
                and w.getnframes() > 0
                and historical.duration_ok(w.getnframes() / 24000, r["seconds"]),
                "wrong physical output or duration",
            )
        need(
            panel.setdefault(ident, (r["text"], r["seed"])) == registered.get(ident) == (r["text"], r["seed"]),
            "same item has unequal text or noise seed",
        )
        if ident not in source:
            source[ident] = lg.units("ja", r["text"], terms, pron)
        n = len(source[ident])
        e = lg.qc_v1.edit_distance(source[ident], lg.units("ja", r["transcript"], terms, pron))
        rows.append(
            {k: r[k] for k in ("label", "id", "wav_sha256", "natural_eos", "cap_hit")}
            | {
                "source_units": n,
                "raw_edits": e,
                "capped_edits": min(e, n),
                "empty_transcript": not r["transcript"].strip(),
                "known_whisper_hallucination": bool(lg.qc_ja.hallucinations(r["transcript"], r["text"])),
            }
        )
    need(
        set(panel) == set(registered)
        and len(panel) == doc["count"]
        and keys == {(l, i) for l in labels for i in panel},
        "incomplete panel; preserve original rows",
    )
    result = {
        "schema": "galatea.ja-trial-blind-score.v1",
        "phase": doc["phase"],
        "scope": doc["scope"],
        "manifest_sha256": a.manifest_sha,
        "plan_sha256": a.plan_sha,
        "fit_sha256": doc["fit_sha256"],
        "panel_sha256": doc["panel_sha256"],
        "key_sha256": doc["key_sha256"],
        "analyzer": info,
        "rows": rows,
        "aggregates": {l: summary([r for r in rows if r["label"] == l]) for l in labels},
    }
    write(a.out, result)
    return {"score_sha256": sha(a.out), "items": len(rows), "labels": len(labels)}


def summary(rows):
    valid = [r for r in rows if r["source_units"]]
    den = sum(r["source_units"] for r in valid)
    out = {
        "items": len(rows),
        "scorable_items": len(valid),
        "zero_units": len(rows) - len(valid),
        "source_units": den,
        "natural_eos": sum(r["natural_eos"] for r in rows),
        "cap_hits": sum(r["cap_hit"] for r in rows),
        "empty_transcripts": sum(r["empty_transcript"] for r in rows),
        "known_whisper_hallucinations": sum(r["known_whisper_hallucination"] for r in rows),
    }
    for field in ("raw", "capped"):
        total = sum(r[field + "_edits"] for r in valid)
        out[field + "_edits"] = total
        out[field + "_rate"] = total / den if den else None
    return out


def choose(scores):
    need(
        set(scores) == set(ARMS)
        and len({s["source_units"] for s in scores.values()}) == 1
        and all(s["source_units"] > 0 for s in scores.values()),
        "inconsistent diagnostic denominator",
    )
    return min(ARMS, key=lambda arm: (scores[arm]["raw_edits"], TIE_ORDER.index(arm)))


def difference(rows, reference):
    lg = historical.lg
    refs = {r["id"]: r for r in reference}
    need(set(refs) == {r["id"] for r in rows} and len(refs) == len(reference) == len(rows), "unpaired confirmation")
    out = {}
    for field in ("raw", "capped"):
        matched = []
        for r in sorted(rows, key=lambda item: item["id"]):
            n = r["source_units"]
            ref = refs[r["id"]]
            need(n == ref["source_units"], "unequal reference length")
            if n:
                matched.append((r[field + "_edits"], ref[field + "_edits"], n))
        need(matched, "no Japanese reading units")
        den = sum(x[2] for x in matched)
        delta = sum(x[0] - x[1] for x in matched)
        out[field] = {
            "edits_difference": delta,
            "source_units": den,
            "paired_sentences": len(matched),
            "rate_difference": delta / den,
            "ci90": list(lg.paired_interval(matched)),
        }
    return out


def decision(a, p):
    blind = checked(a.blind_root / "manifest.json", a.manifest_sha)
    keydoc = checked(a.key, a.key_sha)
    judge = checked(a.judge, a.judge_sha)
    for k in ("phase", "plan_sha256", "fit_sha256", "panel_sha256"):
        need(judge[k] == blind[k] == keydoc[k], "judge or key belongs to a different " + k)
    need(
        judge["schema"] == "galatea.ja-trial-blind-score.v1"
        and blind["schema"] == "galatea.ja-trial-blind.v1"
        and keydoc["schema"] == "galatea.ja-trial-private-key.v1"
        and judge["manifest_sha256"] == a.manifest_sha
        and blind["plan_sha256"] == a.plan_sha
        and blind["fit_sha256"] == a.fit_sha
        and blind["phase"] == a.phase
        and judge["key_sha256"] == blind["key_sha256"] == a.key_sha
        and judge["scope"] == blind["scope"] == p["scope"]
        and blind["panel_sha256"] == p[a.phase + "_sha256"],
        "different Fable score, key or selection",
    )
    need(
        keydoc["rows_sha256"] == historical.sha(historical.json_bytes(blind["rows"])),
        "blinded rows differ from the physical export",
    )
    mapping = keydoc["labels"]
    n = p[a.phase + "_count"]
    wanted = [
        m + "-" + l.lower()
        for m in model_ids(a, p)
        for l in (p["languages"] if a.phase == "known" else ["Japanese"])
    ]
    if a.phase == "known":
        wanted.extend(historical.ARMS)
    need(
        set(mapping) == set(wanted) and len(set(mapping.values())) == len(mapping) == len(wanted),
        "wrong registered voices",
    )
    need(
        keydoc["selection_sha256"] == (None if a.phase == "known" else a.selection_sha),
        "different diagnostic decision",
    )
    originals = {(r["label"], r["id"]): r for r in blind["rows"]}
    keyed = {}
    for row in judge["rows"]:
        kk = (row["label"], row["id"])
        source = originals[kk]
        need(
            kk not in keyed
            and all(row[k] == source[k] for k in ("wav_sha256", "natural_eos", "cap_hit"))
            and type(row["source_units"]) is int
            and row["source_units"] >= 0
            and type(row["raw_edits"]) is int
            and row["raw_edits"] >= 0
            and row["capped_edits"] == min(row["source_units"], row["raw_edits"]),
            "inconsistent raw grade",
        )
        keyed[kk] = row
    need(len(originals) == len(keyed) == n * len(mapping), "wrong graded denominator")
    by = {
        m: sorted([v for k, v in keyed.items() if k[0] == code], key=lambda x: x["id"])
        for m, code in mapping.items()
    }
    need(
        all(
            len(v) == n and {x["id"] for x in v} == {x["id"] for x in next(iter(by.values()))} for v in by.values()
        ),
        "missing member or wrong sentence panel",
    )
    summaries = {m: summary(rs) for m, rs in by.items()}
    need(
        judge["aggregates"] == {mapping[k]: v for k, v in summaries.items()}, "summaries do not match Fable's rows"
    )
    result = {
        "schema": "galatea.ja-trial-decision.v1",
        "scope": p["scope"],
        "phase": a.phase,
        "plan_sha256": a.plan_sha,
        "fit_sha256": a.fit_sha,
        "panel_sha256": p[a.phase + "_sha256"],
        "judge_sha256": a.judge_sha,
        "manifest_sha256": a.manifest_sha,
        "key_sha256": a.key_sha,
        "arms": summaries,
        "complete": True,
        "recommended": False,
        "production": "PENDING_EXISTING_LANGUAGE_GATES_AND_USER_VOICE_APPROVAL",
    }
    deciding = [m + "-japanese" for m in model_ids(a, p)]
    complete = all(summaries[m]["natural_eos"] == n and summaries[m]["scorable_items"] == n for m in deciding)
    result["non_natural_ids"] = {m: [r["id"] for r in rs if not r["natural_eos"]] for m, rs in by.items()}
    result["natural_and_scorable"] = complete
    if a.phase == "known":
        old = checked(a.old_score, p["old_score_sha256"])
        need(
            keydoc["original_return_sha256"] == p["old_return_sha256"]
            and keydoc["original_score_sha256"] == p["old_score_sha256"],
            "historical score identity changed",
        )
        for oldrow in old["rows"]:
            r = keyed[(mapping[oldrow["arm"]], oldrow["id"])]
            need(
                all(r[k] == oldrow[k] for k in ("raw_edits", "capped_edits", "source_units", "wav_sha256")),
                "historical original scores did not reproduce",
            )
        result["selected"] = choose({m: summaries[m + "-japanese"] for m in ARMS})
    else:
        selected = select_proof(a)
        rs = by[selected + "-japanese"]
        d = {k: difference(rs, by[k + "-japanese"]) for k in ("base", "epoch8")}
        result.update(
            selected=selected,
            selection_sha256=a.selection_sha,
            contrasts=d,
            bootstrap={
                "resamples": historical.lg.BOOT_RESAMPLES,
                "seed": historical.lg.BOOT_SEED,
                "level": historical.lg.BOOT_LEVEL,
                "unit": "paired_sentence",
            },
        )
        complete = complete and checked(a.selection, a.selection_sha)["natural_and_scorable"]
        result["selection_and_confirmation_natural_and_scorable"] = complete
        result["reading_gate_met"] = (
            complete and d["epoch8"]["raw"]["ci90"][1] < 0 and d["base"]["raw"]["ci90"][1] <= 0.01
        )
        result["recommended"] = result["reading_gate_met"]
    write(a.out, result)
    return {
        "sha256": sha(a.out),
        "phase": a.phase,
        "selected": result["selected"],
        "reading_gate_met": result.get("reading_gate_met"),
    }


def listen(a, p=None):
    if a.historical_only:
        history_sha = OLD_RETURN
        old_sha = OLD_SCORE
        known_sha = HIST39
        if p:
            history_sha = p["old_return_sha256"]
            old_sha = p["old_score_sha256"]
            known_sha = p["known_sha256"]
        need(
            a.return_sha == history_sha and a.old_score_sha == old_sha and sha(a.known) == known_sha,
            "wrong existing routing controls",
        )
        v = {
            "old_return_sha256": history_sha,
            "old_score_sha256": old_sha,
            "known_count": len(read(a.known)["items"]),
            "known_sha256": known_sha,
            "assets_sha256": sha(a.assets),
        }
        rows = [r for r in historical_rows(a, v) if r["arm"] in ("base-japanese", "epoch8-japanese")]
        names = {r["arm"]: r["arm"] for r in rows}
    else:
        m = checked(a.blind_root / "manifest.json", a.manifest_sha)
        k = checked(a.key, a.key_sha)
        need(
            m["key_sha256"] == a.key_sha
            and m["phase"] == "fresh"
            and k["phase"] == "fresh"
            and m["plan_sha256"] == k["plan_sha256"] == a.plan_sha
            and m["fit_sha256"] == k["fit_sha256"],
            "different candidate listening return",
        )
        need(
            p is not None and sha(a.assets) == p["assets_sha256"],
            "candidate listening needs the signed trial plan and assets",
        )
        need(
            k["rows_sha256"] == historical.sha(historical.json_bytes(m["rows"]))
            and m["fit_sha256"] == a.fit_sha
            and k["selection_sha256"] == a.selection_sha
            and m["panel_sha256"] == p["fresh_sha256"],
            "different fresh listening originals",
        )
        names = {v: n for n, v in k["labels"].items()}
        need(
            set(names.values()) == {"base-japanese", "epoch8-japanese", select_proof(a) + "-japanese"},
            "wrong listening arms",
        )
        rows = [{**r, "arm": r["label"], "path": str(a.blind_root / r["file"])} for r in m["rows"]]
    master_sha = read(a.assets)["master_sha256"]
    need(
        sha(a.master) == master_sha and ((p and p["scope"] == "cpu_fixture") or master_sha == MASTER),
        "wrong D1 listening anchor",
    )
    target = a.out.resolve()
    hidden = a.listen_key.resolve()
    need(
        not hidden.is_relative_to(target) and not hidden.exists(),
        "keep the listening key separate from the user's packet",
    )
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(a.master, target / "reference.wav")
    order = sorted(names)
    secrets.SystemRandom().shuffle(order)
    labels = {n: "sample-%02d" % (i + 1) for i, n in enumerate(order)}
    items = []
    for r in sorted(rows, key=lambda x: (x["id"], labels[x["arm"]])):
        role = labels[r["arm"]]
        rel = r["id"] + "-" + role + ".wav"
        need(sha(r["path"]) == r["wav_sha256"] and render_base.ID_RE.fullmatch(r["id"]), "wrong listening file")
        shutil.copyfile(r["path"], target / rel)
        need(sha(target / rel) == r["wav_sha256"], "listening export bytes changed")
        items.append(
            {
                "id": r["id"],
                "text": r["text"],
                "seed": r["seed"],
                "sample": role,
                "file": rel,
                "wav_sha256": r["wav_sha256"],
            }
        )
    write(hidden, {"labels": {labels[n]: names[n] for n in names}, "raw_master_sha256": master_sha})
    write(
        target / "listen.json",
        {
            "status": "PENDING_USER_VOICE_APPROVAL",
            "reference": "reference.wav",
            "reference_sha256": master_sha,
            "key_sha256": sha(hidden),
            "items": items,
            "routing": "NOT_ENABLED",
        },
    )
    return {"listen_sha256": sha(target / "listen.json"), "audio_files": len(items) + 1, "routing": "NOT_ENABLED"}


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    cmds = ap.add_subparsers(dest="action", required=True)

    def paths(p, *keys, required=True):
        for k in keys:
            p.add_argument("--" + k, type=Path, required=required)

    def values(p, *keys, required=True):
        for k in keys:
            p.add_argument("--" + k, required=required)

    q = cmds.add_parser("plan")
    paths(q, "train-plan", "known", "fresh", "proof", "assets", "out")
    values(q, "train-sha", "known-sha", "fresh-sha", "proof-sha", "assets-sha", "old-return-sha", "old-score-sha")
    q.add_argument("--with-auto", action="store_true")
    q.add_argument("--cpu-fixture", action="store_true")
    for name in ("render", "transcribe", "blind", "select", "score", "listen", "coverage"):
        q = cmds.add_parser(name)
        if name != "score":
            paths(q, "plan", required=name != "listen")
        values(q, "plan-sha", required=name != "listen")
        paths(q, "out")
        if name in ("render", "transcribe", "blind", "select", "coverage"):
            q.add_argument("--phase", choices=("known", "fresh"), required=True)
            paths(q, "selection", required=False)
            values(q, "selection-sha", required=False)
            values(q, "fit-sha")
        if name in ("render", "transcribe", "blind"):
            paths(q, "panel", "assets", "fit-dir")
        if name == "render":
            q.add_argument("--model", required=True, choices=(*ARMS, "base", "epoch8"))
            q.add_argument("--language", required=True, choices=("Japanese", "Auto"))
            paths(q, "base", "epoch8", "master", required=False)
        if name in ("transcribe", "blind"):
            paths(q, "renders")
        if name == "transcribe":
            paths(q, "asr-model")
            q.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if name == "blind":
            paths(q, "asr-dir", "key")
            values(q, "asr-sha")
            paths(q, "known", "history", "old-score", required=False)
        if name in ("score", "select"):
            paths(q, "blind-root")
            values(q, "manifest-sha")
        if name == "score":
            paths(q, "terms", "panel")
        if name == "coverage":
            paths(q, "panel", "renders")
        if name == "select":
            paths(q, "key", "judge")
            values(q, "key-sha", "judge-sha")
            paths(q, "old-score", required=False)
        if name == "listen":
            q.add_argument("--historical-only", action="store_true")
            paths(q, "assets", "master", "listen-key")
            paths(q, "known", "history", "old-score", "blind-root", "key", "selection", required=False)
            values(
                q,
                "return-sha",
                "old-score-sha",
                "manifest-sha",
                "key-sha",
                "fit-sha",
                "selection-sha",
                required=False,
            )
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.action == "plan":
        result = freeze(a)
    elif a.action == "score":
        result = score(a)
    elif a.action == "listen":
        result = listen(a, openplan(a) if a.plan else None)
    else:
        p = openplan(a)
        if a.phase == "fresh":
            need(a.selection and a.selection_sha, "the full known-panel decision must precede confirmation")
        result = {
            "render": render,
            "transcribe": transcribe,
            "blind": blind,
            "select": decision,
            "coverage": coverage,
        }[a.action](a, p)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
