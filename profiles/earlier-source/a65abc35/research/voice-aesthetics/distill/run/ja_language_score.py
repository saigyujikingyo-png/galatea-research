"""Offline Japanese Auto/Japanese paired comparison, using the original qc_ja recognizer and lang_gate units.

Run transcribe once with --panel P --assets A --renders R --asr-model LOCAL_DIR --out ASR [--device cuda].
Run score with --panel P --assets A --renders R --asr-dir ASR --terms JA_TERMS --out NEW_JSON.
CLI paths may move together. Send the panel, assets, four render directories, complete ASR directory and terms
to the independent scorer. Only transcribe loads Whisper. Its complete marker is ASR/receipt.json.

For independent recomputation, each ASR job_id is arm/id/wav_sha256. Join on these keys and read the original
qc_ja transcript. Normalize the source as rendered, then apply lang_gate.units("ja", ...) to both sides.
For each sentence i, n_i is the source reading length and e_i is the Levenshtein edit distance. Each arm's
raw and capped rates are sum(e_i)/sum(n_i) and sum(min(e_i,n_i))/sum(n_i) over n_i>0. All zero-length
sources, empty transcripts and cap hits remain in the rows. Subtract Japanese minus Auto within each model,
then subtract the Base difference from the epoch-8 difference. Resample entire four-arm sentences with
replacement for percentile intervals, using the frozen lang_gate settings. Positive differences mean higher
error. A rerun on the same ASR directory reuses verified complete rows and recognizes only missing inputs.
"""
import argparse
import base64
import contextlib
import functools
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import tempfile
import wave
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

# A direct script invocation and the isolated test runner both import the same frozen siblings.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lang_gate as lg

ARMS = ("base-auto", "base-japanese", "epoch8-auto", "epoch8-japanese")
WIRE = "galatea.ja-language-asr.v1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def publish(path, data):
    """Expose the final file atomically and refuse a contradictory previous value."""
    if path.exists():
        require(path.read_bytes() == data, f"Existing result differs: {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="."+path.name+".", delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        temp = Path(f.name)
    try:
        # Exclusive publication also protects independently invoked scoring processes.
        os.link(temp, path)
    except FileExistsError:
        require(path.read_bytes() == data, f"Concurrent result differs: {path.name}")
    finally:
        temp.unlink()


def by_id(rows, key):
    result = {}
    for row in rows:
        ident = row.get(key) if isinstance(row, dict) else None
        require(isinstance(ident, str) and ident and ident not in result, "Missing or duplicate item identity")
        result[ident] = row
    return result


def duration_ok(value, expected):
    return type(value) in (int, float) and math.isfinite(value) and abs(value - expected) <= .001001


def render_controls(headers, by_arm, assets):
    """Check the paired factors with the actual native rows. Speaker identity is model-specific."""
    common_keys = ("device","cuda","attention","dtype","qwen_version","qwen_python_sources_sha256",
                   "sdk_sources","versions","sdk_non_streaming_defaults","codec_decoder")
    first = headers[ARMS[0]]
    runtime = {k:first["runtime"][k] for k in common_keys}
    sampling = first["sampling"]
    config_file = lg.VA/"candidates.json"
    expected_sampling = read(config_file)["sampling"]["qwen_default"]
    require(sampling == {k:v for k,v in expected_sampling.items() if k != "source"}, "Sampling differs from frozen settings")
    speakers, defaults, prefills = {}, {}, {}
    for arm in ARMS:
        h = headers[arm]
        model, condition = arm.split("-")
        language = "Auto" if condition=="auto" else "Japanese"
        require(h["model"]==model and h["language"]==language and h["non_streaming_mode"] is True and
                h["audio_format"]=="WAV mono PCM_16 24000Hz" and h["sampling"]==sampling and
                h["sources"]==first["sources"] and h["candidates_sha256"]==file_sha(config_file) and
                h["frontend_lf"]==lg.textnorm.module_sha256(), "Changed language experiment configuration")
        require(runtime == {k:h["runtime"][k] for k in common_keys}, "Changed SDK, device or software version")
        speaker = h["runtime"]["speaker"]
        if model=="base":
            require(speaker["mode"]=="x_vector_only" and speaker["dimension"]==2048 and
                    speaker["master_sha256"]==assets["master_sha256"], "Wrong Base D1 conditioning")
            speaker_id = speaker["xvector_sha256"]
        else:
            require(speaker["mode"]=="custom_voice" and speaker["name"]=="galatea_vd_d1" and
                    speaker["row"]==3000 and speaker["style"]==[0,0,0,0], "Wrong epoch-8 D1 conditioning")
            speaker_id = speaker["effective_origin_sha256"]
        require(speakers.setdefault(model,speaker)==speaker and
                defaults.setdefault(model,h["runtime"]["generate_defaults"])==h["runtime"]["generate_defaults"],
                "Speaker or model defaults changed between language arms")
        for ident, row in by_arm[arm].items():
            t, sub = row["talker"], row["subtalker"]
            cap, steps = row["cap"], row["talker_steps"]
            require(type(steps) is int and 1<steps<=cap and row["codec_frames"]==row["subtalker_calls"]==steps-1
                    and row["codec_groups"]==16 and row["cap_hit"] is (cap==steps) and
                    row["natural_eos"] is (row["final_codec_id"]==t["eos_token_id"]) and
                    (row["natural_eos"] or row["cap_hit"]), "Inconsistent frame count or termination")
            require({k:t[k] for k in sampling}==sampling and t["max_new_tokens"]==cap and t["min_new_tokens"]==2
                    and sub==dict(do_sample=sampling["subtalker_dosample"],top_k=sampling["subtalker_top_k"],
                                  top_p=sampling["subtalker_top_p"],temperature=sampling["subtalker_temperature"],
                                  max_new_tokens=15), "Effective generation settings do not match")
            for key in ("talker","subtalker"):
                hf = row[key+"_hf"]
                require(hf["num_beams"]==hf["num_return_sequences"]==1 and
                        all(hf.get(k)==v for k,v in row[key].items() if not k.startswith("subtalker_")),
                        "Effective decoder configuration differs")
            require(row["effective_speaker_sha256"]==speaker_id, "Applied voice differs from the render header")
            original = by_arm[model+"-auto"][ident]
            require(all(row[k]==original[k] for k in ("input_ids_sha256","effective_speaker_sha256","talker_hf","subtalker_hf"))
                    and row["cap"]==by_arm["base-auto"][ident]["cap"], "Paired prompt, speaker, sampler or cap changed")
            require(row["codec_language_prefill"] == h["runtime"]["codec_prefills"][language] and
                    prefills.setdefault(language,row["codec_language_prefill"])==row["codec_language_prefill"],
                    "Inconsistent codec language prefix")
    require(len(prefills["Auto"])==3 and len(prefills["Japanese"])==4 and
            prefills["Auto"][0]!=prefills["Japanese"][0] and prefills["Auto"][1:]==[prefills["Japanese"][1],prefills["Japanese"][-1]],
            "Codec Auto/Japanese prefixes do not encode two conditions")
    return {"runtime":runtime,"sampling":sampling,"non_streaming_mode":True,"speakers":speakers,
            "generation_defaults_by_model":defaults,"codec_prefills":prefills}


def read_inputs(panel_path, assets_path, renders):
    panel, assets = read(panel_path), read(assets_path)
    require(panel.get("schema") == "galatea.ja-language-panel.v1", "Unexpected panel schema")
    panel_rows = by_id(panel["items"], "id")
    require(bool(panel_rows), "Empty experiment panel")
    binding = {"panel_sha256":file_sha(panel_path), "assets_sha256":file_sha(assets_path), "renders":{}}
    records = []
    headers, by_arm = {}, {}
    for arm in ARMS:
        folder = Path(renders) / arm
        render_path, items_path = folder / "render.json", folder / "items-ja.jsonl"
        rendered = read(render_path)
        require(rendered.get("schema") == "galatea.ja-language-render.v1" and rendered.get("arm") == arm
                and rendered.get("complete") is True, f"Incomplete or wrong render: {arm}")
        require(all(rendered.get(key) == binding[key] for key in ("panel_sha256","assets_sha256")),
                f"Unexpected panel or assets: {arm}")
        rows = by_id(rendered["rows"], "id")
        headers[arm], by_arm[arm] = rendered, rows
        jobs = by_id(lg.read_jsonl(items_path), "job_id")
        require(list(rows) == list(panel_rows) and jobs.keys() == panel_rows.keys(),
                f"Render coverage/order or ASR input coverage differs: {arm}")
        binding["renders"][arm] = {"render_sha256":file_sha(render_path), "items_sha256":file_sha(items_path)}
        for ident, item in panel_rows.items():
            require("/" not in ident and "\\" not in ident and ident not in (".", ".."), "Invalid panel filename")
            raw, seed = item["text"], item["seed"]
            require(isinstance(raw, str) and type(seed) is int and item.get("lang","ja") == "ja", "Invalid panel item")
            text = lg.textnorm.normalize(raw, "ja")
            row, job = rows[ident], jobs[ident]
            label = f"{arm}/{ident}"
            language = "Auto" if arm.endswith("-auto") else "Japanese"
            require(type(row["seed"]) is int and row["seed"] == seed and row["language"] == language
                    and row["text_sha256"] == sha(raw.encode()) and row["normalized_text_sha256"] == sha(text.encode()),
                    f"Wrong seed, conditioning language or text: {label}")
            rel = f"wav/{ident}.wav"
            tail = PurePosixPath(str(job["path"]).replace("\\","/")).parts[-3:]
            require(row["file"] == rel and tail == (arm,"wav",f"{ident}.wav") and
                    job["lang"] == "ja" and job["text"] == text, f"ASR input does not match this render: {label}")
            wav = folder / rel
            wav_sha = file_sha(wav)
            require(wav_sha == row["wav_sha256"], f"WAV bytes differ: {label}")
            with wave.open(str(wav), "rb") as w:
                sr, samples = w.getframerate(), w.getnframes()
                require((w.getnchannels(),w.getsampwidth(),sr) == (1,2,24000) and w.getcomptype()=="NONE",
                        f"Unexpected renderer WAV format: {label}")
            secs = samples / sr
            require(type(row["samples"]) is int and row["samples"] == samples and row["sample_rate"] == sr
                    and duration_ok(row["seconds"], secs) and duration_ok(job["seconds"], secs), f"Duration differs: {label}")
            require(type(row["cap_hit"]) is bool and type(row["cap"]) is int and row["cap"] > 0
                    and type(row["codec_frames"]) is int and row["codec_frames"] >= 0, f"Invalid cap metadata: {label}")
            records.append({"arm":arm, "id":ident, "seed":seed, "text":text, "wav_sha256":wav_sha,
                            "path":str(wav.resolve()), "job_id":f"{label}/{wav_sha}", "seconds":secs,
                            "cap_hit":row["cap_hit"], "cap":row["cap"], "codec_frames":row["codec_frames"],
                            "talker_steps":row["talker_steps"], "natural_eos":row["natural_eos"]})
    binding["controls"] = render_controls(headers, by_arm, assets)
    return assets, binding, records


def whisper_files(assets):
    files = assets["whisper"]["files"]
    require(isinstance(files, dict) and all(isinstance(k,str) and k and "\\" not in k and
            not PurePosixPath(k).is_absolute() and ".." not in PurePosixPath(k).parts and
            re.fullmatch("[0-9a-f]{64}", str(v)) for k,v in files.items()), "Invalid frozen Whisper file set")
    require({"config.json","preprocessor_config.json"} <= files.keys() and
            ("tokenizer.json" in files or {"merges.txt","vocab.json"} <= files.keys()), "Missing Whisper processor identity")
    require(any(k in files for k in ("model.safetensors","model.safetensors.index.json","pytorch_model.bin",
                                     "pytorch_model.bin.index.json")), "Missing Whisper weight identity")
    return files


def verify_whisper(directory, files):
    directory = Path(directory)
    optional_inputs = ("model.safetensors","pytorch_model.bin","model.safetensors.index.json","pytorch_model.bin.index.json",
                       "generation_config.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt",
                       "normalizer.json","added_tokens.json","special_tokens_map.json","processor_config.json")
    for name in optional_inputs:
        require(not (directory/name).exists() or name in files, f"Whisper could load an unbound file: {name}")
    for name, expected in files.items():
        require(file_sha(directory/name) == expected, f"Local Whisper file differs: {name}")
        if name.endswith(".index.json"):
            require(set(read(directory/name)["weight_map"].values()) <= files.keys(), "Unbound Whisper weight shard")


@contextlib.contextmanager
def writer(out):
    """The OS releases this non-blocking advisory lock on process death."""
    out.mkdir(parents=True, exist_ok=True)
    with (out/"writer.lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def attempt_rows(out, records):
    """Recover complete rows only. Preserve and identify a torn final record in its original attempt."""
    known = {x["job_id"]:x for x in records}
    done, evidence = {}, []
    for folder in sorted(out.glob("attempt-*")):
        plan = folder / "items.jsonl"
        raw = folder / "asr.jsonl"
        if not plan.exists():
            require(not raw.exists(), "ASR bytes without attempt inputs")
            continue
        planned = by_id(lg.read_jsonl(plan), "job_id")
        for key, item in planned.items():
            rec = known.get(key)
            require(rec is not None and item["lang"] == "ja" and item["text"] == rec["text"] and
                    PurePosixPath(str(item["path"]).replace("\\","/")).parts[-3:] ==
                    (rec["arm"],"wav",rec["id"]+".wav"), "Attempt refers to another input")
        data = raw.read_bytes() if raw.exists() else b""
        lines = data.splitlines(keepends=True)
        torn, count = False, 0
        for i, line in enumerate(lines):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if i == len(lines)-1 and not line.endswith((b"\n", b"\r")):
                    torn = True
                    break
                raise ValueError(f"Malformed complete ASR row in {folder.name}")
            key = row.get("job_id")
            require(key in planned and key not in done, "ASR contains an unexpected or duplicate job")
            require(row.get("engine")=="whisper" and row.get("language")=="ja" and isinstance(row.get("transcript"), str)
                    and duration_ok(row.get("seconds"), known[key]["seconds"]), "Wrong ASR engine, language, text or duration")
            done[key] = row
            count += 1
        evidence.append({"attempt":folder.name, "items_sha256":file_sha(plan), "raw_sha256":sha(data),
                         "planned":len(planned), "complete_rows":count, "incomplete_tail":torn})
    return done, evidence


def asr_result(out, records, binding, files, require_published=True):
    plan = read(out/"inputs.json")
    settings = plan["recognition"]
    require(settings["device"] in ("cpu","cuda") and plan=={"schema":WIRE,**binding,"whisper_files":files,
            "recognizer_sha256_lf":lg.sha_lf(lg.qc_ja.__file__),"recognition":settings}, "ASR input identity differs")
    done, attempts = attempt_rows(out, records)
    if len(done) != len(records):
        require(not require_published, "Missing ASR rows")
        return None, done
    body = b"".join(json_bytes(done[x["job_id"]]) for x in records)
    receipt = {"schema":WIRE, "complete":True, **binding, "whisper_files":files, "attempts":attempts, "recognition":settings,
               "recognizer_sha256_lf":lg.sha_lf(lg.qc_ja.__file__), "jobs":len(records), "asr_sha256":sha(body)}
    if require_published:
        require(read(out/"receipt.json") == receipt and (out/"asr.jsonl").read_bytes() == body,
                "Published recognition differs from raw attempts or input identity")
    else:
        publish(out/"asr.jsonl", body)
        publish(out/"receipt.json", json_bytes(receipt))
    return receipt, done


def recognition_settings(device):
    if device == "cuda":
        import torch
        require(torch.cuda.is_available(), "Requested CUDA is unavailable for local Whisper")
    versions = {}
    for package in ("torch","transformers","librosa"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"device":device,"language":"ja","task":"transcribe","force_scores":False,"versions":versions}


def transcribe(panel, assets_path, renders, model, out, device):
    assets, binding, records = read_inputs(panel, assets_path, renders)
    files = whisper_files(assets)
    out = Path(out)
    # Validate the model before opening a fresh ASR directory, but never load it on completed re-entry.
    checked = False
    if not out.exists():
        verify_whisper(model, files)
        checked = True
    with writer(out):
        planned = {"schema":WIRE, **binding, "whisper_files":files, "recognizer_sha256_lf":lg.sha_lf(lg.qc_ja.__file__)}
        if (out/"receipt.json").exists():
            return asr_result(out, records, binding, files)[0]
        if (out/"inputs.json").exists():
            old_plan = read(out/"inputs.json")
            planned["recognition"] = old_plan["recognition"]
            require(planned==old_plan, "ASR directory belongs to another experiment")
        else:
            require(not any(out.glob("attempt-*")) and not (out/"asr.jsonl").exists(), "ASR directory lacks its frozen inputs")
            planned["recognition"] = recognition_settings(device)
            publish(out/"inputs.json", json_bytes(planned))
        receipt, done = asr_result(out, records, binding, files, False)
        if receipt:
            return receipt
        require(planned["recognition"]==recognition_settings(device), "Changed ASR device or software during resume")
        if not checked:
            verify_whisper(model, files)
        folder = out / f"attempt-{max([0]+[int(p.name.split('-')[1]) for p in out.glob('attempt-*')])+1:05d}"
        folder.mkdir()
        pending = [{"job_id":x["job_id"], "path":x["path"], "text":x["text"], "lang":"ja", "seconds":x["seconds"]}
                   for x in records if x["job_id"] not in done]
        publish(folder/"items.jsonl", b"".join(json_bytes(x) for x in pending))
        lg.qc_ja.cmd_asr(SimpleNamespace(items=folder/"items.jsonl", out=folder/"asr.jsonl", asr_model=str(model),
                                         device=device, force_scores=False, terms=None))
        receipt, _ = asr_result(out, records, binding, files, False)
        require(receipt is not None, "Whisper returned before every planned item was recorded")
        return receipt


def recorded_file(distribution, entry, actual):
    recorded = entry.hash
    require(recorded is not None and recorded.mode=="sha256", "Missing dictionary package file hash")
    require(Path(distribution.locate_file(entry)).resolve()==actual.resolve(), "File outside registered package")
    digest = file_sha(actual)
    encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
    require(encoded==recorded.value, f"Installed package bytes differ: {entry.name}")
    return digest


def loaded_dictionary(root, declared, rows):
    root = Path(root).resolve()
    require(Path(declared).resolve()==root and len(rows)==1 and
            Path(rows[0]["filename"]).resolve()==root/"sys.dic", "Tagger loaded an external or additional dictionary")
    return {name:rows[0][name] for name in ("charset","size","version")}


def reading_identity():
    """Use the actual Tagger used by ja_reading.pron and bind its loaded dictionary to the r4 package."""
    try:
        packages = {k:importlib.metadata.distribution(k) for k in ("fugashi","unidic-lite")}
    except importlib.metadata.PackageNotFoundError as exc:
        raise ValueError("Japanese scoring requires the frozen fugashi and unidic-lite packages") from exc
    versions = {k:d.version for k,d in packages.items()}
    require(versions=={"fugashi":"1.5.2","unidic-lite":"1.0.8"}, "Japanese reading package version differs from r4")
    import unidic_lite
    tagger = lg.ja_reading._tagger()
    dictionary = packages["unidic-lite"]
    root = Path(dictionary.locate_file("unidic_lite/dicdir")).resolve()
    current = loaded_dictionary(root, unidic_lite.DICDIR, tagger.dictionary_info)
    entries = {str(f).replace("\\","/"):f for f in dictionary.files or ()}
    hashes = {}
    for name in ("sys.dic","unk.dic","char.bin","matrix.bin","dicrc","mecabrc"):
        relative = "unidic_lite/dicdir/"+name
        require(relative in entries and (root/name).resolve()==root/name, "Unregistered dictionary component")
        hashes[relative] = recorded_file(dictionary, entries[relative], root/name)
    ext = Path(sys.modules[type(tagger).__module__].__file__).resolve()
    fugashi = packages["fugashi"]
    native_files = [f for f in fugashi.files or () if f.name==ext.name and
                    Path(fugashi.locate_file(f)).resolve()==ext and ext.name.endswith((".so",".pyd"))]
    require(len(native_files)==1, "Loaded tagger does not belong to the frozen fugashi package")
    return {"packages":versions, "tagger_extension_sha256":recorded_file(fugashi,native_files[0],ext),
            "loaded_system_dictionary":"unidic_lite/dicdir/sys.dic", "dictionary_info":current,
            "registered_dictionary_files_sha256":hashes}


def score(panel, assets_path, renders, asr_dir, terms_path):
    assets, binding, records = read_inputs(panel, assets_path, renders)
    path = Path(asr_dir)
    receipt, transcripts = asr_result(path, records, binding, whisper_files(assets))
    terms_hash = file_sha(terms_path)
    require(terms_hash == assets["terms_sha256"] == lg.sha_lf(lg.VA/"tools/ja_terms.json"), "Wrong Japanese term table")
    info = reading_identity()
    terms, _ = lg.qc_ja.load_terms(terms_path)
    pron = functools.lru_cache(maxsize=None)(lg.ja_reading.pron)
    items = {}
    rows = []
    for rec in records:
        text = rec["text"]
        if rec["id"] not in items:
            items[rec["id"]] = {"source":lg.units("ja",text,terms,pron), "raw":{}, "capped":{}}
        item = items[rec["id"]]
        n = len(item["source"])
        transcript = transcripts[rec["job_id"]]["transcript"]
        edits = lg.qc_v1.edit_distance(item["source"], lg.units("ja",transcript,terms,pron))
        capped = min(n, edits)
        arm = rec["arm"]
        item["raw"][arm], item["capped"][arm] = edits, capped
        rows.append({name:rec[name] for name in ("id","arm","seed","job_id","cap_hit","cap","codec_frames","talker_steps","natural_eos","wav_sha256")} |
                    {"source_units":n, "raw_edits":edits, "capped_edits":capped, "scorable":n>0,
                     "empty_transcript":not transcript.strip(), "known_whisper_hallucination":bool(lg.qc_ja.hallucinations(transcript,text))})
    scorable = [item for item in items.values() if item["source"]]
    total_units = sum(len(item["source"]) for item in scorable)
    arms = {}
    for arm in ARMS:
        rowset = [r for r in rows if r["arm"] == arm]
        result = {"items":len(rowset), "scorable_items":len(scorable), "source_units":total_units,
                  "cap_hits":sum(r["cap_hit"] for r in rowset), "natural_eos":sum(r["natural_eos"] for r in rowset),
                  "eos_at_cap":sum(r["cap_hit"] and r["natural_eos"] for r in rowset),
                  "cap_without_eos":sum(r["cap_hit"] and not r["natural_eos"] for r in rowset),
                  "empty_transcripts":sum(r["empty_transcript"] for r in rowset),
                  "known_whisper_hallucinations":sum(r["known_whisper_hallucination"] for r in rowset)}
        for mode in ("raw", "capped"):
            edits = sum(item[mode][arm] for item in scorable)
            result[mode+"_edits"] = edits
            result[mode+"_rate"] = edits / total_units if total_units else None
        arms[arm] = result
    contrasts = {}
    # ARMS order above. Keep all four paired rows together in every bootstrap draw.
    for label, signs in (("base_japanese_minus_auto",(-1,1,0,0)),
                         ("epoch8_japanese_minus_auto",(0,0,-1,1)),
                         ("epoch8_effect_minus_base_effect",(1,-1,-1,1))):
        contrast = {}
        for mode in ("raw","capped"):
            differences = [(sum(s*item[mode][a] for s,a in zip(signs,ARMS)), 0, len(item["source"])) for item in scorable]
            d = sum(v[0] for v in differences)
            contrast[mode] = {"paired_edit_difference":d, "source_units":total_units,
                              "difference":d/total_units if total_units else None,
                              "ci90":list(lg.paired_interval(differences)) if total_units else None}
        contrasts[label] = contrast
    native_sources = {"lang_gate":lg.__file__, "qc_ja":lg.qc_ja.__file__, "qc_v1":lg.qc_v1.__file__,
                      "ja_reading":lg.ja_reading.__file__, "ja_numnorm":lg.ja_numnorm.__file__}
    return {"schema":"galatea.ja-language-score.v1", **binding, "items":len(items), "scorable_items":len(scorable),
            "zero_source_items":len(items)-len(scorable), "source_units":total_units, "arms":arms, "rows":rows,
            "contrasts":contrasts, "bootstrap":{"unit":"paired_sentence","resamples":lg.BOOT_RESAMPLES,"seed":lg.BOOT_SEED,
                                                "level":lg.BOOT_LEVEL,"method":"percentile_linear"},
            "asr_sha256":receipt["asr_sha256"], "asr_receipt_sha256":file_sha(path/"receipt.json"),
            "terms_sha256":terms_hash, "analyzer":info, "textnorm_sha256_lf":lg.textnorm.module_sha256(),
            "scorer_sha256_lf":{k:lg.sha_lf(v) for k,v in native_sources.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = ap.add_subparsers(dest="action",required=True)
    recognize = commands.add_parser("transcribe",help="Use the local Japanese Whisper on unrecorded WAVs only.")
    evaluate = commands.add_parser("score",help="Rebuild raw/capped Japanese reading results from original ASR records.")
    for sub in (recognize, evaluate):
        for name in ("panel","assets","renders","out"):
            sub.add_argument("--"+name, required=True, type=Path)
    recognize.add_argument("--asr-model",required=True,type=Path)
    recognize.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    evaluate.add_argument("--terms",required=True,type=Path)
    evaluate.add_argument("--asr-dir",required=True,type=Path)
    a = ap.parse_args(argv)
    try:
        if a.action == "transcribe":
            r = transcribe(a.panel,a.assets,a.renders,a.asr_model,a.out,a.device)
            print(f"Complete: {r['jobs']} Whisper-ja items; ASR SHA-256 {r['asr_sha256']}")
        else:
            r = score(a.panel,a.assets,a.renders,a.asr_dir,a.terms)
            publish(a.out, json_bytes(r))
            print(f"Scored {r['scorable_items']}/{r['items']} paired sentences; {r['source_units']} source units")
    except (ValueError, KeyError, OSError, TypeError, wave.Error) as e:
        print(f"Refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
