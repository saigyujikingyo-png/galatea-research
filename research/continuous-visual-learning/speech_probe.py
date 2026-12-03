"""Finite actual-Qwen speech probe with a PCM-discard sink, never a player.

The controller launches this only after resource/voice/model pins are admitted.
The ready/start files are per-test process coordination, not production state.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

CASES = (
    {"text": "窗边的光线慢慢变亮，我先看看房间。", "lang": "zh", "seed": 101},
    {"text": "The book is beside the cup, and the room is quiet.", "lang": "en", "seed": 102},
    {"text": "窓の外を少し見てから、ゆっくり話します。", "lang": "ja", "seed": 103},
    {"text": "这是一个合成取消用例，收到取消后结束当前这段声音。", "lang": "zh",
     "seed": 104, "cancel_after": .6},
)


def run_utterance(speaker, case, *, deadline, clock=time.perf_counter):
    chunks, samples, samples_after_cancel = [], 0, 0
    cancel_observed_at = None

    def cancelled():
        nonlocal cancel_observed_at
        current = clock()
        requested = current >= cancel_at
        if requested and cancel_observed_at is None:
            cancel_observed_at = current
        return requested

    def sink(pcm, k0, k1):
        nonlocal samples, samples_after_cancel
        received = clock()
        if pcm.dtype != np.float32 or pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("expected finite mono float32 PCM")
        n = len(pcm)
        samples += n
        samples_after_cancel += n if received >= cancel_at else 0
        chunks.append({"at": received, "samples": n, "k0": k0, "k1": k1})
        # Deliberately retain no PCM and never open an output device.

    started = clock()  # Immediately before say, including its preparation work.
    case_cancel_at = started+case.get("cancel_after", float("inf"))
    cancel_at = min(deadline, case_cancel_at)
    cancel_limit_kind = "window" if deadline <= case_cancel_at else "cancel"
    result = speaker.say(case["text"], case["lang"], sink,
                         cancelled=cancelled, seed=case["seed"])
    ended = clock()
    internal_call = result["t"]["call"]
    reason = result["reason"]
    # Cap results never enter normal latency statistics. A window-limited row
    # is separate even if EOS races the deadline. Designated cancel trials stay
    # in their own cohort when they finish early; their actual reason is kept.
    if reason == "cap":
        group = "cap"
    elif ended >= deadline or (cancel_observed_at is not None and cancel_limit_kind == "window"):
        group = "window"
    elif "cancel_after" in case:
        group = "cancel"
    elif reason in ("eos", "silence"):
        group = "normal"
    else:
        group = "other"
    return {"lang": case["lang"], "seed": case["seed"],
            "requested_cancel_after": case.get("cancel_after"),
            "completion_group": group, "cancel_limit_kind": cancel_limit_kind,
            "cancel_observed_at": cancel_observed_at, "window_overrun": ended >= deadline,
            "reason": reason, "frames": result["frames"],
            "samples": samples, "samples_after_cancel": samples_after_cancel,
            "entry_at": started, "speaker_internal_call_at": internal_call,
            "first_pcm_seconds": None if not chunks else chunks[0]["at"]-started,
            "speaker_internal_first_pcm_seconds": None if not chunks else chunks[0]["at"]-internal_call,
            "chunk_gaps_seconds": [b["at"]-a["at"] for a, b in zip(chunks, chunks[1:])],
            "end_seconds": ended-started,
            "cancel_return_seconds": None if ended < cancel_at else ended-cancel_at,
            "sink_packets": chunks, "speaker_packets": result["packets"],
            "returned_sample_count_matches": samples == result["samples"]}


def summarize_utterances(rows):
    groups = {}
    for name in ("normal", "cancel", "window", "cap", "other"):
        selected = [(i, row) for i, row in enumerate(rows) if row["completion_group"] == name]
        first = [row["first_pcm_seconds"] for _, row in selected if row["first_pcm_seconds"] is not None]
        internal = [row["speaker_internal_first_pcm_seconds"] for _, row in selected
                    if row["speaker_internal_first_pcm_seconds"] is not None]
        gaps = [gap for _, row in selected for gap in row["chunk_gaps_seconds"]]
        reasons = {}
        for _, row in selected:
            reasons[row["reason"]] = reasons.get(row["reason"], 0)+1
        groups[name] = {
            "utterances": len(selected),
            "row_indices": [row.get("index", i) for i, row in selected],
            "first_pcm_count": len(first),
            "speaker_internal_first_pcm_count": len(internal),
            "gap_count": len(gaps),
            "first_pcm_p95": None if not first else float(np.percentile(first, 95)),
            "speaker_internal_first_pcm_p95": None if not internal else float(np.percentile(internal, 95)),
            "gap_p95": None if not gaps else float(np.percentile(gaps, 95)),
            "reasons": reasons,
            "cancel_observed_count": sum(row["cancel_observed_at"] is not None for _, row in selected),
            "window_overrun_count": sum(row["window_overrun"] for _, row in selected),
        }
    return groups


def wait_start(path, *, timeout=180.):
    deadline = time.perf_counter()+timeout
    while not path.exists():
        if time.perf_counter() >= deadline:
            raise TimeoutError("controller did not provide the admitted start window")
        time.sleep(.05)
    schedule = json.loads(path.read_text(encoding="utf-8"))
    start, stop = schedule["start_monotonic"], schedule["stop_monotonic"]
    if not start < stop or time.perf_counter() >= stop:
        raise ValueError("invalid or expired test window")
    while True:
        remaining = start-time.perf_counter()
        if remaining <= 0:
            break
        time.sleep(min(.05, remaining))
    return start, stop


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def run(config_path, output, start_file):
    from experiment import edge_device
    edge_device()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source = Path(config["voice_source"])/"tts_stream.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != config["voice_source_sha256"] or config["packet"] != [2, 8] or config["auto"] is not True:
        raise ValueError("voice source or agreed current packet profile differs")
    if config["pool_left"] is not None:
        raise ValueError("this layer explicitly excludes playback-pool feedback")
    output.mkdir(exist_ok=False)
    spec = importlib.util.spec_from_file_location("admitted_tts_stream", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import torch
    torch.cuda.reset_peak_memory_stats()
    constructor_start = time.perf_counter()
    speaker = module.Speaker(config["model_dir"], config["assets_dir"], packet=(2, 8),
                             auto=True, pool_left=None, log=lambda *args: None)
    constructor_seconds = time.perf_counter()-constructor_start
    write_json(output/"ready.json", {"constructor_seconds": constructor_seconds,
                                    "warm_and_graph_capture_executed": True,
                                    "source_sha256": digest, "device": torch.cuda.get_device_name(0)})
    start, stop = wait_start(start_file)
    rows, i = [], 0
    with (output/"utterances.jsonl").open("x", encoding="utf-8") as stream:
        while time.perf_counter() < stop:
            row = run_utterance(speaker, CASES[i % len(CASES)], deadline=stop)
            row["index"] = i
            stream.write(json.dumps(row)+"\n")
            stream.flush()
            rows.append(row)
            i += 1
    torch.cuda.synchronize()
    result = {"scope": "actual neural synthesis with discarded PCM; no queues, shaper, playback or microphone",
              "source_sha256": digest, "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
              "constructor_seconds": constructor_seconds, "start_monotonic": start,
              "stop_monotonic": stop, "actual_end_monotonic": time.perf_counter(),
              "utterances": len(rows), "groups": summarize_utterances(rows),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "cancel_reasons": [r["reason"] for r in rows if r["requested_cancel_after"] is not None],
              "all_sample_counts_match": all(r["returned_sample_count_matches"] for r in rows),
              "original_pcm_saved": False, "speaker_opened": False}
    write_json(output/"result.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", dest="config_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-file", type=Path, required=True)
    run(**vars(parser.parse_args()))
