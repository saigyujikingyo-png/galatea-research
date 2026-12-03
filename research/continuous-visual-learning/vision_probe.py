"""Finite file-video GPU probe paired with speech_probe in a separate process."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from threading import Thread
import time

import numpy as np
import torch

from encoder import FrozenDino
from experiment import PLAN as LEGACY_PLAN, edge_device, event_at
from experiment_v2 import PLAN as READOUT_PLAN
from latest_frame import LatestFrame, Snapshot
from speech_probe import wait_start, write_json
from temporal import Config, TemporalVision
from temporal_v2 import ARMS as READOUT_ARMS, ReadoutVision


def load_probe_checkpoint(checkpoint, *, feature_version, device):
    """Select the actual exported core and state policy; never guess from tensor keys."""
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if not isinstance(saved, dict) or not isinstance(saved.get("plan"), dict):
        raise ValueError("checkpoint must declare its original training plan")
    plan, arm = saved["plan"], saved.get("arm")
    schema = plan.get("schema")
    if schema == LEGACY_PLAN["schema"]:
        if plan != LEGACY_PLAN or arm not in ("reset", "carry"):
            raise ValueError("legacy checkpoint plan/arm mismatch")
        carry_state = arm == "carry"
    elif schema == READOUT_PLAN["schema"]:
        if plan != READOUT_PLAN or arm not in READOUT_ARMS:
            raise ValueError("readout checkpoint plan/arm mismatch")
        carry_state = True  # The original readout comparison carries state in both arms.
    else:
        raise ValueError("unknown checkpoint schema")
    if not isinstance(saved.get("config"), dict):
        raise ValueError("checkpoint config must be explicit")
    try:
        config = Config(**saved["config"])
    except (TypeError, ValueError) as error:
        raise ValueError("invalid checkpoint config") from error
    if config.feature_version != feature_version:
        raise ValueError("temporal checkpoint and backbone features differ")
    # event_at and this file-video encoder path use these existing feature coordinates.
    if (config.visual_dim, config.geometry_dim, config.auditory_dim, config.body_dim) != (384, 8, 12, 6):
        raise ValueError("checkpoint dimensions differ from the file-video event profile")
    model = (TemporalVision(config) if schema == LEGACY_PLAN["schema"]
             else ReadoutVision(config, arm=arm)).to(device).eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    return model, carry_state


def publish_frames(channel, payloads, *, width, height, epoch, start, stop, rate,
                   clock=time.perf_counter, sleep=time.sleep):
    offered = []
    try:
        seq, next_at = 0, start
        while next_at < stop:
            wait = next_at-clock()
            if wait > 0:
                sleep(wait)
            captured = clock()
            if captured >= stop:
                break
            slot = max(seq, int((captured-start)*rate))
            snapshot = Snapshot("synthetic-file", epoch, slot, captured, "edge-mono",
                                width, height, "rgb8", payloads[slot % len(payloads)])
            if channel.publish(snapshot):
                offered.append(slot)
            seq, next_at = slot+1, start+(slot+1)/rate
        remaining = stop-clock()
        if remaining > 0:
            sleep(remaining)
    finally:
        channel.close()
    return offered


@torch.inference_mode()
def run(model_dir, checkpoint, scene_file, scene_sha256, output, start_file, rate=5.):
    device = edge_device()
    if rate != 5.:
        raise ValueError("paired first protocol fixes the offered rate at 5Hz")
    if hashlib.sha256(scene_file.read_bytes()).hexdigest() != scene_sha256:
        raise ValueError("comparison RGB scene changed")
    with np.load(scene_file, allow_pickle=False) as source:
        images, boxes, geometry = source["rgb"], source["boxes"], source["geometry"]
        visible = source["visible"]
    output.mkdir(exist_ok=False)
    started_loading = time.perf_counter()
    encoder = FrozenDino.local(model_dir, device=str(device), dtype=torch.float32)
    model, carry_state = load_probe_checkpoint(
        checkpoint, feature_version=encoder.feature_version, device=device)
    torch.cuda.reset_peak_memory_stats()
    encoder.encode([images[0]], torch.from_numpy(boxes[:1]))
    torch.cuda.synchronize()
    payloads = [image.tobytes() for image in images]
    h, w, _ = images.shape[1:]
    channel = LatestFrame(max_bytes=h*w*3)
    epoch = "synthetic-file-probe-"+str(time.monotonic_ns())
    write_json(output/"ready.json", {"load_and_encoder_warm_seconds": time.perf_counter()-started_loading,
                                    "feature_version": encoder.feature_version,
                                    "device": torch.cuda.get_device_name(0)})
    start, stop = wait_start(start_file)
    channel.open_epoch("synthetic-file", epoch, "edge-mono", start)
    offered, producer_error = [], []

    def produce():
        try:
            offered.extend(publish_frames(channel, payloads, width=w, height=h, epoch=epoch,
                                          start=start, stop=stop, rate=rate))
        except Exception as error:
            producer_error.append(type(error).__name__)

    producer = Thread(target=produce, name="synthetic-latest-frame", daemon=False)
    producer.start()
    state, last_cursor, previous_capture = None, None, None
    rows = []
    try:
        while time.perf_counter() < stop:
            frame = channel.take_after(last_cursor)
            if frame is None:
                time.sleep(.001)
                continue
            last_cursor = frame.cursor
            index = frame.sample_seq % len(images)
            pixels = np.frombuffer(frame.pixels, np.uint8).reshape(h, w, 3)
            tick = time.perf_counter()
            encoded = encoder.encode([pixels], torch.from_numpy(boxes[index:index+1]))
            known = encoded["region_known"] & torch.as_tensor(visible[index:index+1], device=device)
            elapsed = 0. if previous_capture is None else frame.captured_at-previous_capture
            data = {"region_values": encoded["regions"][:, None],
                    "region_known": known[:, None], "known": known[:, None],
                    "global_values": encoded["global"][:, None],
                    "observed": torch.ones((1, 1), dtype=torch.bool, device=device),
                    "geometry": torch.as_tensor(geometry[index:index+1, None], device=device),
                    "dt": torch.tensor([[elapsed]], device=device),
                    "query": torch.zeros((1, 384), device=device),
                    "query_known": torch.zeros((1, 1), dtype=torch.bool, device=device)}
            _, next_state = model(event_at(data, 0, encoder.feature_version), state,
                                  carry_state=carry_state)
            torch.cuda.synchronize()
            ended = time.perf_counter()
            usable = channel.result_still_usable(frame, now=ended, max_age=1.)
            if usable:
                state = next_state
                previous_capture = frame.captured_at
            rows.append({"sample_seq": frame.sample_seq, "captured_at": frame.captured_at,
                         "inference_seconds": ended-tick, "age_seconds": ended-frame.captured_at,
                         "accepted": usable})
    finally:
        producer.join(timeout=max(0., stop-time.perf_counter())+2.)
        channel.close()
    if producer.is_alive():
        raise RuntimeError("own finite producer did not settle")
    result = {"scope": "file RGB plus trained temporal inference; synthetic oracle boxes/tracks; no sensor or Host",
              "start_monotonic": start, "stop_monotonic": stop,
              "feature_version": encoder.feature_version, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "offered_rate": rate, "scheduled_slots": int((stop-start)*rate),
              "published": len(offered), "processed": len(rows), "accepted": sum(r["accepted"] for r in rows),
              "published_but_unprocessed": len(offered)-len(rows), "producer_error": producer_error,
              "age_p95": None if not rows else float(np.percentile([r["age_seconds"] for r in rows], 95)),
              "inference_p95": None if not rows else float(np.percentile([r["inference_seconds"] for r in rows], 95)),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "frames": rows,
              "camera_opened": False}
    write_json(output/"result.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "frames"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model-dir", "checkpoint", "scene-file", "output", "start-file"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--scene-sha256", required=True)
    run(**vars(parser.parse_args()))
