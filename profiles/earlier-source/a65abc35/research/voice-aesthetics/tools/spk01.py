"""SPK-01 speaker cosine (METRICS 2.3) of every WAV or FLAC in the given directories against the locked reference master.

Encoder and front end as METRICS 2.3: campplus.onnx (sha256 pinned below), 16 kHz, 80-dim Kaldi fbank, mean-normalised,
L2-normalised embedding. The reference here is the master itself, not the P_origin centre C (calibration has not run),
so values are comparable across files but not yet the calibrated SPK-01. CPU only.

usage: python spk01.py --onnx FILE --reference WAV --out JSON DIR [DIR ...]
"""
import argparse
import hashlib
import json
from pathlib import Path

PIN = "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("dirs", nargs="+")
    a = ap.parse_args()
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import torchaudio

    if sha_file(a.onnx) != PIN:
        raise SystemExit("campplus.onnx hash differs from the METRICS pin")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])

    def embed(path):
        w, sr = sf.read(path, dtype="float32")
        w = w.mean(axis=1) if w.ndim == 2 else w
        x = torch.tensor(w).reshape(1, -1)
        if sr != 16000:
            x = torchaudio.functional.resample(x, sr, 16000)
        f = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, dither=0, sample_frequency=16000)
        f -= f.mean(dim=0, keepdim=True)
        e = sess.run(None, {sess.get_inputs()[0].name: f[None].numpy()})[0].reshape(-1)
        return e / max(1e-12, float(np.linalg.norm(e))), len(w) / sr

    ref, _ = embed(a.reference)
    out = {"schema": "galatea.voice-aesthetics.spk01/1", "onnx_sha256": PIN, "reference_sha256": sha_file(a.reference),
           "script_sha256": sha_file(Path(__file__)), "reference_kind": "master (not the P_origin centre)", "items": {}}
    for d in a.dirs:
        for p in sorted([*Path(d).glob("*.wav"), *Path(d).glob("*.flac")]):   # teacher_render writes FLAC
            e, dur = embed(p)
            out["items"][f"{Path(d).parent.name}/{p.name}"] = {"cos": round(float(np.dot(ref, e)), 4), "seconds": round(dur, 2)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", len(out["items"]), "files")


if __name__ == "__main__":
    main()
