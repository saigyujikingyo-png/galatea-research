"""Scoring worker of the reading RL stage (rl_reward.WorkerClient), run in the environment that has the models:

  paraformer  step env: Paraformer-large through the vendored funasr_detach (as qc_v1.py asr --engine paraformer)
  spk         step env: SPK-01 cosine to the locked master (tools/spk01.py: campplus.onnx pinned, kaldi fbank)
  ja          dsp env: content errors of Japanese takes (rl_reward.content_errors: qc_ja readings, fugashi)
  ja_units    dsp env: unit count of Japanese texts (kana readings)

Protocol: one JSON line out when the models are loaded ({"ready": true, "services": [...], "info": {...}}), then per
request line {"id", "service", "items"} one line {"id", "results"} or {"id", "error"}. Ends at end of input.

usage: python rl_worker.py --services paraformer,spk --asr-model DIR --step-source DIR --onnx FILE --reference WAV
                          [--device cuda]
       python rl_worker.py --services ja,ja_units --terms ja_terms.json
"""
import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]
for _p in (VA / "tools", VA, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def paraformer_service(a):
    import torch
    sys.path.insert(0, a.step_source)
    from funasr_detach import AutoModel
    dev = a.device if (a.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    asr = AutoModel(model=a.asr_model, device=dev, disable_update=True)
    asr.model.to(dev).eval()

    def run(items):
        out = {}
        for it in items:
            with torch.no_grad():
                pred, _ = asr.model.inference(data_in=[str(it["path"])], key=[it["key"]], **dict(asr.kwargs, device=dev))
            out[it["key"]] = "".join(p.get("text", "") for p in pred)
        return out
    return run, {"paraformer": {"model": Path(a.asr_model).name, "device": dev}}


def spk_service(a):
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import torchaudio
    import spk01
    if sha_file(a.onnx) != spk01.PIN:
        raise SystemExit("campplus.onnx hash differs from the METRICS pin")
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])

    def embed(path):   # tools/spk01.py, line for line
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

    def run(items):
        out = {}
        for it in items:
            e, dur = embed(it["path"])
            out[it["key"]] = {"cos": round(float(np.dot(ref, e)), 4), "seconds": round(dur, 3)}
        return out
    return run, {"spk": {"onnx_sha256": spk01.PIN, "reference_sha256": sha_file(a.reference),
                         "spk01_sha256": sha_file(VA / "tools" / "spk01.py")}}


def ja_services(a):
    import ja_reading
    import qc_ja
    import rl_reward
    if not ja_reading.analyzer_info():
        raise SystemExit("fugashi + unidic-lite are needed for the ja service")
    terms, terms_sha = qc_ja.load_terms(a.terms)

    def errors(items):
        return {it["key"]: rl_reward.content_errors("ja", it["text"], {"whisper": it["transcript"]}, terms, ja_reading.pron)
                for it in items}

    def units(items):
        return {it["key"]: rl_reward.unit_count("ja", it["text"], terms, ja_reading.pron) for it in items}
    return errors, units, {"ja": {"terms_sha256": terms_sha, "analyzer": ja_reading.analyzer_info()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--services", required=True)
    ap.add_argument("--asr-model")
    ap.add_argument("--step-source")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--onnx")
    ap.add_argument("--reference")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--terms")
    a = ap.parse_args(argv)
    # the protocol gets a private copy of stdout; file descriptor 1 then points at stderr, so whatever the libraries
    # print (funasr prints its registry table on load) can never land in the protocol stream
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    want = [s for s in a.services.split(",") if s]
    handlers, info = {}, {}
    if "paraformer" in want:
        handlers["paraformer"], i = paraformer_service(a)
        info.update(i)
    if "spk" in want:
        handlers["spk"], i = spk_service(a)
        info.update(i)
    if "ja" in want or "ja_units" in want:
        errors, units, i = ja_services(a)
        handlers["ja"], handlers["ja_units"] = errors, units
        info.update(i)
    unknown = sorted(set(want) - set(handlers))
    if unknown:
        raise SystemExit("unknown services %s" % unknown)
    # the protocol is UTF-8 JSON lines whatever the locale (a C or Windows code-page locale would garble kana)
    sys.stdin.reconfigure(encoding="utf-8")
    out = proto
    out.write(json.dumps({"ready": True, "services": want, "info": info}) + "\n")
    out.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        try:
            res = {"id": req["id"], "results": handlers[req["service"]](req["items"])}
        except Exception as e:  # noqa: BLE001  reported to the trainer, which stops (fail-closed)
            res = {"id": req.get("id"), "error": "%s: %s" % (type(e).__name__, e),
                   "trace": traceback.format_exc()[-1500:]}
        out.write(json.dumps(res, ensure_ascii=False) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
