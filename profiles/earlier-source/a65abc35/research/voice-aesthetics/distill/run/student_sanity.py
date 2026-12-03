"""Quick sanity check of a fine-tuned student before the rented machine stops (CLOUD-RUN-PLAN 8.7). Not an acceptance
test: acceptance (blind A/B, SPK-01, CER, EDGE-01, style meter, first audible packet) runs later on the edge.

  render   (student env: torch + qwen_tts + distill/student on sys.path) synthesise N dev lines with their labelled
           style and the same lines at the origin; writes WAVs and a QC items file
  summary  (stdlib) Whisper token error rate (the judge's tokeniser) and SPK-01 cosine per variant, medians

usage:
  python student_sanity.py render --ckpt DIR --prep dev.jsonl --n 12 --out DIR [--device cuda:0] [--speaker NAME]
  python student_sanity.py summary --items DIR/items.jsonl --asr asr-whisper.jsonl --spk spk01.json --out summary.json
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

VA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VA / "distill" / "run"))
sys.path.insert(0, str(VA / "distill" / "student"))
sys.path.insert(0, str(VA / "tools"))


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def cmd_render(a):
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    from style_adapter import load_style_adapter, verify_checkpoint
    from style_infer import generate_with_style

    out = Path(a.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    lines = [l for l in read_jsonl(a.prep) if l.get("lang", "zh") == "zh"][: a.n]
    adapter, sidecar = load_style_adapter(a.ckpt, map_location=a.device)
    try:                              # returns the verified file names; raises ValueError on a mismatch
        verified = verify_checkpoint(a.ckpt, sidecar)
    except ValueError as e:
        raise SystemExit(f"checkpoint does not match its adapter: {e}")
    tts = Qwen3TTSModel.from_pretrained(a.ckpt, device_map=a.device, dtype=torch.bfloat16)
    items = []
    for l in lines:
        for variant, s in (("styled", l["style"]), ("origin", [0.0, 0.0, 0.0, 0.0])):
            wavs, sr = generate_with_style(tts, adapter, s, tts.generate_custom_voice, sidecar=sidecar,
                                           text=l["text"], speaker=a.speaker)
            wav = np.asarray(wavs[0], dtype="float32")
            p = out / "wav" / f"{l['job_id']}-{variant}.wav"
            sf.write(p, np.clip(wav, -1.0, 1.0), sr, subtype="PCM_16")
            items.append({"job_id": f"{l['job_id']}-{variant}", "path": str(p), "text": l["text"], "lang": "zh",
                          "variant": variant, "style": s, "seconds": round(len(wav) / sr, 3)})
    (out / "items.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    print(json.dumps({"rendered": len(items), "ckpt": str(a.ckpt), "verified": verified}))


def cmd_summary(a):
    from qc_v1 import edit_distance, tokens
    items = read_jsonl(a.items)
    asr = {r["job_id"]: r["transcript"] for r in read_jsonl(a.asr)}
    spk = {Path(k).stem: v for k, v in json.loads(Path(a.spk).read_text(encoding="utf-8"))["items"].items()}
    res = {}
    for variant in sorted({i["variant"] for i in items}):
        ters, coss = [], []
        for i in (x for x in items if x["variant"] == variant):
            src = tokens(i["text"])
            if i["job_id"] in asr:
                ters.append(edit_distance(src, tokens(asr[i["job_id"]])) / max(1, len(src)))
            if i["job_id"] in spk:
                coss.append(spk[i["job_id"]]["cos"])
        res[variant] = {"n": len(ters), "ter_median": round(statistics.median(ters), 3) if ters else None,
                        "ter_max": round(max(ters), 3) if ters else None,
                        "spk01_median": round(statistics.median(coss), 3) if coss else None,
                        "spk01_min": round(min(coss), 3) if coss else None}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("render")
    for k in ("--ckpt", "--prep", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--n", type=int, default=12)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--speaker", default="galatea_vd_d1")
    s = sub.add_parser("summary")
    for k in ("--items", "--asr", "--spk", "--out"):
        s.add_argument(k, required=True)
    a = ap.parse_args(argv)
    {"render": cmd_render, "summary": cmd_summary}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
