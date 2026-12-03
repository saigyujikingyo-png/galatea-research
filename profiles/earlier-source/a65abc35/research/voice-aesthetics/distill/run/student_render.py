"""Render lines with a student checkpoint the way the deployment does: tools/textnorm.normalize(text, lang), then the
gentle path (style_infer.generate_with_style) at the origin style, one call per line, a fixed seed per line. For the
language gate (a lines file of lang_gate.py) and the SFT-2 regression set (sft2_regress.json; files <item id>.wav so
regress_check.py measure reads them).

  render (student env: torch + qwen_tts + distill/student on sys.path; GPU machine or edge)
  jobs   (stdlib) teacher jobs for teacher_render.py from the regression set (the control arm), or Base x-vector jobs
         for base_ja_probe.py from the Japanese lines of a gate lines file

Outputs of render: DIR/wav/<id>.wav (PCM 16-bit at the model rate), DIR/items-zhen.jsonl and DIR/items-ja.jsonl
(job_id, path, text = the TTS text, lang, seconds: qc_v1.py asr takes the first, qc_ja.py asr the second; a recogniser
run never mixes them), DIR/skipped.jsonl (lines with nothing to say after textnorm) and DIR/receipt.json (checkpoint,
textnorm module hashes, seeds, counts). Resumable: a WAV already there is kept and listed again.

usage:
  python student_render.py render --ckpt DIR (--lines JSONL | --regress sft2_regress.json) --out DIR
                                  [--device cuda:0] [--speaker galatea_vd_d1] [--seed 17] [--arm NAME]
  python student_render.py jobs --regress sft2_regress.json --out teacher-jobs.jsonl [--seed 17]
  python student_render.py jobs --lines LINES.jsonl --base-ja --out base-ja-jobs.jsonl [--seed 17]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

VA = Path(__file__).resolve().parents[2]
for _p in (VA / "distill" / "run", VA / "distill" / "student", VA / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import textnorm  # noqa: E402

ORIGIN = [0.0, 0.0, 0.0, 0.0]


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def line_seed(base, line_id):
    """A fixed seed per line, so a rerun or another arm draws the same way: base + a stable hash of the id."""
    return base + int(hashlib.sha256(line_id.encode("utf-8")).hexdigest()[:6], 16)


def lines_of(a):
    """[(id, lang, raw text)] from a lang_gate lines file or the audio items of a regression set."""
    if a.lines:
        rows = read_jsonl(a.lines)
        out = [(r["id"], r["lang"], r["text"]) for r in rows]
    else:
        data = json.loads(Path(a.regress).read_text(encoding="utf-8"))
        out = [(it["id"], it["lang"], it["text"]) for it in data["items"]
               if it.get("text") and it["check"]["method"] not in ("frontend", "lang_gate")]
    ids = [i for i, _, _ in out]
    if len(set(ids)) != len(ids):
        raise SystemExit("line ids must be unique")
    bad = sorted({lang for _, lang, _ in out} - set(textnorm.LANGS))
    if bad:
        raise SystemExit(f"unknown languages {bad}")
    return out


def plan(lines):
    """(to render [(id, lang, tts text)], skipped [{id, why}]) through the deployment front end."""
    todo, skipped = [], []
    for lid, lang, raw in lines:
        text = textnorm.normalize(raw, lang)
        if not textnorm.has_speech(text):
            skipped.append({"id": lid, "why": "nothing to say after textnorm"})
        else:
            todo.append((lid, lang, text))
    return todo, skipped


def cmd_render(a):
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    from style_adapter import load_style_adapter, verify_checkpoint
    from style_infer import generate_with_style

    out = Path(a.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    todo, skipped = plan(lines_of(a))
    adapter, sidecar = load_style_adapter(a.ckpt, map_location=a.device)
    try:
        verified = verify_checkpoint(a.ckpt, sidecar)
    except ValueError as e:
        raise SystemExit(f"checkpoint does not match its adapter: {e}")
    tts = Qwen3TTSModel.from_pretrained(a.ckpt, device_map=a.device, dtype=torch.bfloat16)
    items = {"zhen": [], "ja": []}
    for lid, lang, text in todo:
        p = out / "wav" / f"{lid}.wav"
        if not p.is_file():
            torch.manual_seed(line_seed(a.seed, lid))
            wavs, sr = generate_with_style(tts, adapter, ORIGIN, tts.generate_custom_voice, sidecar=sidecar,
                                           text=text, speaker=a.speaker)
            wav = np.clip(np.asarray(wavs[0], dtype="float32"), -1.0, 1.0)
            tmp = p.with_suffix(".tmp.wav")
            sf.write(tmp, wav, sr, subtype="PCM_16")
            tmp.replace(p)
        info = sf.info(str(p))
        items["ja" if lang == "ja" else "zhen"].append({"job_id": lid, "path": str(p), "text": text, "lang": lang,
                                                        "seconds": round(info.frames / info.samplerate, 3)})
    for key, rows in items.items():
        (out / f"items-{key}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                encoding="utf-8")
    (out / "skipped.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in skipped), encoding="utf-8")
    receipt = {"arm": a.arm, "ckpt": str(a.ckpt), "verified": verified, "speaker": a.speaker, "style": ORIGIN,
               "seed_base": a.seed, "textnorm_sha256_lf": textnorm.module_sha256(),
               "source": str(a.lines or a.regress),
               "source_sha256": hashlib.sha256(Path(a.lines or a.regress).read_bytes()).hexdigest(),
               "rendered": {k: len(v) for k, v in items.items()}, "skipped": len(skipped)}
    (out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(receipt["rendered"]), f"skipped {len(skipped)}")
    return 0


def teacher_jobs(regress_path, seed):
    """teacher_render.py jobs for the regression set's audio items: the locked master, origin, one seed."""
    data = json.loads(Path(regress_path).read_text(encoding="utf-8"))
    return [{"job_id": it["id"], "row_id": it["id"], "fish_control": it["text"], "content": it["text"], "lang": it["lang"],
             "seed": seed, "teacher_ref": "d11-master", "split": "test", "anchor": "study_daily"}
            for it in data["items"] if it.get("text") and it["check"]["method"] not in ("frontend", "lang_gate")]


def base_ja_jobs(lines_path, seed):
    """base_ja_probe.py jobs (1.7B-Base x-vector clone, language Japanese) for the Japanese lines of a gate lines file."""
    return [{"job_id": r["id"], "lang": "ja", "mode": "x_vector", "text": r["text"], "seed": seed}
            for r in read_jsonl(lines_path) if r["lang"] == "ja"]


def cmd_jobs(a):
    if a.lines and not a.base_ja:
        raise SystemExit("--lines makes Base jobs only with --base-ja")
    rows = teacher_jobs(a.regress, a.seed) if a.regress else base_ja_jobs(a.lines, a.seed)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} jobs -> {a.out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render lines with a student checkpoint (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("render")
    s.add_argument("--ckpt", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--lines")
    g.add_argument("--regress")
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--speaker", default="galatea_vd_d1")
    s.add_argument("--seed", type=int, default=17)
    s.add_argument("--arm", default="student")
    s = sub.add_parser("jobs")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--lines")
    g.add_argument("--regress")
    s.add_argument("--base-ja", action="store_true")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=17)
    a = ap.parse_args(argv)
    return {"render": cmd_render, "jobs": cmd_jobs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
