"""Japanese pilot (JA-PLAN r1 section 5): render jobs and the A-G listening packs. Written and dry-run locally only;
the edge run waits until the first H200 student has passed its edge acceptance (user decision 7, 2026-11-26).

  jobs  R1 = the 40 pilot lines + 12 A/B variants x d11 master x seeds 17, 29 (104 jobs);
        R2 = 16 of the lines (S/M: code 5, daily 4, explain 3, emotional 2, banter 2) x the three C-route references
        x seeds 17, 29 (96 jobs); R3 = the 40 lines through the 1.7B-Base x-vector clone, seed 17 (40 jobs for
        base_ja_probe.py). Lines are picked by a fixed hash, never by listening.
  pack  A 12 d11 takes covering the seven categories (2 L, 2 backchannels); B 4 pairs, her Chinese d11 take from p1
        (same category, nearest length) then her Japanese d11 take; C 6 pairs Fish d11 vs Base x-vector in a sealed
        random order, both resampled to 24 kHz and set to the same loudness; D 4 lines x d11 -> late night -> curious
        -> tired; E 8 lines x as written -> numbers in kana; F 4 lines x Latin spelling -> katakana; G up to 8 QC rejects
        round robin over the first reason. Seed 17 takes only; every pack has a track index.
        A-F take every rendered take by the fixed rules, whatever QC said (JA-PLAN 5.3 "不挑"; review 2026-11-27: a
        QC filter would keep the misread numbers out of E and the missed terms out of F, and only the Fish side of C
        passed QC). The verdicts go to qc-after-listening.json, opened after listening. C is blind: its index entries
        hold only the pair, the text and the audio hash; which take is Fish (job ids, references, QC) is only in
        key-sealed-C.json, whose order comes from the system RNG and which carries a nonce, so neither the code nor
        the key hash in the index gives the order away.

usage:
  python pilot_ja.py jobs --pilot pilot-ja-40.jsonl --variants pilot-ja-variants.jsonl --out DIR
  python pilot_ja.py pack --jobs DIR/jobs-ja-pilot.jsonl --base-jobs DIR/base-ja-jobs.jsonl --qc QC.jsonl --render DIR
         --base-render DIR [--zh-items P1_ITEMS.jsonl] --out DIR [--no-audio]
"""
import argparse
import collections
import hashlib
import json
import random
import secrets
import sys
from pathlib import Path

VA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VA / "tools"))
import ja_reading as jr  # noqa: E402

SEEDS = (17, 29)
C_REFS = ("c1-late_night_low", "c1-curious_light", "c1-tired_flat")
R2_PLAN = {"code_mix_work": 5, "daily_life": 4, "explain_breath": 3, "emotional_steady": 2, "banter_curious": 2}
KEEP = ("category", "subcat", "register", "latin_band", "anchor", "family", "split")


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def h(*parts):
    return hashlib.sha256("|".join(("pilot-ja-20261127",) + tuple(map(str, parts))).encode("utf-8")).hexdigest()


def band(r):
    m = r.get("morae") or jr.morae(r["text"])[0]
    return "XS" if m <= 8 else "S" if m <= 28 else "M" if m <= 63 else "L"


def jobs_for(pilot, variants):
    by_id = {r["id"]: r for r in pilot}
    items = [dict(r, variant_of=None, variant_kind=None) for r in pilot]
    for v in variants:
        base = by_id[v["variant_of"]]
        items.append({**{k: base.get(k) for k in KEEP}, "id": v["id"], "text": v["text"], "morae": jr.morae(v["text"])[0],
                      "variant_of": v["variant_of"], "variant_kind": v["kind"]})

    def job(r, ref, seed, group):
        return {"job_id": f"{r['id']}-{ref}-s{seed}", "row_id": r["id"], "seed": seed, "fish_control": r["text"],
                "content": r["text"], "lang": "ja", "teacher_ref": ref, "pilot_group": group, "morae": r.get("morae"),
                "variant_of": r["variant_of"], "variant_kind": r["variant_kind"], **{k: r.get(k) for k in KEEP}}

    r1 = [job(r, "d11-master", s, "R1") for r in items for s in SEEDS]
    r2_lines = []
    for cat, k in R2_PLAN.items():
        cands = sorted((r for r in pilot if r["category"] == cat and band(r) in ("S", "M")), key=lambda r: h("r2", r["id"]))
        r2_lines += cands[:k]
    r2 = [job(dict(r, variant_of=None, variant_kind=None), ref, s, "R2") for r in r2_lines for ref in C_REFS for s in SEEDS]
    r3 = [{"job_id": f"{r['id']}-base-s17", "row_id": r["id"], "seed": 17, "text": r["text"], "lang": "ja",
           "language_param": "Japanese", "mode": "x_vector", "pilot_group": "R3", **{k: r.get(k) for k in KEEP}} for r in pilot]
    return r1 + r2, r3, {"R1": len(r1), "R2": len(r2), "R3": len(r3), "R2_lines": len(r2_lines),
                         "R2_short": {c: k - sum(1 for r in r2_lines if r["category"] == c) for c, k in R2_PLAN.items()}}


def write_jsonl(p, rows):
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if Path(p).exists():
        raise SystemExit(f"{p} exists; never overwritten")
    Path(p).write_text(body, encoding="utf-8", newline="\n")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def choose(jobs, base_jobs, qc, files, base_files, zh_items, seed=17, rng=None):
    """Tracks by fixed rules over the rendered takes; QC verdicts pick only G. rng shuffles the C pairs (the system
    RNG by default: the order must not be reproducible from the code)."""
    rnd = rng or random.SystemRandom()
    s17 = sorted((j for j in jobs if j["seed"] == seed), key=lambda j: j["job_id"])
    acc = lambda j: j["job_id"] in files                     # rendered; never filtered by QC (review 2026-11-27)
    d11 = [j for j in s17 if j["teacher_ref"] == "d11-master" and not j["variant_kind"] and acc(j)]
    packs = {}
    a, cats = [], set()
    for pred, k in ((lambda j: j.get("subcat") == "backchannel", 2), (lambda j: band(j) == "L" and j["category"] != "duplex_short", 2)):
        for j in [j for j in d11 if pred(j) and j not in a][:k]:
            a.append(j)
    for j in d11:
        if j["category"] not in {x["category"] for x in a} and len(a) < 12:
            a.append(j)
    for j in d11:
        if len(a) >= 12:
            break
        if j not in a:
            a.append(j)
    packs["A"] = [j["job_id"] for j in a]
    b = []
    for j in [j for j in d11 if j["category"] in ("daily_life", "code_mix_work", "explain_breath", "emotional_steady")]:
        if len(b) >= 4:
            break
        zh = sorted((z for z in zh_items if z.get("category") == j["category"]), key=lambda z: abs(float(z.get("seconds", 0)) - (j.get("morae") or 20) / 7.0))
        if zh:
            b.append((zh[0]["job_id"], j["job_id"]))
            zh_items = [z for z in zh_items if z is not zh[0]]
    packs["B"] = b
    r2 = collections.defaultdict(dict)
    for j in s17:
        if j["pilot_group"] in ("R1", "R2") and not j["variant_kind"] and acc(j):
            r2[j["row_id"]][j["teacher_ref"]] = j["job_id"]
    order = ("d11-master",) + C_REFS
    packs["D"] = [[r2[row][ref] for ref in order] for row in sorted(r2, key=lambda r: h("D", r)) if all(ref in r2[row] for ref in order)][:4]
    var = [j for j in s17 if j["variant_kind"] and acc(j)]
    orig = {j["row_id"]: j["job_id"] for j in d11}
    packs["E"] = [[orig[v["variant_of"]], v["job_id"]] for v in var if v["variant_kind"] == "number_kana" and v["variant_of"] in orig][:8]
    packs["F"] = [[v["job_id"], orig[v["variant_of"]]] for v in var if v["variant_kind"] == "spelling_latin" and v["variant_of"] in orig][:4]
    # C last, on lines no other pack plays: a Fish take heard labelled in A or B would be recognised in its pair
    # (review 2026-11-27); G below skips C's lines for the same reason
    row_of = {j["job_id"]: j["row_id"] for j in jobs}
    heard = {row_of.get(x) for k in "ABDEF" for it in packs[k] for x in (it if isinstance(it, (list, tuple)) else [it])}
    base_by_row = {bj["row_id"]: bj for bj in base_jobs if bj["job_id"] in base_files}
    c, c_key = [], {}
    for j in d11:
        if len(c) >= 6:
            break
        bj = base_by_row.get(j["row_id"])
        if bj and j["row_id"] not in heard:
            pair = [("fish", j["job_id"]), ("base", bj["job_id"])]
            rnd.shuffle(pair)
            c_key[str(len(c) + 1)] = [{"source": src, "job_id": jid} for src, jid in pair]
            c.append([p[1] for p in pair])
    packs["C"] = c
    c_rows = {j["row_id"] for j in d11 if j["job_id"] in {x for p in c for x in p}}
    # G never plays a take of A-F (its index says "QC rejected", which would give away an E or F verdict before
    # listening; second review 2026-11-27) nor a line of C; lines no other pack plays come first
    heard_jobs = {x for k in "ABDEF" for it in packs[k] for x in (it if isinstance(it, (list, tuple)) else [it])}
    rej = collections.defaultdict(list)
    for j in sorted(jobs, key=lambda j: (j["row_id"] in heard, j["job_id"])):
        q = qc.get(j["job_id"])
        if (q and not q.get("accept") and q.get("reject") and j["job_id"] in files and j["row_id"] not in c_rows
                and j["job_id"] not in heard_jobs):
            rej[q["reject"][0].split(":")[0]].append(j["job_id"])
    g, queues = [], {k: list(v) for k, v in sorted(rej.items())}
    while len(g) < 8 and any(queues.values()):
        for k in list(queues):
            if queues[k] and len(g) < 8:
                g.append(queues[k].pop(0))
    packs["G"] = g
    return {k: packs[k] for k in "ABCDEFG"}, c_key


PACK_PLAN = {"A": 12, "B": 4, "C": 6, "D": 4, "E": 8, "F": 4}     # JA-PLAN 5.3 (B, C, E, F in pairs; D in rows); G <= 8
BLIND_SR, BLIND_LUFS = 24000, -23.0


def shortfall(packs):
    """Packs smaller than JA-PLAN 5.3 (takes not rendered, or too few lines left for C): {pack: [got, planned]}."""
    return {k: [len(packs.get(k, [])), n] for k, n in PACK_PLAN.items() if len(packs.get(k, [])) < n}


def blind_copy(src, dst):
    """24 kHz mono, -23 LUFS (BS.1770-4, pack_sft's implementation), true peak <= -2 dBTP, static gain only."""
    import math
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pack_sft
    x, sr = sf.read(str(src), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != BLIND_SR:
        g = math.gcd(sr, BLIND_SR)
        x = resample_poly(x, BLIND_SR // g, sr // g)
    gain_db = BLIND_LUFS - pack_sft.integrated_loudness(x, BLIND_SR)
    tp = pack_sft.true_peak_dbtp(x * 10 ** (gain_db / 20))
    if tp > -2.0:
        gain_db -= tp + 2.0
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), np.clip(x * 10 ** (gain_db / 20), -1, 1), BLIND_SR, subtype="PCM_16")
    return dst


def cmd_pack(a):
    jobs = read_jsonl(a.jobs)
    base_jobs = read_jsonl(a.base_jobs)
    by_id = {j["job_id"]: j for j in jobs + base_jobs}
    qc = {q["job_id"]: q for q in read_jsonl(a.qc)}

    def files_of(render):
        out = {}
        for p in sorted((Path(render) / "receipts").glob("worker-*.jsonl")):
            for r in read_jsonl(p):
                if r.get("status") == "GENERATED":
                    out[r["job_id"]] = Path(render) / "audio" / r["file"]
        return out

    files, base_files = files_of(a.render), files_of(a.base_render)
    zh = read_jsonl(a.zh_items) if a.zh_items else []
    zh_by = {z["job_id"]: z for z in zh}
    packs, c_key = choose(jobs, base_jobs, qc, files, base_files, list(zh), a.seed)
    short = shortfall(packs)
    for k, (got, want) in short.items():
        print(f"WARNING: pack {k} has {got} of the {want} planned items (JA-PLAN 5.3)", file=sys.stderr)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    lines = ["日语试点听评包（种子 17，按固定规则选轨，不按 QC 挑）。各轨的 QC 判定在 qc-after-listening.json，C 包的来源封存在 "
             "key-sealed-C.json，都等听完再开。", ""]
    index, verdicts = {}, {}
    for name, items in packs.items():
        flat = [x for it in items for x in (it if isinstance(it, (list, tuple)) else [it])]
        srcs = [] if a.no_audio else [files.get(x) or base_files.get(x) or Path(zh_by[x]["path"]) for x in flat]
        if srcs and name == "C":               # Fish (44.1 kHz) and Base (24 kHz) must not be told apart by format
            srcs = [blind_copy(p, out / "work" / "C-norm" / f"{k:02d}.wav") for k, p in enumerate(srcs)]
        tracks = []
        if name == "G":
            lines.append("G 包都是 QC 拒收的轨；拒收原因在 qc-after-listening.json，听完再看。")
        for i, jid in enumerate(flat, 1):
            j = by_id.get(jid) or zh_by.get(jid) or {}
            q = qc.get(jid, {})
            text = j.get("content") or j.get("text")
            if name == "C":                    # blind: pair, text and audio hash only
                pair = (i + 1) // 2
                audio_sha = hashlib.sha256(Path(srcs[i - 1]).read_bytes()).hexdigest() if srcs else None
                tracks.append({"track": i, "pair": pair, "text": text, "audio_sha256": audio_sha})
                for entry in c_key[str(pair)]:
                    if entry["job_id"] == jid:
                        entry.update(track=i, audio_sha256=audio_sha, qc=({"accept": q.get("accept"), "reject": q.get("reject")}
                                                                          if q else None))
                lines.append(f"C{i:>2}. 第 {pair} 对｜{text}")
                continue
            ref = j.get("teacher_ref") or ("base" if jid in base_files else "zh-p1")
            tracks.append({"track": i, "job_id": jid, "ref": ref, "text": text})
            verdicts.setdefault(name, {})[str(i)] = {"job_id": jid, "accept": q.get("accept"), "reject": q.get("reject")}
            lines.append(f"{name}{i:>2}. {ref}｜{text}")
        index[name] = {"tracks": tracks}
        lines.append("")
        if srcs:
            from tier_measure import playlist
            index[name]["mp3_sha256"] = playlist(out / f"pack-{name}.mp3", srcs, out / "work" / name, [1.0] * (len(srcs) - 1))
    key_body = json.dumps({"nonce": secrets.token_hex(16), "C": c_key}, ensure_ascii=False, indent=1)
    (out / "key-sealed-C.json").write_text(key_body, encoding="utf-8")
    (out / "qc-after-listening.json").write_text(json.dumps(verdicts, ensure_ascii=False, indent=1), encoding="utf-8")
    index["key_C_sha256"] = hashlib.sha256(key_body.encode("utf-8")).hexdigest()
    index["short_of_plan"] = short
    index["C_normalisation"] = {"sample_rate": BLIND_SR, "loudness_lufs": BLIND_LUFS, "true_peak_max_dbtp": -2.0}
    (out / "pack-index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "pack-index.zh-CN.txt").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: len(v["tracks"]) for k, v in index.items() if isinstance(v, dict) and "tracks" in v}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("jobs")
    for k in ("--pilot", "--variants", "--out"):
        s.add_argument(k, required=True)
    s = sub.add_parser("pack")
    for k in ("--jobs", "--base-jobs", "--qc", "--render", "--base-render", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--zh-items")
    s.add_argument("--seed", type=int, default=17)
    s.add_argument("--no-audio", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        return cmd_pack(a)
    fish, base, counts = jobs_for(read_jsonl(a.pilot), read_jsonl(a.variants))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "galatea.voice-distill.pilot-ja-jobs/1", "counts": counts,
                "jobs_sha256": write_jsonl(out / "jobs-ja-pilot.jsonl", fish),
                "base_jobs_sha256": write_jsonl(out / "base-ja-jobs.jsonl", base),
                "inputs_sha256": {k: hashlib.sha256(Path(getattr(a, k)).read_bytes()).hexdigest() for k in ("pilot", "variants")}}
    (out / "pilot-ja-jobs.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
