"""Japanese teacher candidates after the Japanese pilot (2026-11-27): two Japanese references by fixed rules, then the
render jobs of the arms on the pilot's 40 lines, seed 17, all through today's front end (textnorm.normalize(text,
"ja"), ja_numnorm v1 once merged). Requested by the experimenter after the pilot's listening; nothing here goes into
the lock: the teacher choice is the user's, on these numbers.

  refs   pick the two references from the pilot's own takes:
           ja-ref-base  a Base x-vector take (her D1 timbre through the 1.7B Base, speaking Japanese)
           ja-ref-fish  a Fish d11 take (the teacher's own Japanese; the control arm, so the timbre source stays the
                        Fish master rather than a copy of a copy)
         rule, the same for both: QC (the given qc.jsonl, v1.3-ja) accepted, the reading judge "ok", no flag from the
         listening labels on the clip (a Fish take must be one the listener heard and passed), 6-14 s of audio, the
         highest SPK-01 to the locked master, ties to the lower job id; a line with no digit and no Latin letter first
         (its text reads the same in every front end version), else one with them, only with the v1 front end. The
         prompt text is the line's text through the front end, exactly what Fish gets for the reference. On the pilot
         the Fish side has two eligible takes, both with a number (A3 JS00167, A4 JS00538), the experimenter's examples.
  jobs   the render arms, 40 lines each, seed 17:
           fe1-d11       Fish, d11 master reference
           fe1-refbase   Fish, ja-ref-base
           fe1-reffish   Fish, ja-ref-fish
           fe1-base      the Base x-vector clone (base_ja_probe.py jobs)
         plus a control map (control c1 with the two Japanese references and their prompt_text) and a manifest.
         The reference's own line stays in its arm (40 lines everywhere); compare reports it apart.
  combos   Japanese reference combinations after the arms' listening (experimenter 2026-11-27: keep the Japanese
         reference's reading and naturalness, lift SPK-01): a second Japanese clip ja-sel (--sel, a pilot Fish d11 take:
         QC v1.3 accepted, reading judge ok, plain text, 6-15 s, the highest SPK-01 to the master) beside ja-ref-fish, and
         the composites ja-dual-own = [d11-master, ja-ref-fish] and ja-dual-sel = [d11-master, ja-sel] (teacher_render.py
         gives Fish the parts together as one speaker). Writes ja-refs.json (the chain's JA_REF_MAP), refs/ (the two
         clips: the chain's JA_REF_DIR), control-ja-combos.json (the trial's map: chain_util.py ja-ref-map of each), and
         jobs-combos.jsonl, seed 17, every job with teacher_ref = its style reference and fish_ref = what Fish gets,
         exactly as chain-sft2.sh renders with JA_REF:
           fe1-jsel / fe1-dualown / fe1-dualsel  the 40 pilot lines (d11-master rows) with ja-sel / ja-dual-own /
                        ja-dual-sel; the anchors fe1-reffish and fe1-d11 were rendered with the arms
           c1<mode>-<tier>  the styled rows (JA_REF_C1): C1_ROWS of the pilot's R2 rows (each was rendered with all three
                        c1 tiers), by sha256 of the row id, the two reference lines left out, times the three tiers:
                        c1keep (the Chinese style reference alone, the chain without JA_REF), c1fish (ja-ref-fish alone:
                        style dropped), c1own ([tier, ja-ref-fish]), c1sel ([tier, ja-sel])
  c1probe  the styled rows under the Japanese reference the user chose after the combo listening (cmb-fm, the
         experimenter's single file: ja-ref-fish, 0.3 s, the d11 master): --add takes that entry (file sha256 checked)
         from the experimenter's map into a copy of the combos' ja-refs.json, then the c1 probe rows x three tiers x
         --modes of chain_util.py ja-ref-jobs for JA_REF=--ref; arm <prefix><tag>-<tier> with tag first (composite:
         [tier, ref]), last (composite-last: [ref, tier]), only (ref alone), keep. The same files as combos, so
         ja-ref-combos.sh renders it unchanged and the folder is round 2's JA_REF_MAP / JA_REF_DIR.
  compare  per arm on the 40 lines, seed 17: QC v1.3-ja yield and reject reasons, SPK-01 to the locked master, the
         reading judge's calls (cross-talk, skipped words, misreadings), and the yield under other Q8 floors and minimum
         lengths (a proposal only: Q8 is lock red line R3.S1, which this never changes); the mixed arm takes the first
         arm's accepted take of a line, else the second's. Arms come from the job ids (JS00058-fe1-d11-s17 is arm
         fe1-d11; the pilot's JS00058-d11-master-s17 and JS00058-base-s17 are its v0 baselines d11-master and base).

usage:
  python ja_teacher_arms.py refs --pilot-dir DIR --labels JSON --qc-fish QC --qc-base QC --judge JSONL --out DIR
  python ja_teacher_arms.py jobs --pilot pilot-ja-40.jsonl --refs DIR/refs.json --control-map control-c1.json --out DIR
  python ja_teacher_arms.py combos --pilot pilot-ja-40.jsonl --pilot-dir DIR --refs DIR/refs.json --control-map
                                   control-c1.json --sel JS00567-d11-master-s29 --out DIR
  python ja_teacher_arms.py compare --lines pilot-ja-40.jsonl --refs refs.json --qc QC [--qc QC ...] --spk SPK
                                    [--spk SPK ...] [--judge JSONL ...] [--own ARM=ROW ...] [--exclude ROW ...] --out JSON
"""
import argparse
import collections
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

VA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VA / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import textnorm  # noqa: E402

SEED = 17
DUR = (6.0, 14.0)
ARMS = {"fe1-d11": "d11-master", "fe1-refbase": "ja-ref-base", "fe1-reffish": "ja-ref-fish"}
PLAIN = re.compile(r"^[^0-9０-９A-Za-zＡ-Ｚａ-ｚ]+$")


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def front_end_v1():
    import ja_numnorm
    return str(getattr(ja_numnorm, "VERSION", "v0")) >= "v1"


def pick(cands, allow_numbers=None):
    """cands: dicts with job_id, text, seconds, accept, judge, labelled_problem, spk; the rule in the module doc.
    Lines without digits or Latin letters first; when none qualifies, a line with them, but only with the v1 front end
    (its prompt text then spells numbers and terms as the front end does, which is what the experimenter asked for:
    the reference's transcript must match it word for word). Returns (take, eligible count, pass name)."""
    base = [c for c in cands if c["accept"] and c["judge"] == "ok" and not c["labelled_problem"]
            and DUR[0] <= (c["seconds"] or 0) <= DUR[1] and c["spk"] is not None]
    base.sort(key=lambda c: (-c["spk"], c["job_id"]))
    plain = [c for c in base if PLAIN.match(c["text"] or "")]
    if plain:
        return plain[0], len(plain), "plain"
    if base and (front_end_v1() if allow_numbers is None else allow_numbers):
        return base[0], len(base), "numbers_v1"
    return None, 0, "none (a line with numbers needs the v1 front end)" if base else "none"


def cmd_refs(a):
    pd = Path(a.pilot_dir)
    jobs = {j["job_id"]: j for j in read_jsonl(pd / "jobs_all.jsonl")}
    base_jobs = {j["job_id"]: j for j in read_jsonl(pd / "ja-pilot" / "base-ja-jobs.jsonl")}
    qf = {r["job_id"]: r for r in read_jsonl(a.qc_fish)}
    qb = {r["job_id"]: r for r in read_jsonl(a.qc_base)}
    judge = {r["job_id"]: r["answer"]["verdict"] for r in read_jsonl(a.judge) if r.get("status") in ("OK", "CACHED")}
    spk = lambda p: {Path(k).stem: (v["cos"] if isinstance(v, dict) else v, v.get("seconds") if isinstance(v, dict) else None)  # noqa: E731
                     for k, v in json.loads(Path(p).read_text(encoding="utf-8"))["items"].items()}
    sf, sb = spk(pd / "spk01.json"), spk(pd / "base-qc-r1" / "qc-r1" / "spk01.json")
    import ja_judge_calibrate as cal
    tracks = cal.track_map(pd / "ja-pilot" / "pack")
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    bad = {tracks.get(t) for t in labels["problem"]}
    fish = [{"job_id": jid, "text": j["content"], "seconds": sf.get(jid, (None, None))[1], "accept": qf.get(jid, {}).get("accept"),
             "judge": judge.get(jid), "labelled_problem": jid in bad, "spk": sf.get(jid, (None, None))[0],
             "path": str(pd / "audio-fish" / f"{jid}.flac")}
            for jid, j in jobs.items() if j.get("teacher_ref") == "d11-master" and not j.get("variant_kind")
            and jid in set(tracks.values())]                  # a take the listener heard
    base = [{"job_id": jid, "text": j["text"], "seconds": sb.get(jid, (None, None))[1], "accept": qb.get(jid, {}).get("accept"),
             "judge": judge.get(jid), "labelled_problem": jid in bad, "spk": sb.get(jid, (None, None))[0],
             "path": str(pd / "audio-base" / f"{jid}.flac")} for jid, j in base_jobs.items()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    refs = {}
    for name, cands in (("ja-ref-base", base), ("ja-ref-fish", fish)):
        c, n, how = pick(cands)
        if c is None:
            raise SystemExit(f"{name}: no take meets the rule (of {len(cands)}): {how}")
        dst = out / f"{name}.flac"
        shutil.copyfile(c["path"], dst)
        refs[name] = {"job_id": c["job_id"], "text": c["text"], "prompt_text": textnorm.normalize(c["text"], "ja"),
                      "seconds": c["seconds"], "spk01_to_master": c["spk"], "file": dst.name, "sha256": sha_file(dst),
                      "eligible": n, "of": len(cands), "rule_pass": how}
    body = {"schema": "galatea.voice-distill.ja-teacher-refs/1", "rule": "see ja_teacher_arms.py", "refs": refs,
            "front_end": textnorm.module_sha256()}
    (out / "refs.json").write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: [v["job_id"], v["spk01_to_master"], v["seconds"], v["eligible"]] for k, v in refs.items()},
                     ensure_ascii=False))
    return 0


def cmd_jobs(a):
    pilot = read_jsonl(a.pilot)
    refs = json.loads(Path(a.refs).read_text(encoding="utf-8"))["refs"]
    cmap = json.loads(Path(a.control_map).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cmap["id"] = cmap.get("id", "c1") + "+ja-refs"
    for name, r in refs.items():
        cmap["references"][name] = {"lock_key": None, "file": r["file"], "wav_sha256": r["sha256"],
                                    "prompt_text": r["prompt_text"], "source_job": r["job_id"],
                                    "note": "Japanese teacher reference for the teacher comparison (not in the lock)"}
    fish, base = [], []
    for row in sorted(pilot, key=lambda r: r["id"]):
        for arm, ref in ARMS.items():
            fish.append({"job_id": f"{row['id']}-{arm}-s{SEED}", "row_id": row["id"], "seed": SEED, "fish_control": row["text"],
                         "content": row["text"], "lang": "ja", "teacher_ref": ref, "arm": arm, "category": row.get("category"),
                         "split": "pilot", "morae": row.get("morae")})
        base.append({"job_id": f"{row['id']}-fe1-base-s{SEED}", "row_id": row["id"], "seed": SEED, "text": row["text"],
                     "lang": "ja", "language_param": "Japanese", "mode": "x_vector", "arm": "fe1-base",
                     "category": row.get("category")})
    for name, rows in (("jobs-fish.jsonl", fish), ("jobs-base.jsonl", base)):
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists; never overwritten")
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    (out / "control-ja-arms.json").write_text(json.dumps(cmap, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest = {"lines": len(pilot), "fish_jobs": len(fish), "base_jobs": len(base), "arms": list(ARMS) + ["fe1-base"],
                "front_end": textnorm.module_sha256(), "pilot_sha256": sha_file(a.pilot), "refs_sha256": sha_file(a.refs)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


COMBOS = {"fe1-jsel": "ja-sel", "fe1-dualown": "ja-dual-own", "fe1-dualsel": "ja-dual-sel"}
C1_ARMS = {"c1keep": ("ja-ref-fish", "keep"), "c1fish": ("ja-ref-fish", "ref"), "c1own": ("ja-ref-fish", "composite"),
           "c1sel": ("ja-sel", "composite")}
C1_TIERS = ("c1-curious_light", "c1-late_night_low", "c1-tired_flat")
C1_ROWS = 6
SEL_DUR = (6.0, 15.0)


def chain_util():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cloud"))
    import chain_util as cu
    return cu


def cmd_combos(a):
    cu = chain_util()
    pd, out = Path(a.pilot_dir), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    pilot = read_jsonl(a.pilot)
    jobs = {j["job_id"]: j for j in read_jsonl(pd / "jobs_all.jsonl")}
    arms_refs = json.loads(Path(a.refs).read_text(encoding="utf-8"))["refs"]
    cmap = json.loads(Path(a.control_map).read_text(encoding="utf-8"))
    # the second Japanese clip: checked against the rule in the module doc, not taken on trust
    sel = jobs.get(a.sel)
    if sel is None or sel.get("teacher_ref") != "d11-master" or sel.get("variant_kind"):
        raise SystemExit(f"--sel {a.sel}: not a pilot Fish d11 take")
    qc = {r["job_id"]: r for r in read_jsonl(pd / "qc-v13e" / "qc.jsonl")}
    judge = {r["job_id"]: r["answer"]["verdict"] for r in read_jsonl(pd / "ja-judge" / "judge.jsonl")
             if r.get("status") in ("OK", "CACHED")}
    spk = {Path(k).stem: (v if isinstance(v, dict) else {"cos": v})
           for k, v in json.loads((pd / "spk01.json").read_text(encoding="utf-8"))["items"].items()}
    s = spk.get(a.sel) or {}
    facts = {"job_id": a.sel, "text": sel["content"], "qc_accept": (qc.get(a.sel) or {}).get("accept"),
             "judge": judge.get(a.sel), "spk01_to_master": s.get("cos"), "seconds": s.get("seconds"),
             "plain": bool(PLAIN.match(sel["content"]))}
    if not (facts["qc_accept"] and facts["judge"] == "ok" and facts["plain"] and facts["seconds"]
            and SEL_DUR[0] <= facts["seconds"] <= SEL_DUR[1]):
        raise SystemExit(f"--sel {a.sel} fails the rule: {facts}")
    (out / "refs").mkdir(parents=True)
    shutil.copyfile(pd / "audio-fish" / f"{a.sel}.flac", out / "refs" / "ja-sel.flac")
    fish = arms_refs["ja-ref-fish"]
    shutil.copyfile(Path(a.refs).parent / fish["file"], out / "refs" / "ja-ref-fish.flac")
    if sha_file(out / "refs" / "ja-ref-fish.flac") != fish["sha256"]:
        raise SystemExit("ja-ref-fish.flac differs from refs.json")
    note = "Japanese teacher reference for the reference combinations (not in the lock)"
    ja = {"id": "ja-refs-20261127", "references": {
        "ja-ref-fish": {"lock_key": None, "file": "ja-ref-fish.flac", "wav_sha256": fish["sha256"],
                        "prompt_text": fish["prompt_text"], "source_job": fish["job_id"], "note": note},
        "ja-sel": {"lock_key": None, "file": "ja-sel.flac", "wav_sha256": sha_file(out / "refs" / "ja-sel.flac"),
                   "prompt_text": textnorm.normalize(sel["content"], "ja"), "source_job": a.sel, "note": note},
        "ja-dual-own": {"parts": ["d11-master", "ja-ref-fish"]},
        "ja-dual-sel": {"parts": ["d11-master", "ja-sel"]}}}
    trial = json.loads(json.dumps(cmap))
    trial["id"] = f"{cmap.get('id', 'c1')}+ja-combos"
    for ref in ("ja-ref-fish", "ja-sel", "ja-dual-own", "ja-dual-sel"):
        trial["references"].update(cu.ja_ref_map(cmap, ja, ref)["references"])
    own = {"ja-sel": a.sel.split("-")[0], "ja-ref-fish": fish["job_id"].split("-")[0]}
    rows = []
    for row in sorted(pilot, key=lambda r: r["id"]):
        for arm, ref in COMBOS.items():
            rows.append({"job_id": f"{row['id']}-{arm}-s{SEED}", "row_id": row["id"], "seed": SEED, "fish_control": row["text"],
                         "content": row["text"], "lang": "ja", "teacher_ref": "d11-master", "fish_ref": ref, "arm": arm,
                         "category": row.get("category"), "split": "pilot", "morae": row.get("morae")})
    r2 = sorted({j["row_id"] for j in jobs.values() if j.get("pilot_group") == "R2"} - set(own.values()),
                key=lambda r: hashlib.sha256(r.encode("utf-8")).hexdigest())[:C1_ROWS]
    for row in sorted(r2):
        for tier in C1_TIERS:
            src = jobs[f"{row}-{tier}-s{SEED}"]
            for arm, (ref, mode) in C1_ARMS.items():
                j = {"job_id": f"{row}-{arm}-{tier[3:]}-s{SEED}", "row_id": row, "seed": SEED, "fish_control": src["fish_control"],
                     "content": src["content"], "lang": "ja", "teacher_ref": tier, "arm": f"{arm}-{tier[3:]}",
                     "category": src.get("category"), "split": "pilot", "morae": src.get("morae")}
                rows.append(cu.ja_ref_jobs([j], trial, ref, mode)[0])
    write = lambda name, body: (out / name).write_text(body, encoding="utf-8", newline="\n")  # noqa: E731
    write("ja-refs.json", json.dumps(ja, ensure_ascii=False, indent=1))
    write("control-ja-combos.json", json.dumps(trial, ensure_ascii=False, indent=1))
    write("jobs-combos.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write("c1-rows.jsonl", "".join(json.dumps({"id": r}) + "\n" for r in sorted(r2)))
    arms = collections.Counter(r["arm"] for r in rows)
    manifest = {"schema": "galatea.voice-distill.ja-ref-combos/1", "jobs": len(rows), "arms": dict(sorted(arms.items())),
                "fish_ref": dict(sorted(collections.Counter(str(r.get("fish_ref")) for r in rows).items())),
                "own_rows": own, "c1_rows": sorted(r2), "sel": facts,
                "ja_ref_fish": {k: fish[k] for k in ("job_id", "spk01_to_master", "seconds")},
                "front_end": textnorm.module_sha256(), "pilot_sha256": sha_file(a.pilot), "refs_sha256": sha_file(a.refs),
                "control_map_sha256": sha_file(a.control_map),
                "files_sha256": {p.name: sha_file(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    write("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
    print(json.dumps({k: manifest[k] for k in ("jobs", "arms", "own_rows", "c1_rows")}, ensure_ascii=False))
    return 0


MODE_TAG = {"composite": "first", "composite-last": "last", "ref": "only", "keep": "keep"}


def cmd_c1probe(a):
    """The styled rows under a chosen Japanese reference (module doc, c1probe)."""
    cu = chain_util()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    modes = a.modes.split(",")
    bad = [m for m in modes if m not in cu.C1_MODES]
    if bad:
        raise SystemExit(f"--modes: {bad} not in {cu.C1_MODES}")
    ja = json.loads(Path(a.ja_refs).read_text(encoding="utf-8"))
    extra = json.loads(Path(a.add_map).read_text(encoding="utf-8"))["references"]
    cmap = json.loads(Path(a.control_map).read_text(encoding="utf-8"))
    jobs = {j["job_id"]: j for j in read_jsonl(Path(a.pilot_dir) / "jobs_all.jsonl")}
    (out / "refs").mkdir(parents=True)
    for name, e in ja["references"].items():
        if "file" in e:
            src = Path(a.ja_refs_dir) / e["file"]
            if sha_file(src) != e["wav_sha256"]:
                raise SystemExit(f"{name}: {src} differs from --ja-refs")
            shutil.copyfile(src, out / "refs" / e["file"])
    for name in a.add:
        e = extra.get(name)
        if not e or "file" not in e or not e.get("prompt_text") or name in ja["references"]:
            raise SystemExit(f"--add {name}: not a single reference with prompt_text in --add-map, or already in --ja-refs")
        src = Path(a.add_dir) / e["file"]
        if sha_file(src) != e["wav_sha256"]:
            raise SystemExit(f"--add {name}: {src} differs from --add-map")
        shutil.copyfile(src, out / "refs" / e["file"])
        ja["references"][name] = {"lock_key": None, "file": e["file"], "wav_sha256": e["wav_sha256"],
                                  "prompt_text": e["prompt_text"], "duration_s": e.get("duration_s"),
                                  "source_map_sha256": sha_file(a.add_map),
                                  "note": "Japanese teacher reference chosen after the combo listening (not in the lock)"}
    ja["id"] = "+".join([ja.get("id", "ja-refs")] + list(a.add))
    trial = cu.ja_ref_map(cmap, ja, a.ref)
    rows = [r["id"] for r in read_jsonl(a.rows)]
    out_jobs = []
    for row in rows:
        for tier in C1_TIERS:
            src = jobs[f"{row}-{tier}-s{SEED}"]
            for mode in modes:
                arm = f"{a.arm_prefix}{MODE_TAG[mode]}-{tier[3:]}"
                j = {"job_id": f"{row}-{arm}-s{SEED}", "row_id": row, "seed": SEED, "fish_control": src["fish_control"],
                     "content": src["content"], "lang": "ja", "teacher_ref": tier, "arm": arm, "category": src.get("category"),
                     "split": "pilot", "morae": src.get("morae")}
                out_jobs.append(cu.ja_ref_jobs([j], trial, a.ref, mode)[0])
    write = lambda name, body: (out / name).write_text(body, encoding="utf-8", newline="\n")  # noqa: E731
    write("ja-refs.json", json.dumps(ja, ensure_ascii=False, indent=1))
    write("control-ja-combos.json", json.dumps(trial, ensure_ascii=False, indent=1))
    write("jobs-combos.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_jobs))
    write("c1-rows.jsonl", "".join(json.dumps({"id": r}) + "\n" for r in rows))
    manifest = {"schema": "galatea.voice-distill.ja-c1-probe/1", "jobs": len(out_jobs), "ref": a.ref, "modes": modes,
                "arms": dict(sorted(collections.Counter(r["arm"] for r in out_jobs).items())),
                "fish_ref": dict(sorted(collections.Counter(str(r.get("fish_ref")) for r in out_jobs).items())),
                "c1_rows": rows, "added": list(a.add), "front_end": textnorm.module_sha256(),
                "files_sha256": {p.name: sha_file(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    write("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
    print(json.dumps({k: manifest[k] for k in ("jobs", "arms", "fish_ref")}, ensure_ascii=False))
    return 0


JOB_ID = re.compile(r"^(?P<row>J[A-Z]\d+)-(?P<arm>.+)-s(?P<seed>\d+)$")
DEFAULT_ARMS = ("fe1-d11", "fe1-base", "fe1-refbase", "fe1-reffish", "d11-master", "base")
FLOORS = (0.70, 0.65, 0.62, 0.60)
MIN_SECONDS = (1.2, 2.0)


def median(v):
    v = sorted(v)
    n = len(v)
    return None if not n else round(v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2, 4)


def accepted_at(q, s, floor, min_s):
    """QC accept with Q8 re-decided at another floor / minimum length; every other reject stands."""
    others = [x for x in q["reject"] if x != "Q8:spk"]
    if others:
        return False
    short = s is not None and s.get("seconds") is not None and s["seconds"] < min_s
    return s is not None and (short or s["cos"] >= floor)          # never passes by absence (R3.S1)


def judge_calls(ans):
    if not ans:
        return None
    return {"xtalk": list(ans.get("chinese_reading") or []), "omit": list(ans.get("omitted") or []),
            "misread": list(ans.get("misread") or []), "verdict": ans.get("verdict")}


def arm_stats(takes):
    """takes: {row: {"qc": row or None, "spk": {"cos", "seconds"} or None, "judge": calls or None}}."""
    qc = {r: t["qc"] for r, t in takes.items() if t["qc"]}
    spk = [t["spk"]["cos"] for t in takes.values() if t["spk"]]
    reasons = {}
    for q in qc.values():
        for x in q["reject"]:
            k = x.split(":")[0] if x.startswith(("HARD:", "STYLE:", "EDGE-01:")) else x
            reasons[k] = reasons.get(k, 0) + 1
    judged = {r: t["judge"] for r, t in takes.items() if t["judge"]}
    words = {}
    for kind in ("xtalk", "omit", "misread"):
        for j in judged.values():
            for w in j[kind]:
                words.setdefault(kind, {}).setdefault(w, 0)
                words[kind][w] += 1
    acc = {r for r, q in qc.items() if q["accept"]}
    return {
        "lines": len(takes), "with_qc": len(qc), "qc_accepted": len(acc),
        "qc_accepted_and_judge_ok": sum(1 for r in acc if judged.get(r) and judged[r]["verdict"] == "ok"),
        "reject_reasons": dict(sorted(reasons.items())),
        "spk01": {"n": len(spk), "median": median(spk), "min": round(min(spk), 4) if spk else None,
                  **{f"ge_{f:.2f}": sum(c >= f for c in spk) for f in FLOORS}},
        "judge": {"n": len(judged), "problem": sum(j["verdict"] == "problem" for j in judged.values()),
                  **{k: sum(1 for j in judged.values() if j[k]) for k in ("xtalk", "omit", "misread")},
                  "words": words},
        "q8_floor_yield": {f"{f:.2f}/{m}s": sum(accepted_at(t["qc"], t["spk"], f, m) for t in takes.values() if t["qc"])
                           for f in FLOORS for m in MIN_SECONDS},
        "q8_only_rejects": sorted(r for r, q in qc.items() if q["reject"] == ["Q8:spk"]),
        "edge01_only_rejects": sorted(r for r, q in qc.items() if q["reject"] and all(x.startswith("EDGE-01:") for x in q["reject"])),
        "not_accepted": {r: q["reject"] for r, q in sorted(qc.items()) if not q["accept"]},
    }


def cmd_compare(a):
    excluded = set(a.exclude or [])
    lines = [r["id"] for r in read_jsonl(a.lines) if r["id"] not in excluded]
    refs = json.loads(Path(a.refs).read_text(encoding="utf-8"))["refs"]
    own = {"fe1-refbase": refs["ja-ref-base"]["job_id"].split("-")[0], "fe1-reffish": refs["ja-ref-fish"]["job_id"].split("-")[0]}
    for x in a.own or []:
        arm, _, row = x.partition("=")
        if not arm or not row:
            raise SystemExit(f"--own {x!r}: ARM=ROW")
        own[arm] = row
    qc, spk, judge = {}, {}, {}
    for p in a.qc:
        qc.update({r["job_id"]: r for r in read_jsonl(p)})
    for p in a.spk:
        for k, v in json.loads(Path(p).read_text(encoding="utf-8"))["items"].items():
            spk[Path(k).stem] = {"cos": v["cos"], "seconds": v.get("seconds")} if isinstance(v, dict) else None
    for p in a.judge or []:
        judge.update({r["job_id"]: r["answer"] for r in read_jsonl(p) if r.get("status") in ("OK", "CACHED")})
    arms = a.arms.split(",") if a.arms else list(DEFAULT_ARMS)
    takes = {arm: {} for arm in arms}
    for jid in set(qc) | set(spk):
        m = JOB_ID.match(jid)
        if m and m["arm"] in takes and int(m["seed"]) == SEED and m["row"] in lines:
            takes[m["arm"]][m["row"]] = {"job_id": jid, "qc": qc.get(jid), "spk": spk.get(jid), "judge": judge_calls(judge.get(jid))}
    report = {"schema": "galatea.voice-distill.ja-teacher-compare/1", "lines": len(lines), "seed": SEED,
              "excluded_rows": sorted(excluded),
              "q8_note": "Q8 is lock red line R3.S1 (SPK-01 0.70 on clips >= 1.2 s); the other floors are a proposal's "
                         "yield only and change nothing", "arms": {}}
    for arm in arms:
        st = arm_stats(takes[arm])
        if arm in own and own[arm] in lines:
            row = own[arm]
            t = takes[arm].get(row)
            st["own_reference_line"] = {"row": row, "accept": t and t["qc"] and t["qc"]["accept"],
                                        "cos": t and t["spk"] and t["spk"]["cos"], "judge": t and t["judge"]}
        report["arms"][arm] = st
    for mix in a.mixed or ["fe1-d11+fe1-base", "fe1-base+fe1-d11"]:
        first, second = mix.split("+")
        if first not in takes or second not in takes:
            continue
        chosen = {}
        for row in lines:
            for arm in (first, second):
                t = takes[arm].get(row)
                if t and t["qc"] and t["qc"]["accept"]:
                    chosen[row] = (arm, t)
                    break
        spk_c = [t["spk"]["cos"] for _, t in chosen.values() if t["spk"]]
        report["arms"][f"mixed:{mix}"] = {
            "lines": len(lines), "covered": len(chosen), "from_second": sum(arm == second for arm, _ in chosen.values()),
            "spk01_median": median(spk_c), "judge_problem": sum(1 for _, t in chosen.values() if t["judge"] and t["judge"]["verdict"] == "problem"),
            "uncovered": sorted(set(lines) - set(chosen))}
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for arm, st in report["arms"].items():
        if arm.startswith("mixed:"):
            print(f"{arm}: covered {st['covered']}/{st['lines']} (second {st['from_second']}), SPK-01 median "
                  f"{st['spk01_median']}, judge problem {st['judge_problem']}")
        else:
            print(f"{arm}: QC {st['qc_accepted']}/{st['with_qc']} (judge ok {st['qc_accepted_and_judge_ok']}), SPK-01 median "
                  f"{st['spk01']['median']} >=0.70 {st['spk01']['ge_0.70']}/{st['spk01']['n']}, judge problem "
                  f"{st['judge']['problem']}/{st['judge']['n']} (xtalk {st['judge']['xtalk']}, omit {st['judge']['omit']}, "
                  f"misread {st['judge']['misread']})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("refs")
    for k in ("--pilot-dir", "--labels", "--qc-fish", "--qc-base", "--judge", "--out"):
        s.add_argument(k, required=True)
    s = sub.add_parser("jobs")
    for k in ("--pilot", "--refs", "--control-map", "--out"):
        s.add_argument(k, required=True)
    s = sub.add_parser("combos")
    for k in ("--pilot", "--pilot-dir", "--refs", "--control-map", "--sel", "--out"):
        s.add_argument(k, required=True)
    s = sub.add_parser("c1probe")
    for k in ("--ja-refs", "--ja-refs-dir", "--add-map", "--add-dir", "--ref", "--rows", "--pilot-dir", "--control-map", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--add", action="append", required=True, help="a reference of --add-map to take into ja-refs.json")
    s.add_argument("--modes", default="composite,composite-last,ref")
    s.add_argument("--arm-prefix", default="c1fm")
    s = sub.add_parser("compare")
    for k in ("--lines", "--refs", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--own", action="append", help="ARM=ROW: the arm's reference line, reported apart")
    s.add_argument("--exclude", action="append", help="a row left out of every arm (the reference lines, say)")
    s.add_argument("--qc", action="append", required=True)
    s.add_argument("--spk", action="append", required=True)
    s.add_argument("--judge", action="append")
    s.add_argument("--arms", help="comma list (default: the four new arms and the pilot's two v0 baselines)")
    s.add_argument("--mixed", action="append",
                   help="FIRST+SECOND: a line's first accepted take (default: fe1-d11+fe1-base and fe1-base+fe1-d11)")
    a = ap.parse_args(argv)
    return {"refs": cmd_refs, "jobs": cmd_jobs, "combos": cmd_combos, "c1probe": cmd_c1probe, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
