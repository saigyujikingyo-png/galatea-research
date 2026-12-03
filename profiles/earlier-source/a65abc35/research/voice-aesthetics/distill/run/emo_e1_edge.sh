#!/bin/bash
# Strong-emotion runs: the preflight E1 on the edge (EMOTION-PLAN r1 section 6; user 2026-11-27, relayed: run the
# pilots on the edge first and listen before renting) and the full emotion batch on the rental (render and QC only
# this round, user 2026-11-27 relayed: 『这轮只渲染质检，下轮再训』). Fish renders and QC run here; the audio judge
# (emo_judge.py) runs where the API key is (the key never comes to a GPU machine) and its results are copied to
# $E/judge.jsonl before qcjudge.
#   bash emo_e1_edge.sh ENV STEP [TAG]
#   STEP: render1 (E1 stage-1 jobs, control map with the N8-E impostor references, Fish renders)
#         qc      (items and the QC engines over every clip rendered so far; each engine skips the ids it has)
#         qcjudge TAG (qc_emotion judge, style meter, judge again -> $E/qc.jsonl; TAG is required and never reused,
#                 so an earlier round's evidence, e.g. the basis of arm-choice.json, is never overwritten;
#                 NO_JUDGE=1 runs without audio-judge results: provisional, the judge comes later where the key is)
#         stage2  (E1: arm choice per cell from $E/qc.jsonl, stage-2 jobs, Fish renders)
#         pack    (E1: the 60-track listening pack)
#         batch   (the full emotion batch: jobs from CORPUS_EMO and the frozen per-cell choice EMO_FROZEN, Fish renders)
# ENV: run-edge-ja-pilot.env on the edge, run-pro6000.env on the rental. N_FISH workers (MPS when USE_MPS=1); the
# steps run one at a time: the edge's 24 GB card does not hold Fish and the QC recognisers together.
set -u
ENV_FILE=${1:?usage: emo_e1_edge.sh ENV STEP [TAG]}; STEP=${2:?step}; TAG=${3:-}
# shellcheck disable=SC1090
source "$ENV_FILE"
VAH=${VAH:-$HOME/AI/voice-aesthetics}
E=${E1_DIR:-$VAH/runs/emo-e1-20261127}
METER=${METER:-$VAH/runs/pilot-p1/meter-v1.json}
IMP_DIR=${IMP_DIR:-$VAH/runs/blindpack-r1/norm}       # the blind pick's loudness-normalised renders of line d11
EMO_TAGS=${EMO_TAGS:-distill/seed/emotion-tags-s2pro.draft.json}
EMO_DEADLINE_MIN=${EMO_DEADLINE_MIN:-180}
N_FISH=${N_FISH:-1}; USE_MPS=${USE_MPS:-0}; NO_JUDGE=${NO_JUDGE:-0}
mkdir -p "$E/logs" "$E/qcwork" "$E/refs"
export TMPDIR="$E/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
cd "$W" || exit 2
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$E/logs/e1.log"; }
die() { log "FAIL $STEP: $*"; log "END load-window emo-e1 $STEP"; exit 1; }
run() { local name=$1; shift; log "START $name"; "$@" < /dev/null >> "$E/logs/$name.log" 2>&1; local rc=$?; log "END $name rc=$rc"; return $rc; }
U() { "$PYD" -B distill/cloud/chain_util.py "$@"; }
render() {   # render JOBS TAG: N_FISH workers, MPS while they run when USE_MPS=1
  local jobs=$1 tag=$2 k pids="" rc=0 started=0 deadline
  deadline=$(date -u -d "+$EMO_DEADLINE_MIN minutes" +%FT%TZ)
  if [ "$USE_MPS" = 1 ] && ! pgrep -f "^nvidia-cuda-mps-control" > /dev/null; then
    nvidia-cuda-mps-control -d || die "MPS daemon did not start"; started=1
  fi
  log "START render-$tag ($(wc -l < "$jobs") jobs, $N_FISH workers, deadline $deadline)"
  for k in $(seq 0 $((N_FISH - 1))); do
    "$PYF" -B distill/run/teacher_render.py --jobs "$jobs" --out "$E/render" --worker "$k" --workers "$N_FISH" \
      --deadline-utc "$deadline" --fish-weights "$FISH_W" --fish-source "$FISH_SRC" --master "$MW" --master-meta "$MJ" \
      --control-map "$E/control-e1.json" --refs-dir "$E/refs" < /dev/null >> "$E/logs/render-$tag-w$k.log" 2>&1 &
    pids="$pids $!"; sleep 20
  done
  for k in $pids; do wait "$k" || rc=1; done
  [ "$started" = 1 ] && { echo quit | nvidia-cuda-mps-control; sleep 3; }
  log "END render-$tag rc=$rc"
  return $rc
}
control_map() {   # control c1 plus the two N8-E impostor voices on the master's own line, once
  [ -s "$E/control-e1.json" ] && return 0
  local n=0 f imp
  for f in "$REFS"/*.wav; do
    [ -e "$f" ] || continue
    n=$((n + 1)); [ -e "$E/refs/$(basename "$f")" ] || cp "$f" "$E/refs/" || die "copy $f"
  done
  [ "$n" -ge 4 ] || die "fewer than 4 reference wavs in $REFS"
  for imp in CV-VIV-L3 CV-SER-L2; do
    [ -e "$E/refs/n8e-$imp.wav" ] || cp "$IMP_DIR/$imp-d11.wav" "$E/refs/n8e-$imp.wav" || die "impostor reference $imp"
  done
  "$PYD" -I - "$CMAP" "$E/refs" "$E/control-e1.json" <<'PY' >> "$E/logs/control.log" 2>&1 || die "control map"
import hashlib, json, sys
from pathlib import Path
cmap, refs, out = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2]), Path(sys.argv[3])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
cmap["id"] = "c1+n8e"
cmap["n8e_note"] = ("N8-E negative controls (METRICS 0.3.0 draft): the blind pick's other synthetic candidates speaking "
                    "the master's line d11 (runs/blindpack-r1/norm), used only for the per-cell SPK-01 floor, never "
                    "played as her voice")
for name in ("CV-VIV-L3", "CV-SER-L2"):
    p = refs / f"n8e-{name}.wav"
    cmap["references"][f"n8e-{name}"] = {"lock_key": None, "wav_sha256": sha(p), "file": p.name, "negative_control": True}
tmp = out.with_suffix(".tmp")
tmp.write_text(json.dumps(cmap, ensure_ascii=False, indent=1), encoding="utf-8")
tmp.replace(out)
print(json.dumps({k: v["wav_sha256"][:16] for k, v in cmap["references"].items()}))
PY
}
log "START load-window emo-e1 $STEP"

case "$STEP" in
render1)
  if [ ! -s "$E/jobs-e1-stage1.jsonl" ]; then
    run e1-jobs "$PYD" -B distill/run/emo_pilot.py jobs --seed-file distill/seed/seed-emo.jsonl --tags "$EMO_TAGS" \
      --out "$E" || die "jobs"
  fi
  control_map
  render "$E/jobs-e1-stage1.jsonl" stage1 || die "render stage 1"
  ;;
batch)
  [ -n "${CORPUS_EMO:-}" ] && [ -s "$CORPUS_EMO" ] || die "CORPUS_EMO is not set or empty"
  [ -n "${EMO_FROZEN:-}" ] && [ -s "$EMO_FROZEN" ] || die "EMO_FROZEN (the per-cell choice after the E1 listening) is missing"
  if [ ! -s "$E/jobs-emo-batch.jsonl" ]; then
    run emo-batch-jobs "$PYD" -B distill/run/emo_pilot.py batch --corpus "$CORPUS_EMO" --tags "$EMO_TAGS" \
      --frozen "$EMO_FROZEN" --out "$E" || die "batch jobs"
  fi
  control_map
  render "$E/jobs-emo-batch.jsonl" batch || die "render batch"
  ;;
qc)
  JOBS=()
  for f in jobs-e1-stage1 jobs-e1-stage2 jobs-emo-batch; do [ -s "$E/$f.jsonl" ] && JOBS+=("$E/$f.jsonl"); done
  [ ${#JOBS[@]} -gt 0 ] || die "no jobs file in $E"
  cat "${JOBS[@]}" > "$E/jobs-all.jsonl.tmp" && mv "$E/jobs-all.jsonl.tmp" "$E/jobs-all.jsonl" || die "jobs-all"
  run items "$PYD" -B distill/run/make_jobs.py items --jobs "$E/jobs-all.jsonl" --render "$E/render" --out "$E/items.jsonl" || die items
  U shard --items "$E/items.jsonl" --out-dir "$E/qcwork" --k "$CPU_SHARDS" >> "$E/logs/shard.log" 2>&1 || die shard
  pids=""
  "$PYQ" -B distill/run/qc_v1.py asr --engine whisper --device cuda --force-scores --items "$E/items.jsonl" \
    --out "$E/asr-whisper.jsonl" --asr-model "$WHISPER" < /dev/null >> "$E/logs/whisper.log" 2>&1 & pids="$pids $!"
  for k in $(seq 0 $((CPU_SHARDS - 1))); do
    OMP_NUM_THREADS=2 nice -n 5 "$PYS" -B distill/run/qc_v1.py asr --engine paraformer --items "$E/qcwork/items-$k.jsonl" \
      --out "$E/qcwork/asr-paraformer-$k.jsonl" --step-source "$STEP_SRC" --asr-model "$PARAFORMER" \
      < /dev/null >> "$E/logs/paraformer-$k.log" 2>&1 & pids="$pids $!"
    OMP_NUM_THREADS=1 nice -n 5 "$PYQ" -B distill/run/qc_v1.py feats --items "$E/qcwork/items-$k.jsonl" \
      --out "$E/qcwork/feats-$k.jsonl" < /dev/null >> "$E/logs/feats-$k.log" 2>&1 & pids="$pids $!"
  done
  OMP_NUM_THREADS=2 nice -n 5 "$PYD" -B distill/run/qc_emotion.py feats-emo --items "$E/items.jsonl" --out "$E/feats-emo.jsonl" \
    < /dev/null >> "$E/logs/feats-emo.log" 2>&1 & pids="$pids $!"
  OMP_NUM_THREADS=1 nice -n 5 "$PYD" -B distill/run/style_meter.py voice --items "$E/items.jsonl" --out "$E/voice.jsonl" \
    --procs "$CPU_SHARDS" < /dev/null >> "$E/logs/voice.log" 2>&1 & pids="$pids $!"
  OMP_NUM_THREADS=2 nice -n 5 "$PYS" -B tools/spk01.py --onnx "$ONNX" --reference "$MW" --out "$E/spk01.json" "$E/render/audio" \
    < /dev/null >> "$E/logs/spk.log" 2>&1 & pids="$pids $!"
  rc=0; for p in $pids; do wait "$p" || rc=1; done
  [ $rc = 0 ] || die "a QC engine failed (logs/whisper, paraformer-*, feats-*, feats-emo, voice, spk)"
  U cat --out "$E/asr-paraformer.jsonl" "$E"/qcwork/asr-paraformer-*.jsonl >> "$E/logs/merge.log" 2>&1 || die merge
  U cat --out "$E/feats.jsonl" "$E"/qcwork/feats-*.jsonl >> "$E/logs/merge.log" 2>&1 || die merge
  log "qc engines done: items $(wc -l < "$E/items.jsonl")"
  ;;
qcjudge)
  [ -n "$TAG" ] || die "qcjudge needs a TAG (r1 after stage 1, r2 after stage 2 ...)"
  [ -e "$E/qc2-$TAG" ] && die "qc2-$TAG exists: use a new TAG"
  J=(--jobs "$E/jobs-all.jsonl" --receipts "$E/render/receipts" --spk "$E/spk01.json" --feats "$E/feats.jsonl"
     --asr "$E/asr-whisper.jsonl" "$E/asr-paraformer.jsonl" --voice "$E/voice.jsonl" --emo-feats "$E/feats-emo.jsonl")
  if [ "$NO_JUDGE" = 1 ]; then
    log "qcjudge $TAG without audio-judge results: provisional (the judge runs later where the key is)"
  else
    [ -s "$E/judge.jsonl" ] || die "no judge results in $E/judge.jsonl (emo_judge runs where the key is)"
    J+=(--judge-results "$E/judge.jsonl")
  fi
  run "qc1-$TAG" "$PYD" -B distill/run/qc_emotion.py judge "${J[@]}" --out "$E/qc1-$TAG" || die "qc_emotion pass 1"
  run "meter-$TAG" "$PYD" -B distill/run/style_meter.py apply --meter "$METER" --jobs "$E/jobs-all.jsonl" --feats "$E/feats.jsonl" \
    --voice "$E/voice.jsonl" --qc "$E/qc1-$TAG/qc-for-meter.jsonl" --out "$E/meter-$TAG.jsonl" || die "style meter"
  run "qc2-$TAG" "$PYD" -B distill/run/qc_emotion.py judge "${J[@]}" --meter "$E/meter-$TAG.jsonl" --out "$E/qc2-$TAG" \
    || die "qc_emotion pass 2"
  cp "$E/qc2-$TAG/qc-emotion.jsonl" "$E/qc.jsonl.tmp" && mv "$E/qc.jsonl.tmp" "$E/qc.jsonl" || die "qc.jsonl"
  [ "$NO_JUDGE" = 1 ] || cp "$E/judge.jsonl" "$E/judge-$TAG.jsonl" || die "judge copy"
  log "qcjudge $TAG: $(tail -n 2 "$E/logs/qc2-$TAG.log" | tr '\n' ' ' | cut -c1-400)"
  ;;
stage2)
  [ -s "$E/qc.jsonl" ] || die "no $E/qc.jsonl"
  if [ ! -s "$E/jobs-e1-stage2.jsonl" ]; then
    run e1-stage2 "$PYD" -B distill/run/emo_pilot.py stage2 --seed-file distill/seed/seed-emo.jsonl --tags "$EMO_TAGS" \
      --out "$E" --jobs "$E/jobs-e1-stage1.jsonl" --qc "$E/qc.jsonl" || die stage2
  fi
  render "$E/jobs-e1-stage2.jsonl" stage2 || die "render stage 2"
  ;;
pack)
  run pack "$PYD" -B distill/run/emo_pilot.py pack --jobs "$E/jobs-e1-stage1.jsonl" "$E/jobs-e1-stage2.jsonl" --qc "$E/qc.jsonl" \
    --arms "$E/arm-choice.json" --render "$E/render" --out "$E/pack" || die pack
  ;;
*) die "unknown step" ;;
esac
log "END load-window emo-e1 $STEP"
