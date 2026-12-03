# B receiver oracle-slot diagnostic

Run O before S. Each invocation starts a fresh B receiver at the original seed. The owner supplies a fresh directory and a distinct run name. The physical control keeps the original training plan (51c6faef…), captured cache index (64b77580…), 12,288 MiB allocator reserve and 43,560 MiB expert cache. The ordinary B implementation supplies the 30-layer frozen receiver, W4A4 STE, combined language correction, batched experts, fused QDQ, full-vocabulary loss and FP32 AdamW. The owner assembles the frozen campaign beside this directory as `channels/` and four pinned operator files as `ops/`.

```sh
python -B oracle/oracle_train.py --condition O --out "$O" -- \
  --arm B --run "$O_RUN" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --index "$INDEX" --index-sha256 "$INDEX_SHA" --model "$MODEL" --train "$TRAIN" \
  --pilot "$PILOT" --sender "$SENDER" --decoder "$DECODER" \
  --transformers-wheel "$TRAINING_WHEEL" --reserve-mib 12288 --expert-cache-mib 43560 --stop-after 300

python -B oracle/oracle_train.py --condition S --out "$S" \
  --prior-o "$O/complete.json" --prior-o-sha256 "$O_RECEIPT_SHA" -- \
  --arm B --run "$S_RUN" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --index "$INDEX" --index-sha256 "$INDEX_SHA" --model "$MODEL" --train "$TRAIN" \
  --pilot "$PILOT" --sender "$SENDER" --decoder "$DECODER" \
  --transformers-wheel "$TRAINING_WHEEL" --reserve-mib 12288 --expert-cache-mib 43560 --stop-after 300
```

The owner takes the actual paths, wheel setting and physical identity from the original B dispatch. An environment already using the frozen receiver wheel may use the original invocation's wheel setting. S checks O's external receipt SHA, original checkpoint, cache, registered runtime, GPU UUID and software sources before accepting the comparison. Physical access and the time limit remain with the assigned operator. A different deployment requires its own allocation, time and return evidence.

## Intervention and readout

The original blind tokens, target, training teacher and unrelated-anchor inputs stay bound to their original capture. O replaces the eight sender slots for the paired current question with the physical member's captured L24/L30 final-position states, alternating four times. S takes those same states from a different registered pair of the same class and keeps the physical member ordinal. The 1,800 fit pairs actually presented up to step 300 and the 72 held-out pairs form independent permutation pools. Within each class, order by SHA256 of the JSON tuple (seed, split, class, pair ID), breaking ties by ID, then rotate by one. Labels never enter this permutation. Each physical member gets one positive FP64 ratio of the original sender-slot RMS to its selected teacher-slot RMS. The scaled eight slots are cast to BF16 once. The output records each source event, UID, layer hash, before/after RMS and actual delivered slot hash.

Each of 300 updates takes six pairs and four registered unrelated anchors. Steps 1–50 use the original local objective. Steps 51–300 use the original behavior objective and anchor KL. The 72 fit-external calibration pairs run matched and swapped for both members after updates 50 and 300. Their four actual slot reads per pair carry the physical source member, source UID, wire hash, last physical query position and five layers. The donor-gold/target string is never supplied as part of the blind question. Each unrelated anchor reads the untouched ordinary sender wire in the original batch order.

Steps 151–300 comprise 900 distinct paired opportunities and 1,800 physical answers. The unmodified objective's full-vocabulary two-member mean CE is recorded per pair, then averaged across the 900 pairs. Strict R or W requires both true candidate margins to be positive or both negative. A tied member makes the pair a tie. A mixed pair contributes to neither R nor W. A two-sided exact binomial test uses R and W; with zero decisive pairs its p value is undefined. Positive requires CE < .55, R/(R+W) ≥ .70 and p < 1e-6. Negative requires CE ≥ .66 and p > .05. Other complete windows are partial. Missing observations retain their original denominator. A positive S is a failed shuffled control. An O without S supports a conditional receiver-capacity interpretation. The held-out 72-way coupled strict-flip measurement is separate from the 900-pair training-window readout.

On the first actual pair of steps 1, 50, 100, 200 and 300, both members' pre-update, last-query merge-fp32 emits the external mass for each head, the BF16 effective gate, its product with the mass, and the norm ratio of the external-minus-self state to the self state. Zero self norms are recorded as missing ratios. The same real partition returns the observed external state. No extra model forward is used for this measurement.

## Return and time budget

Each fresh directory contains `started.json`, `mapping.json`, `slot-sources.jsonl`, `calibration-reads.jsonl`, `attention.jsonl`, and the ordinary `training/` steps, early proofs, calibrations, numbered checkpoints and device summary. Its `complete.json` binds the physical reads, original training terminal, last checkpoint and the result. A stop or failure retains intermediate files. To read a partial physical directory run the command below. A complete window can still have `settled_diagnostic=false` if the full return is missing.

```sh
python -B oracle/oracle_score.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --training "$O/training" --out "$NEW_WINDOW_JSON"
```

Per arm, the original workload is 4,800 update forwards plus 576 held-out forwards, all with the same frozen receiver. Retained VJPs at updates 1, 2 and 51, native model and cache verification, eight checkpoints, cold load, cache reads and durable return take additional time. On the original paid GPU1, B measured 20.91 s at step 51 with proof and 3.46/3.25/3.31 s at ordinary steps 52–54. Applying their mean only to the 249 ordinary behavior updates, then adding step 51, gives 852.57 s for that subset. The 50 local updates, calibration, setup, I/O and teardown must still fit. This estimate does not qualify a 25-minute reservation or predict a Spark duration.

For a local synthetic regression, run `python -B oracle/check_oracle.py --out NEW.json` with the frozen Transformers 5.22.2 CPU environment. The ordinary dual-arm fixture uses independently registered non-overlapping public training and calibration families, a dense width-16 30-layer model, and two optimizer updates per arm. These CPU results carry `scope=cpu_fixture` and never enter the physical scientific classification.
