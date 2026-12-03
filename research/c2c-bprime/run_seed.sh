#!/usr/bin/env bash
# Run one admitted, full B′ seed using the existing B1 environment and evidence.
set -euo pipefail
if [[ $# != 2 || ! "$1" =~ ^(42|43|44)$ ]]; then
  echo 'usage: bash run_seed.sh {42|43|44} NEW_OUTPUT_DIRECTORY' >&2
  exit 2
fi
seed=$1
out=$2
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
operator=$(cd -- "$here/../.." && pwd -P)

required=(ALPHA_PY BPRIME_MANIFEST_SHA UPSTREAM RX TX ALPHA_SHA
          A0 A0_SHA A0_BASE_ENV A0_MATCH_ENV A1_SELECTION A1_SELECTION_SHA
          A1_SCORE A1_SCORE_SHA A1_FIT_JSON A1_FIT_JSON_SHA
          AUX_PARQUET MICROBATCH PANEL PANEL_PLAN_SHA)
for key in "${required[@]}"; do
  if [[ -z "${!key:-}" ]]; then
    echo "missing: $key" >&2
    exit 2
  fi
done

"$ALPHA_PY" -I -B "$here/verify_release.py" --operator "$operator" --manifest-sha256 "$BPRIME_MANIFEST_SHA"
mkdir -- "$out"
common=(--operator "$operator" --upstream "$UPSTREAM" --receiver "$RX" --sender "$TX"
        --alpha-sha256 "$ALPHA_SHA" --a0 "$A0" --a0-sha256 "$A0_SHA"
        --a0-evaluations "$A0_BASE_ENV" "$A0_MATCH_ENV"
        --decision "$A1_SELECTION" "$A1_SELECTION_SHA" --decision "$A1_SCORE" "$A1_SCORE_SHA"
        --seed "$seed")
"$ALPHA_PY" -B "$here/bprime_run.py" fit "${common[@]}" \
    --parquet "$AUX_PARQUET" --a1-fit "$A1_FIT_JSON" --a1-fit-sha256 "$A1_FIT_JSON_SHA" \
    --microbatch "$MICROBATCH" --out "$out/fit" > "$out/fit.log" 2>&1
fit_sha=$("$ALPHA_PY" -I -B -c 'from pathlib import Path; import json, sys; print(json.loads(Path(sys.argv[1]).read_bytes())["fit_sha256"])' "$out/fit/fit.json")
"$ALPHA_PY" -B "$here/bprime_run.py" eval "${common[@]}" \
    --panel "$PANEL" --plan-sha256 "$PANEL_PLAN_SHA" \
    --fit "$out/fit" --fit-sha256 "$fit_sha" --out "$out/eval" > "$out/eval.log" 2>&1
echo "$out/eval/complete.json"
