#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "Choose one stage: register, freeze, teacher, receive, score" >&2
    exit 2
fi
stage=$1
package_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
args=("$stage" --data "$package_dir/data" --assets "$package_dir/tokenizer" --source-kit "${TWOQ_KIT:?set the extracted original source-kit directory}")
case "$stage" in
  register)
    args+=(--out "${TWOQ_OUT:?choose a new offline registration directory}")
    ;;
  freeze|teacher|receive|score)
    args+=(--book "$package_dir/run-book.json" --book-sha256 "${TWOQ_BOOK_SHA:?use the external book digest}"
           --package-sha256 "${TWOQ_PACKAGE_SHA:?use the external ZIP digest}"
           --job "${TWOQ_JOB:?set physical or returned job directory}" --reservation-sha256 "${TWOQ_RESERVATION_SHA:?use the RESERVED line digest}")
    if [[ "$stage" == score ]]; then
        args+=(--key "${TWOQ_KEY:?set the separately held offline answer key}" --out "${TWOQ_OUT:?choose a fresh scoring directory}")
    else
        args+=(--model /models/gemma --expected-uuid "${TWOQ_EXPECTED_UUID:?set the qualified physical UUID}")
    fi
    if [[ "$stage" == freeze ]]; then
        args+=(--sender /inputs/sender-update.pt --plan "$package_dir/public/stage1.json")
    fi
    if [[ "$stage" != freeze ]]; then
        args+=(--freeze-sha256 "${TWOQ_FREEZE_SHA:?set the externally witnessed freeze completion SHA}")
    fi
    if [[ "$stage" == receive || "$stage" == score ]]; then
        args+=(--teacher-sha256 "${TWOQ_TEACHER_SHA:?set the externally witnessed teacher completion SHA}")
    fi
    if [[ "$stage" == receive ]]; then
        args+=(--plan "$package_dir/public/stage1.json" --train "$package_dir/public/train-raw.zip"
               --index /original/stage1-full-01/tasks/bind/result/cache-index.json --o /return/O/result --s /return/S/result
               --pilot /inputs/pilot-01.json --decoder /tools/reference_decoder.py --transformers-wheel /wheels/transformers-5.22.2-py3-none-any.whl)
    fi
    if [[ "$stage" == score ]]; then
        args+=(--receive-sha256 "${TWOQ_RECEIVE_SHA:?set the externally witnessed receiver completion SHA}")
    fi
    ;;
  *) echo "Unknown stage" >&2; exit 2 ;;
esac
exec "${TWOQ_PYTHON:-python3}" -B "$package_dir/two_question.py" "${args[@]}"
