#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "Choose register, free, or choice." >&2
    exit 2
fi
stage=$1
overlay=$(cd -- "$(dirname -- "$0")" && pwd -P)
args=( "$stage" --archive "${CONTENT_ARCHIVE:?mount the original ZIP read-only}"
       --kit "${CONTENT_KIT:?extracted verified source kit}"
       --package-sha256 "${CONTENT_PACKAGE_SHA:?external ZIP digest}"
       --issue-sha256 "${CONTENT_ISSUE_SHA:?external ISSUE digest}"
       --book-sha256 "${CONTENT_BOOK_SHA:?external run-book digest}" )
case "$stage" in
    register) args+=( --out "${CONTENT_OUT:?new CPU registration directory}" ) ;;
    free|choice)
        args+=( --job "${CONTENT_JOB:?current physical root}" --expected-uuid "${CONTENT_EXPECTED_UUID:?current qualified CUDA UUID}"
                --row-sha256 "${CONTENT_ROW_SHA:?current original RESERVED row digest}"
                --lease-sha256 "${CONTENT_LEASE_SHA:?owner-witnessed physical lease file digest}" --model /models/gemma )
        if [[ $stage == choice ]]; then
            args+=( --free-sha256 "${CONTENT_FREE_SHA:?owner-witnessed free/complete.json digest}" )
        fi ;;
    *) echo "Unknown stage." >&2; exit 2 ;;
esac
exec "${CONTENT_PYTHON:-python3}" -I -B "$overlay/content_ticket.py" "${args[@]}"
