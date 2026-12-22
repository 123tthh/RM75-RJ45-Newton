#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ckpt=${1:?checkpoint path}
prefix=${2:?output prefix}
seed=${3:-123}
extra=("${@:4}")
mkdir -p "$(dirname "$prefix")"
for mode in touch blind feed; do
    flags=()
    if [[ "$mode" == blind ]]; then flags+=(--blind); fi
    if [[ "$mode" == feed ]]; then flags+=(--feed-only); fi
    ./run.sh touch --evaluate --envs 128 "${extra[@]}" --checkpoint "$ckpt" --out "${prefix}_$mode" --seed "$seed" "${flags[@]}" >"${prefix}_$mode.log" 2>&1 &
    ids+=("$!")
done
for pid in "${ids[@]}"; do wait "$pid"; done
tail -n 1 "${prefix}"_{touch,blind,feed}.log
