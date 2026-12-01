#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cd -- "$(dirname -- "$(dirname -- "$PWD")")"
claim=claims/pendulum_table1
upstream="$PWD/data/upstream/OrthoReg"
output=${RUN_DIR:-"$claim/logs/local"}
audit="$claim/src/audit_orthoreg.py"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg TQDM_DISABLE=1
unset WANDB_ENTITY

case "${1:-}" in
    --aggregate)
        [[ $# == 1 ]] || exit 2
        exec python "$audit" aggregate "$output"
        ;;
    --fit)
        if [[ $# != 3 ]]; then
            echo "Usage: run.sh --fit {orthoreg|l2|symbolic} SEED" >&2
            exit 2
        fi
        case "$2" in orthoreg|l2|symbolic) arms=("$2") ;; *) exit 2 ;; esac
        case "$3" in [0-4]) seeds=("$3") ;; *) exit 2 ;; esac
        ;;
    "")
        case "${PILOT:-0}" in
            0) arms=(orthoreg l2 symbolic); seeds=(0 1 2 3 4) ;;
            1) arms=(orthoreg); seeds=(0); output=${RUN_DIR:-"$claim/logs/pilot"} ;;
            *) echo "PILOT must be 0 or 1" >&2; exit 2 ;;
        esac
        ;;
    *) echo "Usage: run.sh [--fit ARM SEED | --aggregate]" >&2; exit 2 ;;
esac

if [[ ! -d "$upstream/.git" ]]; then
    echo "Missing pinned OrthoReg checkout. Prepare it with data/fetch.sh before replay." >&2
    exit 1
fi
revision=$(git -C "$upstream" rev-parse HEAD)
if [[ "$revision" != b535dabf44e8993ae75d45bcdeb8dc761eae87c2 ||
      -n "$(git -C "$upstream" status --porcelain --untracked-files=no)" ]]; then
    echo "Replay requires the clean pinned OrthoReg checkout" >&2
    exit 1
fi
export PYTHONPATH="$upstream${PYTHONPATH:+:$PYTHONPATH}"

for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
        fit_dir="$output/$arm/$seed"
        [[ ! -f "$fit_dir/audit.json" ]] || continue
        mkdir -p -- "$fit_dir"
        python -u "$audit" fit "$fit_dir" "$arm" "$seed" "$upstream" "$revision" 2>&1 |
            tee -a "$fit_dir/run.log"
    done
done

if [[ ${#seeds[@]} == 5 ]]; then
    python "$audit" aggregate "$output"
fi
