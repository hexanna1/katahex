#!/bin/bash -eu
set -euo pipefail

# Source from a run launcher with its recipe and working directory set.
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPTS_DIR/training_common.sh"

ENGINE="${ENGINE:-$SCRIPTS_DIR/../build-engine-y/katago}"
RUN_DIR="${RUN_DIR:-data}"
ROUNDS="${ROUNDS:-0}"
SELFPLAY_OVERRIDES="${SELFPLAY_OVERRIDES:-boardShape=$BOARD_SHAPE}"
SELFPLAY_SPLIT_AT="${SELFPLAY_SPLIT_AT-}"
PYTHON_DIR="${PYTHON_DIR:-$SCRIPTS_DIR/../python}"
DATA_DIR="${DATA_DIR:-$RUN_DIR}"
MUON_WEIGHT_DECAY="${MUON_WEIGHT_DECAY-}"
MUON_WARMUP_SAMPLES="${MUON_WARMUP_SAMPLES:-250000}"
GNORM_CLIP_SCALE="${GNORM_CLIP_SCALE:-8}"
SWA_PERIOD_SAMPLES="${SWA_PERIOD_SAMPLES:-25000}"
SWA_SCALE="${SWA_SCALE:-4}"

training_init "$@"

training_seed_from_checkpoint

OPTIMIZER_ARGS=(
    -use-muon "${LR_ARGS[@]}"
    -muon-warmup-samples "$MUON_WARMUP_SAMPLES"
    -gnorm-clip-scale "$GNORM_CLIP_SCALE"
    -swa-period-samples "$SWA_PERIOD_SAMPLES"
    -swa-scale "$SWA_SCALE"
)
if [[ -n "$MUON_WEIGHT_DECAY" ]]; then
    OPTIMIZER_ARGS+=(-muon-weight-decay "$MUON_WEIGHT_DECAY")
fi

SELFPLAY_ARGS=(--override-config "$SELFPLAY_OVERRIDES")
if [[ -n "$SELFPLAY_SPLIT_AT" ]]; then
    read -r -a SPLIT_BOUNDARIES <<< "$SELFPLAY_SPLIT_AT"
    SELFPLAY_ARGS+=(--split-at "${SPLIT_BOUNDARIES[@]}")
fi

round=0
while (( ROUNDS == 0 || round < ROUNDS ))
do
    round=$((round + 1))
    training_round_budget

    training_selfplay "${SELFPLAY_ARGS[@]}"

    training_learn "$EXPORT_PREFIX" "${OPTIMIZER_ARGS[@]}"
done
