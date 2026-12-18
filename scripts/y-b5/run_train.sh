#!/bin/bash -eu
set -euo pipefail

cd "$(dirname "$0")"
source ../training_common.sh

ENGINE="${ENGINE:-../../build-engine-y/katago}"
PYTHON_DIR="${PYTHON_DIR:-../../python}"
SELFPLAY_SPLIT_AT="${SELFPLAY_SPLIT_AT-16}"
DATA_DIR="${DATA_DIR:-data}"
MODEL_KIND="${MODEL_KIND:-b5c192nbt-fson-rvgl-bnh}"
TRAINING_NAME="${TRAINING_NAME:-y15-main}"
BOARD_SHAPE=y
LR_WARMUP_SAMPLES="${LR_WARMUP_SAMPLES:-250000}"
MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-6000}"
ROUNDS="${ROUNDS:-0}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-}"

training_init "$@"

training_seed_from_checkpoint

SELFPLAY_ARGS=(--split-at)
if [[ -n "$SELFPLAY_SPLIT_AT" ]]; then
    read -r -a SPLIT_BOUNDARIES <<< "$SELFPLAY_SPLIT_AT"
    SELFPLAY_ARGS+=("${SPLIT_BOUNDARIES[@]}")
fi

round=0
while (( ROUNDS == 0 || round < ROUNDS ))
do
    round=$((round + 1))
    training_round_budget

    training_selfplay "${SELFPLAY_ARGS[@]}"

    training_learn_cnn y15
done
