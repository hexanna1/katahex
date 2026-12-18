#!/bin/bash -eu
set -euo pipefail

cd "$(dirname "$0")"
source ../training_common.sh

ENGINE="${ENGINE:-../../build-engine-y/katago}"
PYTHON_DIR="${PYTHON_DIR:-../../python}"
DATA_DIR="${DATA_DIR:-data}"
BOARD_SHAPE=y
MODEL_KIND="${MODEL_KIND:-b10c256nbt-fson-rvgl-bnh}"
TRAINING_NAME="${TRAINING_NAME:-y24-main}"
LR_WARMUP_SAMPLES="${LR_WARMUP_SAMPLES:-250000}"
MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-6000}"
ROUNDS="${ROUNDS:-0}"
SEED_MODEL="${SEED_MODEL:-}"
SEED_MODEL_NAME="${SEED_MODEL_NAME:-$TRAINING_NAME-seed}"

training_init "$@"

training_seed_from_model

round=0
while (( ROUNDS == 0 || round < ROUNDS ))
do
    round=$((round + 1))
    training_round_budget

    if [ ! -x "$ENGINE" ]
    then
        echo "Engine not found or not executable: $ENGINE"
        echo "Set ENGINE=/path/to/katago, or build ../../build-engine-y/katago."
        exit 1
    fi
    if [ "$SKIP_SELFPLAY_ONCE" = "1" ]
    then
        echo "Skipping self-play once; using existing self-play data."
        SKIP_SELFPLAY_ONCE=0
    else
        run_stage selfplay env CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" "$ENGINE" selfplay \
            -models-dir "$DATA_DIR"/models \
            -config "$SELFPLAY_CONFIG" -override-config "boardShape=y" \
            -output-dir "$DATA_DIR"/selfplay \
            -max-games-total "$ROUND_GAMES"
    fi

    training_learn_cnn y24
done
