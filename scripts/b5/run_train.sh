#!/bin/bash -eu
set -eu
set -o pipefail

cd "$(dirname "$0")"
source ../training_common.sh

ENGINE="${ENGINE:-../../build-engine/katago}"

PYTHON_DIR="${PYTHON_DIR:-../../python}"
DATA_DIR="${DATA_DIR:-data}"
BOARD_SHAPE=hex
MODEL_KIND="${MODEL_KIND:-b5c192nbt-fson-rvgl-bnh}"
TRAINING_NAME="${TRAINING_NAME:-b5nbt-14}"
LR_WARMUP_SAMPLES="${LR_WARMUP_SAMPLES:-250000}"
MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-4000}"
export PYTHON="${PYTHON:-python3}"
SEED_MODEL="${SEED_MODEL:-}"
SEED_MODEL_NAME="${SEED_MODEL_NAME:-$TRAINING_NAME-seed}"

training_init "$@"

training_seed_from_model

while true
do
    training_round_budget
    training_selfplay --split-at 16

    training_learn_cnn b5nbt-14
done
