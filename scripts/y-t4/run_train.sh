#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export RUN_DIR="${RUN_DIR:-$PWD/data}"
export SELFPLAY_CONFIG="${SELFPLAY_CONFIG:-$PWD/selfplay.cfg}"
export BOARD_SHAPE=y
export MODEL_KIND="${MODEL_KIND:-b4c256h4nbttflrs-y}"
export TRAINING_NAME="${TRAINING_NAME:-y11-t4nbt}"
export EXPORT_PREFIX="${EXPORT_PREFIX:-y-t4nbt}"
export MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-5000}"
export SELFPLAY_SPLIT_AT="${SELFPLAY_SPLIT_AT-16 20 24}"
source ../train_transformer.sh "$@"
