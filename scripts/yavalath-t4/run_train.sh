#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export RUN_DIR="${RUN_DIR:-$PWD/data}"
export SELFPLAY_CONFIG="$PWD/selfplay.cfg"
export BOARD_SHAPE=yavalath
export MODEL_KIND=b4c256h4nbttflrs-yavalath
export TRAINING_NAME=yavalath5-t4 EXPORT_PREFIX=yavalath-t4
export MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-11000}"
source ../train_transformer.sh "$@"
