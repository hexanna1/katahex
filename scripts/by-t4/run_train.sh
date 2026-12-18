#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export RUN_DIR="${RUN_DIR:-$PWD/data}"
export SELFPLAY_CONFIG="$PWD/selfplay.cfg"
export BOARD_SHAPE=bentY
export MODEL_KIND=b4c256h4nbtgraph-fson-silu-rsnh
export TRAINING_NAME=by-t4 EXPORT_PREFIX=by-t4
export MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-10000}"
export SELFPLAY_SPLIT_AT="${SELFPLAY_SPLIT_AT:-7}"
source ../train_transformer.sh "$@"
