# Shared launcher operations; recipes own model settings and training budgets.
source "$(dirname "${BASH_SOURCE[0]}")/training_output.sh"

training_absolute_paths() {
    local name value
    for name in RUN_DIR DATA_DIR TMP_DIR ENGINE PYTHON_DIR SELFPLAY_CONFIG INITIAL_CHECKPOINT SOURCE_CHECKPOINT SEED_MODEL
    do
        value="${!name:-}"
        if [[ -n "$value" && "$value" != /* ]]; then
            export "$name=$PWD/$value"
        fi
    done
    # Bare interpreter names use PATH; interpreter paths follow the run directory.
    value="${PYTHON:-}"
    if [[ "$value" == */* && "$value" != /* ]]; then
        export PYTHON="$PWD/$value"
    fi
}

training_init() {
    TMP_DIR="${TMP_DIR:-$DATA_DIR/ktmp}"
    TRAIN_DEVICE="${TRAIN_DEVICE:-auto}"
    CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    BATCH_SIZE="${BATCH_SIZE:-64}"
    SHUFFLE_THREADS="${SHUFFLE_THREADS:-8}"
    SHUFFLE_MIN_ROWS="${SHUFFLE_MIN_ROWS:-60000}"
    SHUFFLE_EXPAND_WINDOW_PER_ROW="${SHUFFLE_EXPAND_WINDOW_PER_ROW:-0.4}"
    SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-}"
    LR_SCALE="${LR_SCALE:-}"
    LR_SCALE_SCHEDULE="${LR_SCALE_SCHEDULE:-}"
    SKIP_SELFPLAY_ONCE="${SKIP_SELFPLAY_ONCE:-0}"
    INITIAL_CHECKPOINT="${INITIAL_CHECKPOINT:-}"
    training_lr_args
    SELFPLAY_CONFIG="${SELFPLAY_CONFIG:-$PWD/selfplay.cfg}"
    POS_LEN="${POS_LEN:-$(sed -nE 's/^[[:space:]]*dataBoardLen[[:space:]]*=[[:space:]]*([0-9]+).*/\1/p' "$SELFPLAY_CONFIG")}"
    training_absolute_paths
    if [[ "${TRAIN_RUN_LOCK_PID:-}" != "$$" ]]; then
        exec "${PYTHON:-python3}" "$PYTHON_DIR/run_guard.py" "$DATA_DIR" "$PWD/run_train.sh" "$@"
    fi
    mkdir -p "$DATA_DIR/selfplay" "$DATA_DIR/models" "$TMP_DIR"
    DATA_DIR_ABS="$(cd "$DATA_DIR" && pwd)"
    TMP_DIR_ABS="$(cd "$TMP_DIR" && pwd)"

    if [ -n "$INITIAL_CHECKPOINT" ]
    then
        if [ ! -f "$INITIAL_CHECKPOINT" ]
        then
            echo "Initial checkpoint not found: $INITIAL_CHECKPOINT"
            exit 1
        fi
        INITIAL_CHECKPOINT="$(cd "$(dirname "$INITIAL_CHECKPOINT")" && pwd)/$(basename "$INITIAL_CHECKPOINT")"
    fi
}

training_lr_args() {
    LR_ARGS=(-lr-scale-auto)
    if [[ -n "$LR_SCALE_SCHEDULE" ]]; then LR_ARGS=(-lr-scale-schedule "$LR_SCALE_SCHEDULE"); fi
    if [[ -n "$LR_SCALE" ]]; then LR_ARGS=(-lr-scale "$LR_SCALE"); fi
}

training_round_budget() {
    local current
    current=$("${PYTHON:-python3}" - "$DATA_DIR_ABS/train/$TRAINING_NAME/checkpoint.ckpt" "$INITIAL_CHECKPOINT" <<'PY'
import sys, torch
from pathlib import Path
path = Path(sys.argv[1])
if not path.exists() and sys.argv[2]:
    path = Path(sys.argv[2])
print(torch.load(path, map_location='cpu', weights_only=False)['train_state']['global_step_samples'] if path.exists() else 0)
PY
)
    ROUND_GAMES="${MAX_GAMES_TOTAL:-8000}"
    ROUND_SAMPLES="${SAMPLES_PER_EPOCH:-250000}"
    if (( current < 1000000 )); then
        ROUND_GAMES=$(((ROUND_GAMES * 2 + 4) / 5))
        ROUND_SAMPLES=$(((ROUND_SAMPLES * 2 + 4) / 5))
    fi
    ROUND_SAMPLES=$(((ROUND_SAMPLES + BATCH_SIZE - 1) / BATCH_SIZE * BATCH_SIZE))
}

training_selfplay() {
    local progress="$DATA_DIR_ABS/selfplay-progress"
    local skip="$SKIP_SELFPLAY_ONCE" status=0
    SKIP_SELFPLAY_ONCE=0
    if [[ "$skip" == 1 && ! -d "$progress" ]]; then
        echo "Skipping self-play once; using existing self-play data."
        return 0
    fi
    if [[ ! -x "$ENGINE" ]]; then
        echo "Selfplay engine not found or not executable: $ENGINE" >&2
        echo "Set ENGINE to a build that supports selfplay draining." >&2
        return 1
    fi
    run_stage selfplay env CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" "${PYTHON:-python3}" "$PYTHON_DIR/grouped_selfplay.py" \
        --engine "$ENGINE" --models-dir "$DATA_DIR_ABS/models" --config "$SELFPLAY_CONFIG" \
        --output-dir "$DATA_DIR_ABS/selfplay" --games "$ROUND_GAMES" --board-shape "$BOARD_SHAPE" \
        --resume-dir "$progress" --run-data "$DATA_DIR_ABS" "$@" || status=$?
    if [[ "$status" == 75 ]]; then
        exit 0
    fi
    return "$status"
}

# Call under the data-directory lock; the sibling temporary file shares its filesystem.
training_copy_file() (
    local source="$1" destination="$2" temporary="$2.tmp"
    trap 'rm -f "$temporary"' EXIT
    cp "$source" "$temporary" || return
    mv -f "$temporary" "$destination"
)

training_seed_from_checkpoint() {
    if [[ -n "${INITIAL_CHECKPOINT:-}" || -z "${SOURCE_CHECKPOINT:-}" ||
          -f "$DATA_DIR_ABS/train/$TRAINING_NAME/checkpoint.ckpt" ]]; then
        return 0
    fi

    INITIAL_CHECKPOINT="$DATA_DIR_ABS/seed-checkpoint.ckpt"
    if [[ ! -f "$INITIAL_CHECKPOINT" ]]; then
        training_copy_file "$SOURCE_CHECKPOINT" "$INITIAL_CHECKPOINT" || return
    fi

    (
        local model_dir="$DATA_DIR_ABS/models/seed"
        if [[ ! -f "$model_dir/model.bin.gz" ]]; then
            # The engine scans model directories recursively, so export outside them.
            local staging="$DATA_DIR_ABS/.seed-export" file
            trap 'rm -rf "$staging"' EXIT
            mkdir -p "$staging" "$model_dir" || return
            run_stage seed-export "${PYTHON:-python3}" "$PYTHON_DIR/export_game_model.py" \
                -checkpoint "$INITIAL_CHECKPOINT" -use-swa \
                -export-dir "$staging" -model-name "$TRAINING_NAME-seed" -filename-prefix model || return
            gzip -f "$staging/model.bin" || return
            for file in log.txt metadata.json model.bin.gz; do
                training_copy_file "$staging/$file" "$model_dir/$file" || return
            done
        fi
        training_copy_file "$model_dir/model.bin.gz" "$DATA_DIR_ABS/latest.bin.gz"
    )
}

training_seed_from_model() {
    if [ -f "$SEED_MODEL" ] && [ ! -f "$DATA_DIR"/models/"$SEED_MODEL_NAME"/model.bin.gz ]
    then
        mkdir -p "$DATA_DIR"/models/"$SEED_MODEL_NAME"
        training_copy_file "$SEED_MODEL" "$DATA_DIR"/models/"$SEED_MODEL_NAME"/model.bin.gz
    fi
}

# Run from the recipe directory after selfplay. The caller supplies optimizer flags.
training_learn() (
    local prefix="$1"
    shift
    cd "$PYTHON_DIR"
    local shuffle_args=(
        "$DATA_DIR_ABS" "$TMP_DIR_ABS" "$SHUFFLE_THREADS"
        -expand-window-per-row "$SHUFFLE_EXPAND_WINDOW_PER_ROW" -min-rows "$SHUFFLE_MIN_ROWS"
    )
    if [[ -f "$DATA_DIR_ABS/selfplay_summary.json" ]]; then
        shuffle_args+=(-summary-file "$DATA_DIR_ABS/selfplay_summary.json")
    fi
    run_stage shuffle bash shuffle.sh "${shuffle_args[@]}"

    if [[ ! -f "$DATA_DIR_ABS/shuffleddata/current/train.json" ]]; then
        echo "Not enough shuffled rows yet; returning to self-play."
        exit 0
    fi

    local train_args=(
        "$DATA_DIR_ABS" "$TRAINING_NAME" "$MODEL_KIND" "$BATCH_SIZE" main
        "$@" -samples-per-epoch "$ROUND_SAMPLES" -quit-if-no-data
    )
    if [[ -n "$INITIAL_CHECKPOINT" ]]; then
        train_args+=(-initial-checkpoint "$INITIAL_CHECKPOINT")
    fi
    run_stage train env POS_LEN="$POS_LEN" BOARD_SHAPE="$BOARD_SHAPE" CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" TRAIN_DEVICE="$TRAIN_DEVICE" bash train.sh "${train_args[@]}"
    run_stage export env CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" bash export.sh "$prefix" "$DATA_DIR_ABS"
)

training_learn_cnn() {
    training_learn "$1" "${LR_ARGS[@]}" -lr-warmup-samples "$LR_WARMUP_SAMPLES"
}
