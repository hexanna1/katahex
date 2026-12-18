#!/bin/bash -eu
set -eu
set -o pipefail
{
# Export PyTorch checkpoints to engine models, using averaged weights.
if [[ $# -ne 2 ]]
then
    echo "Usage: $0 NAMEPREFIX BASEDIR"
    exit 1
fi
NAMEPREFIX="$1"
BASEDIR="$2"
PYTHON="${PYTHON:-python3}"

#------------------------------------------------------------------------------

function exportStuff() {
    local FROMDIR="$1" TODIR="$2"
    [[ -e "$BASEDIR/$FROMDIR" ]] || return 0

    # List complete queue entries oldest first. pipefail propagates scan errors.
    "$PYTHON" - "$BASEDIR/$FROMDIR" <<'PY' | while IFS= read -r -d '' NAME
import os
import sys

with os.scandir(sys.argv[1]) as entries:
    models = [entry for entry in entries if not entry.name.endswith((".tmp", ".exported")) and entry.is_dir()]
for model in sorted(models, key=lambda entry: entry.stat().st_mtime_ns):
    print(model.name, end="\0")
PY
    do
        SRC="$BASEDIR/$FROMDIR/$NAME"
        TMPDST="$SRC.exported"
        TARGET="$BASEDIR/$TODIR/$NAME"

        if [ -d "$BASEDIR"/models/"$NAME" ] || [ -d "$BASEDIR"/models_extra/"$NAME" ]
        then
            echo "Model with same name already exists, so skipping:" "$SRC"
        else
            rm -rf "$TMPDST"
            mkdir -p "$BASEDIR/$TODIR"
            mkdir "$TMPDST"

            set -x
            "$PYTHON" ./export_game_model.py \
                    -checkpoint "$SRC"/model.ckpt \
                    -export-dir "$TMPDST" \
                    -model-name "$NAMEPREFIX-$NAME" \
                    -filename-prefix model \
                    -use-swa
            set +x

            # Keep the queued checkpoint until publication without copying its optimizer state.
            ln "$SRC"/model.ckpt "$TMPDST"/model.ckpt
            gzip "$TMPDST"/model.bin

            if [ "$TODIR" = "models" ]
            then
                mkdir -p "$BASEDIR"/selfplay/"$NAME"/{sgfs,tdata}
                cp -f "$TMPDST"/model.bin.gz "$BASEDIR"/.latest.bin.gz
                mv -f "$BASEDIR"/.latest.bin.gz "$BASEDIR"/latest.bin.gz
            fi

            mv "$TMPDST" "$TARGET"
            rm -r "$SRC"
            echo "Done exporting:" "$NAME" "to" "$TARGET"
        fi
    done
}

exportStuff "torchmodels_toexport" "models"
exportStuff "torchmodels_toexport_extra" "models_extra"

exit 0
}
