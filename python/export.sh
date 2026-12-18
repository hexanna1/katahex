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

mkdir -p "$BASEDIR"/torchmodels_toexport
mkdir -p "$BASEDIR"/torchmodels_toexport_extra
mkdir -p "$BASEDIR"/models_extra
mkdir -p "$BASEDIR"/models

function exportStuff() {
    FROMDIR="$1"
    TODIR="$2"

    #Sort by timestamp so that we process in order of oldest to newest if there are multiple
    while IFS= read -r FILEPATH
    do
        if [ -z "$FILEPATH" ]
        then
            continue
        fi
        # Skip checkpoint directories while the trainer is publishing them.
        if [[ "${FILEPATH: -4}" == ".tmp" ]]
        then
            echo "Skipping tmp file:" "$FILEPATH"
        elif [[ "${FILEPATH: -9}" == ".exported" ]]
        then
            echo "Skipping self tmp file:" "$FILEPATH"
        else
            echo "Found model to export:" "$FILEPATH"
            NAME="$(basename "$FILEPATH")"

            SRC="$BASEDIR"/"$FROMDIR"/"$NAME"
            TMPDST="$BASEDIR"/"$FROMDIR"/"$NAME".exported
            TARGET="$BASEDIR"/"$TODIR"/"$NAME"

            if [ -d "$BASEDIR"/models/"$NAME" ] || [ -d "$BASEDIR"/models_extra/"$NAME" ]
            then
                echo "Model with same name already exists, so skipping:" "$SRC"
            else
                rm -rf "$TMPDST"
                mkdir "$TMPDST"

                set -x
                "$PYTHON" ./export_game_model.py \
                        -checkpoint "$SRC"/model.ckpt \
                        -export-dir "$TMPDST" \
                        -model-name "$NAMEPREFIX""-""$NAME" \
                        -filename-prefix model \
                        -use-swa
                set +x

                # Keep the queued checkpoint until publication without copying its optimizer state.
                ln "$SRC"/model.ckpt "$TMPDST"/model.ckpt
                gzip "$TMPDST"/model.bin

                if [ "$TODIR" = "models" ]
                then
                    mkdir -p "$BASEDIR"/selfplay/"$NAME"/{sgfs,tdata,vdata}
                    cp -f "$TMPDST"/model.bin.gz "$BASEDIR"/.latest.bin.gz
                    mv -f "$BASEDIR"/.latest.bin.gz "$BASEDIR"/latest.bin.gz
                fi

                mv "$TMPDST" "$TARGET"
                rm -r "$SRC"
                echo "Done exporting:" "$NAME" "to" "$TARGET"
            fi
        fi
    done < <("$PYTHON" - "$BASEDIR"/"$FROMDIR" <<'PY'
import os
import sys

base = sys.argv[1]
if not os.path.isdir(base):
    sys.exit(0)

paths = [os.path.join(base, name) for name in os.listdir(base)]
paths.sort(key=lambda path: os.path.getmtime(path))
for path in paths:
    print(path)
PY
    )
}

exportStuff "torchmodels_toexport" "models"
exportStuff "torchmodels_toexport_extra" "models_extra"

exit 0
}
