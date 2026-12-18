#!/bin/bash -eu
set -eu
set -o pipefail
{
#Shuffles and copies selfplay training from selfplay/ to shuffleddata/current/
#Should be run periodically.

if [[ $# -lt 3 ]]
then
    echo "Usage: $0 BASEDIR TMPDIR NTHREADS"
    echo "Currently expects to be run from within the 'python' directory of the KataGo repo, or otherwise in the same dir as shuffle.py."
    echo "BASEDIR containing selfplay data and models and related directories"
    echo "TMPDIR scratch space, ideally on fast local disk, unique to this loop"
    echo "NTHREADS number of parallel threads/processes to use in shuffle"
    exit 0
fi
BASEDIR="$1"
shift
TMPDIR="$1"
shift
NTHREADS="$1"
shift
PYTHON="${PYTHON:-python3}"
if [[ -f "$BASEDIR/selfplay_row_offset.txt" ]]; then
    set -- -add-to-data-rows "$(cat "$BASEDIR/selfplay_row_offset.txt")" "$@"
fi

#------------------------------------------------------------------------------

OUTDIR=$(date "+%Y%m%d-%H%M%S")
OUTDIRTRAIN=$OUTDIR/train

mkdir -p "$BASEDIR"/shuffleddata/$OUTDIR
mkdir -p "$TMPDIR"/train

echo "Beginning shuffle at" $(date "+%Y-%m-%d %H:%M:%S")

(
    time "$PYTHON" ./shuffle.py \
         "$BASEDIR"/selfplay/ \
         -expand-window-per-row "${SHUFFLE_EXPAND_WINDOW_PER_ROW:-0.4}" \
         -taper-window-exponent 0.65 \
         -out-dir "$BASEDIR"/shuffleddata/$OUTDIRTRAIN \
         -out-tmp-dir "$TMPDIR"/train \
         -approx-rows-per-out-file 10000 \
         -num-processes "$NTHREADS" \
         -exclude-qvalues \
         -min-rows "${SHUFFLE_MIN_ROWS:-60000}" \
         -keep-target-rows 2100000 \
         "$@" \
         2>&1 | tee "$BASEDIR"/shuffleddata/$OUTDIR/outtrain.txt
)

# Publish the new shuffle without a gap for readers of current.
"$PYTHON" - "$BASEDIR/shuffleddata" "$OUTDIR" <<'PY'
from pathlib import Path
import sys

directory = Path(sys.argv[1])
temporary = directory / "current_tmp"
temporary.unlink(missing_ok=True)
temporary.symlink_to(sys.argv[2], target_is_directory=True)
temporary.replace(directory / "current")
PY



# CLEANUP ---------------------------------------------------------------

#Among shuffled dirs older than 2 hours, remove all but the most recent 5 of them.
#This should be VERY conservative and allow plenty of time for the training to switch
#to newer ones as they get generated.
echo "Cleaning up any old dirs"
"$PYTHON" - "$BASEDIR"/shuffleddata <<'PY'
import os
import shutil
import sys
import time

base = sys.argv[1]
cutoff = time.time() - 120 * 60
old_dirs = []
for name in os.listdir(base):
    path = os.path.join(base, name)
    if os.path.islink(path) or not os.path.isdir(path):
        continue
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        continue
    if mtime < cutoff:
        old_dirs.append((name, path))

old_dirs.sort()
for _, path in old_dirs[:-5]:
    shutil.rmtree(path)
PY

echo "Finished shuffle at" $(date "+%Y-%m-%d %H:%M:%S")
#Make a little space between shuffles
echo ""
echo ""

exit 0
}
