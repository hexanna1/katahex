# KataHex

A Hex, Y, Bent-Y and Yavalath engine and selfplay trainer based on
[KataGomo](https://github.com/hzyhhzy/KataGomo) and
[KataGo](https://github.com/lightvector/KataGo). It supports compact CNN and
transformer models, GTP analysis, batched selfplay, and PyTorch training on
macOS and Linux.

Hex connects opposite sides. Y and Bent-Y connect all three sides. Bent-Y
uses a graph board with three interior vertices of degree five. In Yavalath,
four in a row wins and exactly three loses unless the move also makes four.

## Build

Run `bash scripts/build_engine.sh` for Hex or
`bash scripts/build_engine.sh y` for the Y family. They produce
`build-engine/katago` and `build-engine-y/katago`, respectively.

For CUDA, run `USE_BACKEND=CUDA bash scripts/build_engine.sh`.

Each executable defaults to its game family. `boardShape` selects `hex`, `y`,
`bentY`, or `yavalath` explicitly when needed.

`batchrawnn` provides batched raw-network evaluation of JSON-lines position requests.

## Training

Replay shuffling requires NumPy and psutil in the Python environment used by
the launcher. The learner also requires PyTorch.

The maintained recipes cycle through selfplay, replay shuffling, training,
and model export. They train across board sizes with a weighted curriculum and
support continuation from checkpoints. Warmup and learning-rate schedules
follow the checkpoint's total sample count.

Use [export_game_model.py](python/export_game_model.py) for game checkpoints.
[export_model_pytorch.py](python/export_model_pytorch.py) exports Go models.

See [`scripts/`](scripts/) for run launchers and selfplay configs, and
[`python/`](python/) for training and optimizer code.
