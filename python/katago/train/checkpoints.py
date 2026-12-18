"""Training checkpoint rotation and publication to the export queue."""

import logging
import os
import shutil
import tempfile


def _previous_paths(traindir):
    return [os.path.join(traindir, f"checkpoint_prev{i}.ckpt") for i in range(4)]


def select_checkpoint(traindir, initial_checkpoint, *, always_initial=False):
    """Return the checkpoint to load and whether it starts a new run."""
    if not always_initial:
        current = os.path.join(traindir, "checkpoint.ckpt")
        if os.path.exists(current):
            return current, False
        logging.info("No preexisting checkpoint found at: " + current)
        for path in _previous_paths(traindir):
            if os.path.exists(path):
                raise Exception(f"No preexisting checkpoint found, but {path} exists, something is wrong with the training dir")
        if initial_checkpoint is None:
            return None, False

    if not os.path.exists(initial_checkpoint):
        raise Exception(f"No preexisting checkpoint found, initial checkpoint provided is invalid: {initial_checkpoint}")
    logging.info(f"Using initial checkpoint: {initial_checkpoint}")
    return initial_checkpoint, True


def save_latest(traindir, state):
    import torch

    current = os.path.join(traindir, "checkpoint.ckpt")
    logging.info("Saving checkpoint: " + current)
    previous = _previous_paths(traindir)
    # Finish both writes before displacing any saved checkpoint.
    with tempfile.TemporaryDirectory(dir=traindir, suffix=".tmp") as staging:
        pending = os.path.join(staging, "checkpoint.ckpt.tmp")
        torch.save(state, pending)
        if os.path.exists(current):
            backup = os.path.join(staging, "checkpoint_prev0.ckpt.tmp")
            shutil.copy(current, backup)
            for i in reversed(range(len(previous) - 1)):
                if os.path.exists(previous[i]):
                    os.replace(previous[i], previous[i + 1])
            os.replace(backup, previous[0])
        os.replace(pending, current)


def export_name(prefix, train_state):
    return "%s-s%d-d%d" % (prefix, train_state["global_step_samples"], train_state["total_num_data_rows"])


def queue_export(exportdir, prefix, train_state, write_checkpoint):
    """Publish the directory only after its writer has finished."""
    target = os.path.join(exportdir, export_name(prefix, train_state))
    if os.path.isfile(os.path.join(target, "model.ckpt")):
        logging.info("NOT saving model, already exists at: " + target)
        return
    os.makedirs(exportdir, exist_ok=True)
    # The exporter skips .tmp directories. An interrupted write must not block a retry.
    with tempfile.TemporaryDirectory(dir=exportdir, suffix=".tmp") as staging:
        model_dir = os.path.join(staging, "model")
        os.mkdir(model_dir)
        logging.info("SAVING MODEL FOR EXPORT TO: " + target)
        write_checkpoint(os.path.join(model_dir, "model.ckpt"))
        os.rename(model_dir, target)
