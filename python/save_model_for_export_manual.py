#!/usr/bin/python3
"""Queue one saved training checkpoint for export without running a trainer."""

import argparse
import datetime
import logging
import os
import sys
import time

import torch

from katago.train import checkpoints


def main(load, write):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-traindir', help='Trusted training directory containing checkpoint.ckpt', required=True)
    parser.add_argument('-exportdir', help='Directory of queued exports', required=True)
    parser.add_argument('-exportprefix', help='Model name prefix', required=True)
    args = parser.parse_args()

    log_name = os.path.splitext(os.path.basename(sys.argv[0]))[0] + ".log"
    logging.basicConfig(
        level=logging.INFO, format="%(message)s",
        handlers=[logging.FileHandler(os.path.join(args.traindir, log_name)), logging.StreamHandler()],
    )
    logging.info(str(sys.argv))
    state = load(os.path.join(args.traindir, "checkpoint.ckpt"))
    logging.info(str(state["config"]))
    train_state = state["train_state"]
    logging.info("Current time: %s", datetime.datetime.now())
    logging.info("Global step: %d samples", train_state["global_step_samples"])
    logging.info("Currently up to data row %s", train_state["total_num_data_rows"])
    logging.info("Training dir: %s", args.traindir)
    logging.info("Export dir: %s", args.exportdir)
    checkpoints.queue_export(args.exportdir, args.exportprefix, train_state, lambda path: write(state, path))


def write_go_checkpoint(state, path):
    keys = ("model", "optimizer", "metrics", "running_metrics", "train_state", "last_val_metrics", "config")
    export = {key: state[key] for key in keys}
    if "swa_model" in state:
        export["swa_model"] = state["swa_model"]
    logging.info("Saving checkpoint: " + path)
    torch.save(export, path + ".tmp")
    time.sleep(1)
    os.replace(path + ".tmp", path)
    time.sleep(2)


if __name__ == "__main__":
    from katago.train.load_model import load_checkpoint

    main(load_checkpoint, write_go_checkpoint)
