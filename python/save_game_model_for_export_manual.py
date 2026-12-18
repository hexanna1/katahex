#!/usr/bin/python3
"""Queue a trusted train_game.py checkpoint for export."""

import torch

from load_model import checkpoint_for_save, load_training_checkpoint
from save_model_for_export_manual import main


def write_game_checkpoint(state, path):
    torch.save(checkpoint_for_save(state), path)


if __name__ == "__main__":
    main(load_training_checkpoint, write_game_checkpoint)
