import torch

from katago.train.load_model import load_model_from_state
from model_pytorch import Model


def load_training_checkpoint(path, map_location="cpu"):
    """Read full state, including optimizer and metric objects, from a trusted training run."""
    return torch.load(path, map_location=map_location, weights_only=False)


def checkpoint_for_save(state):
    # Metric accumulators need default factories only while training.
    checkpoint = state.copy()
    checkpoint["running_metrics"] = {name: dict(values) for name, values in state["running_metrics"].items()}
    return checkpoint


def load_model(checkpoint_file, use_swa, device, pos_len=19, verbose=False):
    state_dict = load_training_checkpoint(checkpoint_file)
    return load_model_from_state(Model, state_dict, checkpoint_file, use_swa, device, pos_len, verbose)
