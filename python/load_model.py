import torch

from katago.train.load_model import load_model_from_state
from model_pytorch import Model


def load_model(checkpoint_file, use_swa, device, pos_len=19, verbose=False):
    state_dict = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    return load_model_from_state(Model, state_dict, checkpoint_file, use_swa, device, pos_len, verbose)
