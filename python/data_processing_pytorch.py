import os
from functools import lru_cache

import numpy as np

import torch

from katago.train.data_processing_pytorch import apply_symmetry, select_rank_rows, transform_policy, unpack_binary_inputs

from katago.train import modelconfigs
import benty

Y_SYM_PERMS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0))


def read_npz_training_data(
    npz_files,
    batch_size: int,
    world_size: int,
    rank: int,
    pos_len: int,
    device,
    randomize_symmetries: bool,
    model_config: modelconfigs.ModelConfig,
    board_shape: str = "y",
):
    rand = np.random.default_rng(seed=list(os.urandom(12)))
    num_bin_features = modelconfigs.get_num_bin_input_features(model_config)
    num_global_features = modelconfigs.get_num_global_input_features(model_config)
    non_blocking = torch.device(device).type == "mps"
    board_shape = normalize_board_shape(board_shape)
    num_symmetries = 2 if board_shape == "hex" else 12 if board_shape == "yavalath" else 6

    for npz_file in npz_files:
        with np.load(npz_file) as npz:
            def rows(key):
                return select_rank_rows(npz[key], batch_size, world_size, rank)

            binaryInputNCHWPacked = rows("binaryInputNCHWPacked")
            globalInputNC = rows("globalInputNC")
            policyTargetsNCMove = rows("policyTargetsNCMove").astype(np.float32)
            globalTargetsNC = rows("globalTargetsNC")
            futurePosTargetsNCHW = rows("valueTargetsNCHW")[:, 2:4].astype(np.float32)

        binaryInputNCHW = unpack_binary_inputs(binaryInputNCHWPacked, pos_len, num_bin_features)
        assert globalInputNC.shape[1] == num_global_features
        num_whole_steps = binaryInputNCHW.shape[0] // batch_size

        # File tensors retain the NumPy storage while MPS copies are in flight.
        source_tensors = tuple(torch.from_numpy(array) for array in (
            binaryInputNCHW,
            globalInputNC,
            policyTargetsNCMove,
            globalTargetsNC,
            futurePosTargetsNCHW,
        ))
        try:
            for n in range(num_whole_steps):
                start = n * batch_size
                end = start + batch_size

                (
                    batch_binaryInputNCHW,
                    batch_globalInputNC,
                    batch_policyTargetsNCMove,
                    batch_globalTargetsNC,
                    batch_futurePosTargetsNCHW,
                ) = (source[start:end].to(device, non_blocking=non_blocking) for source in source_tensors)

                board_lens = None if board_shape == "hex" else infer_board_lens_from_mask(binaryInputNCHW[start:end, 0])
                if randomize_symmetries:
                    symm = int(rand.integers(0, num_symmetries))
                    transform = symmetry_transform(board_shape, pos_len, symm, board_lens, device)
                    batch_binaryInputNCHW = transform(batch_binaryInputNCHW)
                    batch_policyTargetsNCMove = transform_policy(batch_policyTargetsNCMove, pos_len, transform)
                    batch_futurePosTargetsNCHW = transform(batch_futurePosTargetsNCHW)
                batch_binaryInputNCHW = batch_binaryInputNCHW.contiguous()
                batch_policyTargetsNCMove = batch_policyTargetsNCMove.contiguous()
                batch_futurePosTargetsNCHW = batch_futurePosTargetsNCHW.contiguous()

                batch = dict(
                    binaryInputNCHW = batch_binaryInputNCHW,
                    globalInputNC = batch_globalInputNC,
                    policyTargetsNCMove = batch_policyTargetsNCMove,
                    globalTargetsNC = batch_globalTargetsNC,
                    futurePosTargetsNCHW = batch_futurePosTargetsNCHW,
                )
                yield batch
        finally:
            if non_blocking and num_whole_steps > 0:
                # Fence before releasing a file, including generator close or failure.
                torch.mps.synchronize()
            del source_tensors


def normalize_board_shape(board_shape):
    board_shape = board_shape.lower()
    if board_shape in ("hex", "y", "yavalath"):
        return board_shape
    if board_shape == "benty":
        return "bentY"
    raise ValueError(f"Unknown board shape: {board_shape}")


def infer_board_lens_from_mask(mask_nhw):
    # The last occupied row or column determines each board's unpadded size.
    rows = mask_nhw.any(axis=2)
    cols = mask_nhw.any(axis=1)
    if not rows.any(axis=1).all():
        raise ValueError("Cannot infer board size from empty input mask")
    heights = rows.shape[1] - rows[:, ::-1].argmax(axis=1)
    widths = cols.shape[1] - cols[:, ::-1].argmax(axis=1)
    return np.maximum(heights, widths).tolist()


@lru_cache(maxsize=256)
def y_symmetry_map(pos_len, board_len, symm):
    perm = Y_SYM_PERMS[symm]
    # The extra source element is zero, so off-board outputs remain zero.
    indices = np.full(pos_len * pos_len, pos_len * pos_len, dtype=np.int64)
    for y in range(board_len):
        for x in range(board_len - y):
            coords = (x, y, board_len - 1 - x - y)
            indices[coords[perm[1]] * pos_len + coords[perm[0]]] = y * pos_len + x
    return indices


@lru_cache(maxsize=256)
def yavalath_symmetry_map(pos_len, board_len, symm):
    base = symm % 6
    perm = Y_SYM_PERMS[base]
    # The first three permutations are cyclic, the last three are reflections.
    sign = (1 if base < 3 else -1) * (1 if symm < 6 else -1)
    indices = np.full(pos_len * pos_len, pos_len * pos_len, dtype=np.int64)
    n = (board_len - 1) // 2
    for y in range(board_len):
        for x in range(board_len):
            if not n <= x + y <= 3 * n:
                continue
            coords = (x - n, y - n, 2 * n - x - y)
            sx = sign * coords[perm[0]] + n
            sy = sign * coords[perm[1]] + n
            indices[sy * pos_len + sx] = y * pos_len + x
    return indices


@lru_cache(maxsize=256)
def benty_symmetry_map(pos_len, board_len, symm):
    topology = benty.build_topology(board_len)
    indices = np.full(pos_len * pos_len, pos_len * pos_len, dtype=np.int64)
    for point in topology.playable:
        mapped = topology.sym_pos[point][symm]
        source = point // board_len * pos_len + point % board_len
        destination = mapped // board_len * pos_len + mapped % board_len
        indices[destination] = source
    return indices


def symmetry_transform(board_shape, pos_len, symm, board_lens, device):
    if symm == 0:
        return lambda tensor: tensor
    if board_shape == "hex":
        # Hex's only nonidentity augmentation is a half turn of the whole canvas.
        return lambda tensor: apply_symmetry(tensor, 2)

    make_map = {"y": y_symmetry_map, "yavalath": yavalath_symmetry_map, "bentY": benty_symmetry_map}[board_shape]
    indices = np.stack([make_map(pos_len, n, symm) for n in board_lens])
    indices = torch.from_numpy(indices).to(device).unsqueeze(1)

    def transform(tensor):
        flat = tensor.flatten(2)
        source = torch.cat((flat, flat.new_zeros((*flat.shape[:2], 1))), dim=2)
        return source.gather(2, indices.expand(-1, flat.shape[1], -1)).reshape_as(tensor)

    return transform
