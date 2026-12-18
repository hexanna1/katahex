"""Tiled Metal attention for BF16 training with 32 channels per head."""

import logging
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor


@lru_cache(None)
def library(points, heads):
    dims = f"#define POINTS {points}\n#define HEADS {heads}\n"
    # Resolve all four pipelines before choosing this path. Each workgroup
    # cooperates on one tile, and center_rows reduces exactly one 32-lane head.
    try:
        source = Path(__file__).with_name("attention.metal").read_text()
        metal = torch.mps.compile_shader(source.replace("// DIMENSIONS", dims))
        kernels = (metal.attention_forward, metal.center_rows, metal.query_grad, metal.key_value_grad)
        if all(kernel.thread_execution_width == 32 for kernel in kernels):
            return metal
        logging.warning("Tiled attention requires a 32-lane SIMD group")
    except (AttributeError, OSError, RuntimeError, SyntaxError) as error:
        logging.warning("Tiled attention unavailable for %s points, %s heads: %s", points, heads, error)
    return None


@torch.compiler.assume_constant_result
def available(points, heads):
    # Pipeline support is fixed for each shape, including during graph capture.
    return library(points, heads) is not None


def dispatch(op, *args):
    batch, points, heads, _ = args[0].shape
    op(*args, threads=((points + 15) // 16 * 32, heads, batch), group_size=(32, 1, 1))


def forward_buffers(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    batch, points, heads, _ = q.shape
    return (torch.empty_like(q), q.new_empty((batch, heads, points), dtype=torch.float32),
            torch.empty_like(q, dtype=torch.float32))


@torch.library.custom_op("katagomo::attend", mutates_args=())
def attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    y, lse, full = forward_buffers(q, k, v, mask)
    metal = library(q.shape[1], q.shape[2])
    dispatch(metal.attention_forward, q, k, v, mask, y, lse, full)
    return y, lse, full


attend.register_fake(forward_buffers)


def backward_buffers(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, dy: Tensor,
                     y: Tensor, lse: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


@torch.library.custom_op("katagomo::differentiate", mutates_args=())
def differentiate(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, dy: Tensor,
                  y: Tensor, lse: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    metal = library(q.shape[1], q.shape[2])
    center = torch.empty_like(lse)
    dq, dk, dv = backward_buffers(q, k, v, mask, dy, y, lse)
    metal.center_rows(dy, y, center, threads=y.numel(), group_size=32)
    dispatch(metal.query_grad, q, k, v, mask, dy, lse, center, dq)
    dispatch(metal.key_value_grad, q, k, v, mask, dy, lse, center, dk, dv)
    return dq, dk, dv


differentiate.register_fake(backward_buffers)


class TiledAttention(torch.autograd.Function):
    """Input and output use [batch, head, point, channel] as in SDPA."""

    @staticmethod
    def forward(ctx, q, k, v, mask):
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        mask = mask.contiguous()
        y, lse, full = attend(q, k, v, mask)
        # Use unrounded Y for the softmax derivative, even though the model sees BF16.
        ctx.save_for_backward(q, k, v, mask, full, lse)
        return y.transpose(1, 2)

    @staticmethod
    def backward(ctx, dy):
        q, k, v, mask, y, lse = ctx.saved_tensors
        dy = dy.transpose(1, 2).contiguous()
        dq, dk, dv = differentiate(q, k, v, mask, dy, y, lse)
        return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2), None
