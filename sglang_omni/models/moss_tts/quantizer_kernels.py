# SPDX-License-Identifier: Apache-2.0
"""Residual LFQ kernels for MOSS-Audio-Tokenizer."""

from __future__ import annotations

from collections.abc import Sequence

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - depends on runtime image
    triton = None
    tl = None

# note (zhaochenyang20): one kernel adds this many biased projections, so at most this many [B, C, T] GEMM outputs are alive at once.
QUANTIZER_GROUP_SIZE = 4
BIASED_PROJECTION_BLOCK_SIZE = 512


if triton is not None:

    @triton.jit(do_not_specialize=["frame_count"])
    def add_biased_projections_kernel(
        decoded,
        projection_0,
        projection_1,
        projection_2,
        projection_3,
        bias_0,
        bias_1,
        bias_2,
        bias_3,
        element_count,
        frame_count,
        channel_count: tl.constexpr,
        projection_count: tl.constexpr,
        accumulate: tl.constexpr,
        block_size: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < element_count
        channels = offsets // frame_count % channel_count
        if accumulate:
            total = tl.load(decoded + offsets, mask=mask, other=0.0)
        else:
            total = tl.zeros([block_size], dtype=tl.float32)
        # note (zhaochenyang20): each sum rounds once in quantizer order, as conv1d's bias add_ and decoded.add_ do.
        total = total + (
            tl.load(projection_0 + offsets, mask=mask, other=0.0)
            + tl.load(bias_0 + channels, mask=mask, other=0.0)
        )
        if projection_count > 1:
            total = total + (
                tl.load(projection_1 + offsets, mask=mask, other=0.0)
                + tl.load(bias_1 + channels, mask=mask, other=0.0)
            )
        else:
            pass
        if projection_count > 2:
            total = total + (
                tl.load(projection_2 + offsets, mask=mask, other=0.0)
                + tl.load(bias_2 + channels, mask=mask, other=0.0)
            )
        else:
            pass
        if projection_count > 3:
            total = total + (
                tl.load(projection_3 + offsets, mask=mask, other=0.0)
                + tl.load(bias_3 + channels, mask=mask, other=0.0)
            )
        else:
            pass
        tl.store(decoded + offsets, total, mask=mask)

else:
    add_biased_projections_kernel = None


def fused_lfq_supported(device: torch.device) -> bool:
    """Whether the residual LFQ Triton kernels run on this device."""
    return triton is not None and device.type == "cuda" and torch.version.hip is None


def add_biased_projections(
    decoded: torch.Tensor,
    projections: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor],
    *,
    accumulate: bool,
) -> None:
    """Add up to QUANTIZER_GROUP_SIZE biased [B, C, T] FP32 projections into decoded in order, starting from zero unless accumulate."""
    assert 0 < len(projections) == len(biases) <= QUANTIZER_GROUP_SIZE
    if not fused_lfq_supported(decoded.device):
        if accumulate:
            pass
        else:
            decoded.zero_()
        for projection, bias in zip(projections, biases, strict=True):
            decoded.add_(projection + bias.view(-1, 1))
        return
    else:
        pass
    assert decoded.is_contiguous() and decoded.dtype == torch.float32
    assert all(projection.shape == decoded.shape for projection in projections)
    assert all(projection.is_contiguous() for projection in projections)
    element_count = decoded.numel()
    if element_count:
        # note (zhaochenyang20): unused pointer slots repeat the first operands; projection_count keeps the kernel from reading them.
        unused_count = QUANTIZER_GROUP_SIZE - len(projections)
        with torch.cuda.device(decoded.device):
            add_biased_projections_kernel[
                (triton.cdiv(element_count, BIASED_PROJECTION_BLOCK_SIZE),)
            ](
                decoded,
                *projections,
                *[projections[0]] * unused_count,
                *biases,
                *[biases[0]] * unused_count,
                element_count,
                decoded.shape[-1],
                channel_count=decoded.shape[1],
                projection_count=len(projections),
                accumulate=accumulate,
                block_size=BIASED_PROJECTION_BLOCK_SIZE,
                num_warps=4,
                enable_fp_fusion=False,
            )
    else:
        pass
