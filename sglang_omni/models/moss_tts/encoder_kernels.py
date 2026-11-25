# SPDX-License-Identifier: Apache-2.0
"""Welford LayerNorm following a rounded encoder LayerScale residual."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None
from sglang_omni.models.moss_tts.vocoder_kernels import (
    scaled_residual_add as scaled_residual,
)

# note (zhaochenyang20): torch's vectorized LayerNorm gives each row 128 threads that load 4 elements at a time; its Welford reduction runs in this layout, so the fused kernel keeps it to round the same way.
EAGER_LAYER_NORM_THREADS = 128
EAGER_LAYER_NORM_VECTOR_WIDTH = 4

if triton is not None:

    @triton.jit
    def rounded_scaled_residual(residual, update, scale, offsets, columns, mask):
        values = tl.load(update + offsets, mask, other=0)
        multiplier = tl.load(scale + columns, mask, other=0)
        product = (values.to(tl.float32) * multiplier.to(tl.float32)).to(values.dtype)
        skip = tl.load(residual + offsets, mask, other=0)
        return (skip.to(tl.float32) + product.to(tl.float32)).to(skip.dtype)

    @triton.jit
    def add_welford_value(mean, sigma2, count, value, valid):
        delta = value - mean
        next_count = count + 1.0
        inverse_count = tl.math.div_rn(
            tl.full(count.shape, 1.0, tl.float32), next_count
        )
        next_mean = tl.fma(delta, inverse_count, mean)
        next_sigma2 = tl.fma(delta, value - next_mean, sigma2)
        return (
            tl.where(valid, next_mean, mean),
            tl.where(valid, next_sigma2, sigma2),
            tl.where(valid, next_count, count),
        )

    @triton.jit
    def combine_welford(
        mean,
        sigma2,
        count,
        thread,
        partner_mean,
        partner_sigma2,
        partner_count,
        partner_thread,
    ):
        # note (zhaochenyang20): this combine rounds differently when its operands swap, and Triton's butterfly reduce keeps a result per thread with that thread's own group first, so ordering each pair by its lowest thread gives every thread the statistics torch broadcasts from thread 0.
        is_lower = thread < partner_thread
        lower_mean = tl.where(is_lower, mean, partner_mean)
        lower_sigma2 = tl.where(is_lower, sigma2, partner_sigma2)
        lower_count = tl.where(is_lower, count, partner_count)
        upper_mean = tl.where(is_lower, partner_mean, mean)
        upper_sigma2 = tl.where(is_lower, partner_sigma2, sigma2)
        upper_count = tl.where(is_lower, partner_count, count)
        # note (zhaochenyang20): torch's lower thread contracts the upper group's weighted mean into an FMA over its own rounded weighted mean.
        total_count = upper_count + lower_count
        inverse_count = tl.math.div_rn(
            tl.full(total_count.shape, 1.0, tl.float32), total_count
        )
        upper_weight = upper_count * inverse_count
        lower_weight = lower_count * inverse_count
        combined_mean = tl.fma(upper_weight, upper_mean, lower_weight * lower_mean)
        delta = lower_mean - upper_mean
        combined_sigma2 = tl.fma(
            delta * delta * upper_count, lower_weight, upper_sigma2 + lower_sigma2
        )
        has_values = total_count > 0
        return (
            tl.where(has_values, combined_mean, 0.0),
            tl.where(has_values, combined_sigma2, 0.0),
            total_count,
            tl.minimum(thread, partner_thread),
        )

    @triton.jit
    def scaled_residual_layer_norm_kernel(
        residual,
        update,
        scale,
        weight,
        bias,
        summed,
        normalized,
        channels: tl.constexpr,
        epsilon: tl.constexpr,
        threads: tl.constexpr,
        vector_width: tl.constexpr,
        iterations: tl.constexpr,
    ):
        row_offset = tl.program_id(0).to(tl.int64) * channels
        thread = tl.arange(0, threads)
        vector_lanes = tl.arange(0, vector_width)
        mean = tl.zeros([threads], tl.float32)
        sigma2 = tl.zeros([threads], tl.float32)
        count = tl.zeros([threads], tl.float32)
        for iteration in tl.static_range(iterations):
            vector = thread + iteration * threads
            valid = vector < channels // vector_width
            columns = vector[:, None] * vector_width + vector_lanes[None, :]
            values = rounded_scaled_residual(
                residual, update, scale, row_offset + columns, columns, valid[:, None]
            ).to(tl.float32)
            even, odd = tl.split(tl.reshape(values, (threads, 2, 2)))
            first, third = tl.split(even)
            second, fourth = tl.split(odd)
            mean, sigma2, count = add_welford_value(mean, sigma2, count, first, valid)
            mean, sigma2, count = add_welford_value(mean, sigma2, count, second, valid)
            mean, sigma2, count = add_welford_value(mean, sigma2, count, third, valid)
            mean, sigma2, count = add_welford_value(mean, sigma2, count, fourth, valid)
        # note (zhaochenyang20): Triton reduces lanes by XOR shuffles from 16 down to 1 and then warps by 2 and 1, the same pairs torch's shuffles combine into thread 0.
        mean, sigma2, count, _ = tl.reduce(
            (mean, sigma2, count, thread), 0, combine_welford
        )
        variance = tl.math.div_rn(sigma2, channels * 1.0)
        inverse_std = tl.rsqrt(variance + epsilon)
        for iteration in tl.static_range(iterations):
            vector = thread + iteration * threads
            valid = (vector < channels // vector_width)[:, None]
            columns = vector[:, None] * vector_width + vector_lanes[None, :]
            offsets = row_offset + columns
            value = rounded_scaled_residual(
                residual, update, scale, offsets, columns, valid
            )
            tl.store(summed + offsets, value, valid)
            gamma = tl.load(weight + columns, valid, other=0).to(tl.float32)
            beta = tl.load(bias + columns, valid, other=0).to(tl.float32)
            output = tl.fma(gamma, inverse_std * (value.to(tl.float32) - mean), beta)
            tl.store(
                normalized + offsets, output.to(normalized.dtype.element_ty), valid
            )

else:
    scaled_residual_layer_norm_kernel = None


def scaled_residual_layer_norm_supported(device: torch.device) -> bool:
    """Whether the fused residual LayerNorm kernel runs on this device."""
    return (
        scaled_residual_layer_norm_kernel is not None
        and device.type == "cuda"
        and torch.version.hip is None
    )


def scaled_residual_layer_norm(
    residual: torch.Tensor,
    update: torch.Tensor,
    scale: torch.Tensor,
    norm: torch.nn.LayerNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add a rounded LayerScale update to a BF16 residual and normalize the sum bit for bit as torch's LayerNorm does.

    Returns the updated residual and the normalized activations.
    """
    channels = residual.shape[-1]
    vector_bytes = EAGER_LAYER_NORM_VECTOR_WIDTH * residual.element_size()
    if (
        not scaled_residual_layer_norm_supported(residual.device)
        or residual.dtype != torch.bfloat16
        or update.dtype != residual.dtype
        or scale.dtype != residual.dtype
        or norm.weight.dtype != residual.dtype
        or norm.bias.dtype != residual.dtype
        or channels % EAGER_LAYER_NORM_VECTOR_WIDTH != 0
        or norm.weight.data_ptr() % vector_bytes != 0
        or norm.bias.data_ptr() % vector_bytes != 0
        or not residual.is_contiguous()
        or not update.is_contiguous()
        or not scale.is_contiguous()
    ):
        summed = scaled_residual(residual, update, scale, residual.dtype)
        return summed, norm(summed)
    else:
        pass
    assert residual.shape == update.shape
    assert scale.ndim == 1 and scale.numel() == channels
    summed = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    rows = residual.numel() // channels
    if rows:
        with torch.cuda.device(residual.device):
            scaled_residual_layer_norm_kernel[(rows,)](
                residual,
                update,
                scale,
                norm.weight,
                norm.bias,
                summed,
                normalized,
                channels,
                norm.eps,
                EAGER_LAYER_NORM_THREADS,
                EAGER_LAYER_NORM_VECTOR_WIDTH,
                triton.cdiv(
                    channels // EAGER_LAYER_NORM_VECTOR_WIDTH, EAGER_LAYER_NORM_THREADS
                ),
                num_warps=EAGER_LAYER_NORM_THREADS // 32,
                enable_fp_fusion=False,
            )
    else:
        pass
    return summed, normalized
