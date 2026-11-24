# SPDX-License-Identifier: Apache-2.0
"""Direct slot-indexed attention for short-context streaming codec transformers."""

from __future__ import annotations

from functools import cache

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

MAX_SLOT_CONTEXT = 128


def supports_direct_slot_attention(device: torch.device) -> bool:
    if triton is None or device.type != "cuda" or torch.version.hip is not None:
        return False
    elif device.index is not None:
        return is_hopper_device(device.index)
    elif torch.cuda.is_available():
        return is_hopper_device(torch.cuda.current_device())
    else:
        return False


@cache
def is_hopper_device(index: int) -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(index)[0] == 9


if triton is not None:

    @triton.jit
    def slot_attention_kernel(
        query,
        cached_keys,
        cached_values,
        cached_positions,
        current_keys,
        current_values,
        query_positions,
        slots,
        lengths,
        has_lengths: tl.constexpr,
        output,
        num_heads: tl.constexpr,
        context: tl.constexpr,
        chunk_length: tl.constexpr,
        head_dim: tl.constexpr,
        query_strides: tl.constexpr,
        cached_key_strides: tl.constexpr,
        cached_value_strides: tl.constexpr,
        key_strides: tl.constexpr,
        value_strides: tl.constexpr,
        query_block_size: tl.constexpr = 16,
        key_block_size: tl.constexpr = 64,
    ):
        batch_row = tl.program_id(0)
        head_index = tl.program_id(1)
        start = tl.program_id(2) * query_block_size
        queries = start + tl.arange(0, query_block_size)
        dimensions = tl.arange(0, head_dim)
        keys = tl.arange(0, key_block_size)
        slot = tl.load(slots + batch_row)
        query = tl.load(
            query
            + batch_row * query_strides[0]
            + head_index * query_strides[1]
            + queries[:, None] * query_strides[2]
            + dimensions[None, :] * query_strides[3],
            queries[:, None] < chunk_length,
            other=0,
        )
        query_absolute_positions = tl.load(
            query_positions + batch_row * chunk_length + queries,
            queries < chunk_length,
            other=0,
        )
        maximum = tl.full((query_block_size,), float("-inf"), tl.float32)
        denominator = tl.zeros((query_block_size,), tl.float32)
        accumulator = tl.zeros((query_block_size, head_dim), tl.float32)
        if has_lengths:
            length = tl.load(lengths + batch_row)
        else:
            length = chunk_length
        for block in range(tl.cdiv(context + chunk_length, key_block_size)):
            positions = block * key_block_size + keys
            old = positions < context
            active = positions < context + length
            old_keys = tl.load(
                cached_keys
                + slot * cached_key_strides[0]
                + head_index * cached_key_strides[1]
                + (positions)[None, :] * cached_key_strides[2]
                + dimensions[:, None] * cached_key_strides[3],
                old[None, :],
                other=0,
            )
            new_keys = tl.load(
                current_keys
                + batch_row * key_strides[0]
                + head_index * key_strides[1]
                + (positions - context)[None, :] * key_strides[2]
                + dimensions[:, None] * key_strides[3],
                (active & ~old)[None, :],
                other=0,
            )
            keys_block = tl.where(old[None, :], old_keys, new_keys)
            old_values = tl.load(
                cached_values
                + slot * cached_value_strides[0]
                + head_index * cached_value_strides[1]
                + (positions)[:, None] * cached_value_strides[2]
                + dimensions[None, :] * cached_value_strides[3],
                old[:, None],
                other=0,
            )
            new_values = tl.load(
                current_values
                + batch_row * value_strides[0]
                + head_index * value_strides[1]
                + (positions - context)[:, None] * value_strides[2]
                + dimensions[None, :] * value_strides[3],
                (active & ~old)[:, None],
                other=0,
            )
            values_block = tl.where(old[:, None], old_values, new_values)
            old_positions = tl.load(
                cached_positions + slot * context + positions, old, other=-1
            )
            new_positions = tl.load(
                query_positions + batch_row * chunk_length + positions - context,
                active & ~old,
                other=-1,
            )
            key_absolute_positions = tl.where(old, old_positions, new_positions)
            delta = query_absolute_positions[:, None] - key_absolute_positions[None, :]
            mask = (
                active[None, :]
                & (key_absolute_positions[None, :] >= 0)
                & (delta >= 0)
                & (delta < context)
            )
            scores = tl.dot(query, keys_block) * (head_dim**-0.5)
            scores = tl.where(mask, scores, float("-inf"))
            next_max = tl.maximum(maximum, tl.max(scores, axis=1))
            stable_max = tl.where(next_max == float("-inf"), 0.0, next_max)
            alpha = tl.exp2((maximum - stable_max) * 1.4426950408889634)
            probabilities = tl.exp2((scores - stable_max[:, None]) * 1.4426950408889634)
            denominator = denominator * alpha + tl.sum(probabilities, axis=1)
            accumulator = accumulator * alpha[:, None] + tl.dot(
                probabilities.to(values_block.dtype), values_block
            )
            maximum = next_max
        result = accumulator / tl.where(denominator > 0, denominator, 1.0)[:, None]
        tl.store(
            output
            + ((batch_row * chunk_length + queries[:, None]) * num_heads + head_index)
            * head_dim
            + dimensions[None, :],
            result,
            queries[:, None] < chunk_length,
        )

    @triton.jit
    def commit_slot_kernel(
        cached_keys,
        cached_values,
        cached_positions,
        offsets,
        current_keys,
        current_values,
        query_positions,
        slots,
        valid_rows,
        lengths,
        has_lengths: tl.constexpr,
        cached_key_strides: tl.constexpr,
        cached_value_strides: tl.constexpr,
        key_strides: tl.constexpr,
        value_strides: tl.constexpr,
        context: tl.constexpr,
        chunk_length: tl.constexpr,
        head_dim: tl.constexpr,
        position_block: tl.constexpr,
    ):
        batch_row = tl.program_id(0)
        head_index = tl.program_id(1)
        live = tl.load(valid_rows + batch_row)
        if live:
            slot = tl.load(slots + batch_row)
            positions = tl.arange(0, position_block)
            dimensions = tl.arange(0, head_dim)
            if has_lengths:
                length = tl.load(lengths + batch_row)
            else:
                length = chunk_length
            source_positions = positions + length
            old = source_positions < context
            active = positions < context
            old_keys = tl.load(
                cached_keys
                + slot * cached_key_strides[0]
                + head_index * cached_key_strides[1]
                + source_positions[:, None] * cached_key_strides[2]
                + dimensions[None, :] * cached_key_strides[3],
                (active & old)[:, None],
                other=0,
            )
            new_keys = tl.load(
                current_keys
                + batch_row * key_strides[0]
                + head_index * key_strides[1]
                + (source_positions - context)[:, None] * key_strides[2]
                + dimensions[None, :] * key_strides[3],
                (active & ~old)[:, None],
                other=0,
            )
            old_values = tl.load(
                cached_values
                + slot * cached_value_strides[0]
                + head_index * cached_value_strides[1]
                + source_positions[:, None] * cached_value_strides[2]
                + dimensions[None, :] * cached_value_strides[3],
                (active & old)[:, None],
                other=0,
            )
            new_values = tl.load(
                current_values
                + batch_row * value_strides[0]
                + head_index * value_strides[1]
                + (source_positions - context)[:, None] * value_strides[2]
                + dimensions[None, :] * value_strides[3],
                (active & ~old)[:, None],
                other=0,
            )
            next_keys = tl.where(old[:, None], old_keys, new_keys)
            next_values = tl.where(old[:, None], old_values, new_values)
            position_mask = active & (head_index == 0)
            old_positions = tl.load(
                cached_positions + slot * context + source_positions,
                position_mask & old,
                other=-1,
            )
            new_positions = tl.load(
                query_positions + batch_row * chunk_length + source_positions - context,
                position_mask & ~old,
                other=-1,
            )
            next_positions = tl.where(old, old_positions, new_positions)
            next_offset = tl.load(offsets + slot, head_index == 0, other=0) + length
            # note (Zhang Yiyang): Each CTA must finish reading its cache head before shifting overlapping rows in place.
            tl.debug_barrier()
            tl.store(
                cached_keys
                + slot * cached_key_strides[0]
                + head_index * cached_key_strides[1]
                + positions[:, None] * cached_key_strides[2]
                + dimensions[None, :] * cached_key_strides[3],
                next_keys,
                active[:, None],
            )
            tl.store(
                cached_values
                + slot * cached_value_strides[0]
                + head_index * cached_value_strides[1]
                + positions[:, None] * cached_value_strides[2]
                + dimensions[None, :] * cached_value_strides[3],
                next_values,
                active[:, None],
            )
            tl.store(
                cached_positions + slot * context + positions,
                next_positions,
                position_mask,
            )
            tl.store(offsets + slot, next_offset, head_index == 0)
        else:
            pass

else:
    slot_attention_kernel = None
    commit_slot_kernel = None


def direct_slot_attention(
    query: torch.Tensor,
    cached_keys: torch.Tensor,
    cached_values: torch.Tensor,
    cached_positions: torch.Tensor,
    current_keys: torch.Tensor,
    current_values: torch.Tensor,
    query_positions: torch.Tensor,
    slots: torch.Tensor,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Attend to chronological slot caches without gathering full K/V rows."""
    if (
        slot_attention_kernel is not None
        and query.is_cuda
        and torch.version.hip is None
        and not torch.is_grad_enabled()
        and query.dtype
        == cached_keys.dtype
        == cached_values.dtype
        == current_keys.dtype
        == current_values.dtype
        == torch.bfloat16
        and query.ndim == 4
        and query.shape == current_keys.shape == current_values.shape
        and query.shape[-1] == 64
        and query.shape[2] > 0
        and cached_keys.shape == cached_values.shape
        and cached_keys.ndim == 4
        and cached_keys.shape[1] == query.shape[1]
        and cached_keys.shape[-1] == query.shape[-1]
        and 0 < cached_keys.shape[2] <= MAX_SLOT_CONTEXT
        and cached_positions.is_contiguous()
        and query_positions.is_contiguous()
        and slots.is_contiguous()
    ):
        batch_size, num_heads, chunk_length, head_dim = query.shape
        output = torch.empty(
            (batch_size, chunk_length, num_heads, head_dim),
            device=query.device,
            dtype=query.dtype,
        )
        with torch.cuda.device(query.device):
            slot_attention_kernel[
                (batch_size, num_heads, triton.cdiv(chunk_length, 16))
            ](
                query,
                cached_keys,
                cached_values,
                cached_positions,
                current_keys,
                current_values,
                query_positions,
                slots,
                lengths,
                lengths is not None,
                output,
                num_heads,
                cached_keys.shape[2],
                chunk_length,
                head_dim,
                query.stride(),
                cached_keys.stride(),
                cached_values.stride(),
                current_keys.stride(),
                current_values.stride(),
                num_warps=4,
            )
        return output.view(batch_size, chunk_length, num_heads * head_dim)
    else:
        return None


def commit_current_slot_keys(
    cached_keys: torch.Tensor,
    cached_values: torch.Tensor,
    cached_positions: torch.Tensor,
    offsets: torch.Tensor,
    current_keys: torch.Tensor,
    current_values: torch.Tensor,
    query_positions: torch.Tensor,
    slots: torch.Tensor,
    valid_rows: torch.Tensor,
    lengths: torch.Tensor | None,
) -> None:
    """Shift eligible chronological cache heads after direct attention completes."""
    batch_size, num_heads, chunk_length, head_dim = current_keys.shape
    context = cached_keys.shape[2]
    with torch.cuda.device(current_keys.device):
        commit_slot_kernel[(batch_size, num_heads)](
            cached_keys,
            cached_values,
            cached_positions,
            offsets,
            current_keys,
            current_values,
            query_positions,
            slots,
            valid_rows,
            lengths,
            lengths is not None,
            cached_keys.stride(),
            cached_values.stride(),
            current_keys.stride(),
            current_values.stride(),
            context,
            chunk_length,
            head_dim,
            triton.next_power_of_2(context),
            num_warps=4,
        )
