# SPDX-License-Identifier: Apache-2.0
"""Shared inference kernels for the MOSS-Audio-Tokenizer vocoder."""

from __future__ import annotations

import torch

try:
    import cutlass.cute as cute
    from sglang.kernels.ops.attention.flash_attn.cute.seqlen_info import SeqlenInfoQK
except ImportError:
    cute = None

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - depends on runtime image
    triton = None
    tl = None


_EXACT_ROPE_BLOCK_SIZE = 256
_EXACT_ROPE_NUM_WARPS = 4
_STREAMING_KV_BLOCK_SIZE = 512
STREAMING_ATTENTION_BLOCK_SIZE = 256
# note (Zhang Yiyang): H200 sweeps favor wider copies above 512K history elements.
STREAMING_WIDE_COPY_MIN_ELEMENTS = 1 << 19


if cute is not None:

    @cute.jit
    def streaming_left_padding_score(
        scores: cute.TensorSSA,
        batch_idx: cute.TensorSSA,
        head_idx: cute.TensorSSA,
        q_idx: cute.TensorSSA,
        kv_idx: cute.TensorSSA,
        seqlen_info: SeqlenInfoQK,
        aux_tensors: tuple[cute.Tensor],
    ) -> cute.TensorSSA:
        # note (Zhang Yiyang): Mask unused history without repacking the KV cache.
        offset = aux_tensors[0][batch_idx[0], 0]
        left_padding = seqlen_info.seqlen_k - seqlen_info.seqlen_q - offset
        return cute.where(kv_idx >= left_padding, scores, -float("inf"))

else:
    streaming_left_padding_score = None


if triton is not None and hasattr(tl, "inline_asm_elementwise"):

    @triton.jit
    def exact_interleaved_rope_values(qr, qi, kr, ki, cos, sin):
        # note (Zhang Yiyang): Preserve the source FP32 rounding before the store.
        qor, qoi, kor, koi = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .f32 a;
                .reg .f32 b;
                mul.rn.f32 a, $4, $8;
                mul.rn.f32 b, $5, $9;
                sub.rn.f32 $0, a, b;
                mul.rn.f32 a, $4, $9;
                mul.rn.f32 b, $5, $8;
                add.rn.f32 $1, a, b;
                mul.rn.f32 a, $6, $8;
                mul.rn.f32 b, $7, $9;
                sub.rn.f32 $2, a, b;
                mul.rn.f32 a, $6, $9;
                mul.rn.f32 b, $7, $8;
                add.rn.f32 $3, a, b;
            }
            """,
            constraints="=f,=f,=f,=f,f,f,f,f,f,f",
            args=[qr, qi, kr, ki, cos, sin],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
            is_pure=True,
            pack=1,
        )
        return qor, qoi, kor, koi

    @triton.jit
    def exact_interleaved_rope_kernel(
        q,
        k,
        cos_sin,
        positions,
        total_pairs,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
    ):
        half_dim: tl.constexpr = head_dim // 2
        offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
        mask = offsets < total_pairs
        token = offsets // (num_heads * half_dim)
        pair_in_token = offsets % (num_heads * half_dim)
        head = pair_in_token // half_dim
        pair = pair_in_token % half_dim
        q_base = q + token * stride_qt + head * stride_qh + pair * 2
        k_base = k + token * stride_kt + head * stride_kh + pair * 2
        position = tl.load(positions + token, mask=mask, other=0)
        cos = tl.load(
            cos_sin + position * head_dim + pair,
            mask=mask,
        ).to(tl.float32)
        sin = tl.load(
            cos_sin + position * head_dim + half_dim + pair,
            mask=mask,
        ).to(tl.float32)
        qr = tl.load(q_base, mask=mask).to(tl.float32)
        qi = tl.load(q_base + 1, mask=mask).to(tl.float32)
        kr = tl.load(k_base, mask=mask).to(tl.float32)
        ki = tl.load(k_base + 1, mask=mask).to(tl.float32)

        qor, qoi, kor, koi = exact_interleaved_rope_values(qr, qi, kr, ki, cos, sin)
        tl.store(q_base, qor, mask=mask)
        tl.store(q_base + 1, qoi, mask=mask)
        tl.store(k_base, kor, mask=mask)
        tl.store(k_base + 1, koi, mask=mask)

else:
    exact_interleaved_rope_kernel = None


def apply_exact_interleaved_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
) -> bool:
    """Apply source-equivalent interleaved RoPE in one CUDA kernel if supported."""

    if (
        exact_interleaved_rope_kernel is None
        or torch.version.hip is not None
        or q.device.type != "cuda"
        or k.device != q.device
        or cos_sin_cache.device != q.device
        or position_ids.device != q.device
        or q.dtype not in (torch.bfloat16, torch.float16)
        or k.dtype != q.dtype
        or cos_sin_cache.dtype != torch.float32
        or position_ids.dtype not in (torch.int32, torch.int64)
        or q.ndim != 3
        or k.shape != q.shape
        or cos_sin_cache.ndim != 2
        or int(cos_sin_cache.shape[0]) == 0
        or int(cos_sin_cache.shape[1]) != int(q.shape[2])
        or position_ids.ndim != 1
        or int(position_ids.numel()) != int(q.shape[0])
        or q.stride(2) != 1
        or k.stride(2) != 1
        or position_ids.stride(0) != 1
        or not cos_sin_cache.is_contiguous()
    ):
        return False
    else:
        pass

    tokens, num_heads, head_dim = map(int, q.shape)
    if tokens == 0 or num_heads <= 0 or head_dim <= 0 or head_dim % 2 != 0:
        return False
    else:
        pass
    total_pairs = tokens * num_heads * (head_dim // 2)
    block_size = _EXACT_ROPE_BLOCK_SIZE
    with torch.cuda.device(q.device):
        exact_interleaved_rope_kernel[(triton.cdiv(total_pairs, block_size),)](
            q,
            k,
            cos_sin_cache,
            position_ids,
            total_pairs,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
            num_warps=_EXACT_ROPE_NUM_WARPS,
        )
    return True


if triton is not None:

    @triton.jit(
        do_not_specialize=["samples", "row_stride", "channel_stride", "time_stride"]
    )
    def waveform_pcm16_kernel(
        audio,
        output,
        samples,
        row_stride,
        channel_stride,
        time_stride,
        block: tl.constexpr,
    ):
        row = tl.program_id(2)
        channel = tl.program_id(1)
        time = tl.program_id(0) * block + tl.arange(0, block)
        value = tl.load(
            audio + row * row_stride + channel * channel_stride + time * time_stride,
            time < samples,
            other=0,
        ).to(tl.float32)
        value = tl.where(value == value, tl.clamp(value, -1.0, 1.0), 0.0)
        tl.store(
            output + (row * tl.num_programs(1) + channel) * samples + time,
            (value * 32767.0).to(tl.int16),
            time < samples,
        )

else:
    waveform_pcm16_kernel = None


def waveform_pcm16(audio: torch.Tensor) -> torch.Tensor:
    """Quantize a strided [batch, channels, samples] waveform into planar PCM16."""
    rows, channels, samples = audio.shape
    output = torch.empty(
        (rows, channels, samples), device=audio.device, dtype=torch.int16
    )
    if output.numel():
        with torch.cuda.device(audio.device):
            waveform_pcm16_kernel[(triton.cdiv(samples, 512), channels, rows)](
                audio, output, samples, *audio.stride(), 512
            )
    else:
        pass
    return output


if triton is not None:

    @triton.jit
    def streaming_kv_gather_kernel(
        cached_k,
        cached_v,
        cached_positions,
        current_k,
        current_v,
        query_positions,
        slots,
        input_lengths,
        all_k,
        all_v,
        key_positions,
        cached_k_strides: tl.constexpr,
        cached_v_strides: tl.constexpr,
        current_k_strides: tl.constexpr,
        current_v_strides: tl.constexpr,
        num_heads: tl.constexpr,
        context: tl.constexpr,
        chunk_length: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        length_stride: tl.constexpr,
        has_lengths: tl.constexpr,
    ):
        row = tl.program_id(0)
        index = tl.program_id(1) * block_size + tl.arange(0, block_size)
        length: tl.constexpr = context + chunk_length
        mask = index < num_heads * length * head_dim
        head = index // (length * head_dim)
        position = (index // head_dim) % length
        dim = index % head_dim
        old = position < context
        slot = tl.load(slots + row)
        old_k = tl.load(
            cached_k
            + slot * cached_k_strides[0]
            + head * cached_k_strides[1]
            + position * cached_k_strides[2]
            + dim * cached_k_strides[3],
            mask & old,
            other=0,
        )
        old_v = tl.load(
            cached_v
            + slot * cached_v_strides[0]
            + head * cached_v_strides[1]
            + position * cached_v_strides[2]
            + dim * cached_v_strides[3],
            mask & old,
            other=0,
        )
        new_k = tl.load(
            current_k
            + row * current_k_strides[0]
            + head * current_k_strides[1]
            + (position - context) * current_k_strides[2]
            + dim * current_k_strides[3],
            mask & ~old,
            other=0,
        )
        new_v = tl.load(
            current_v
            + row * current_v_strides[0]
            + head * current_v_strides[1]
            + (position - context) * current_v_strides[2]
            + dim * current_v_strides[3],
            mask & ~old,
            other=0,
        )
        output_index = row * num_heads * length * head_dim + index
        tl.store(all_k + output_index, tl.where(old, old_k, new_k), mask)
        tl.store(all_v + output_index, tl.where(old, old_v, new_v), mask)

        position_mask = mask & (head == 0) & (dim == 0)
        old_position = tl.load(
            cached_positions + slot * context + position,
            position_mask & old,
            other=-1,
        )
        new_position = tl.load(
            query_positions + row * chunk_length + position - context,
            position_mask & ~old,
            other=0,
        )
        if has_lengths:
            row_length = tl.load(input_lengths + row * length_stride)
            new_position = tl.where(position - context < row_length, new_position, -1)
        else:
            pass
        tl.store(
            key_positions + row * length + position,
            tl.where(old, old_position, new_position),
            position_mask,
        )

    @triton.jit
    def streaming_kv_commit_kernel(
        cached_k,
        cached_v,
        cached_positions,
        offsets,
        all_k,
        all_v,
        key_positions,
        slots,
        valid_rows,
        input_lengths,
        cached_k_strides: tl.constexpr,
        cached_v_strides: tl.constexpr,
        num_heads: tl.constexpr,
        context: tl.constexpr,
        chunk_length: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        length_stride: tl.constexpr,
        has_lengths: tl.constexpr,
    ):
        row = tl.program_id(0)
        index = tl.program_id(1) * block_size + tl.arange(0, block_size)
        valid = tl.load(valid_rows + row)
        slot = tl.load(slots + row)
        if has_lengths:
            row_length = tl.load(input_lengths + row * length_stride)
        else:
            row_length = chunk_length
        mask = (index < num_heads * context * head_dim) & valid
        head = index // (context * head_dim)
        position = (index // head_dim) % context
        dim = index % head_dim
        # note (Zhang Yiyang): Read the separate gather output to avoid races
        # from shifting persistent rows in place. The suffix starts at T,
        # including T >= C.
        source = (
            (row * num_heads + head) * (context + chunk_length) + position + row_length
        ) * head_dim + dim
        k = tl.load(all_k + source, mask, other=0)
        v = tl.load(all_v + source, mask, other=0)
        tl.store(
            cached_k
            + slot * cached_k_strides[0]
            + head * cached_k_strides[1]
            + position * cached_k_strides[2]
            + dim * cached_k_strides[3],
            k,
            mask,
        )
        tl.store(
            cached_v
            + slot * cached_v_strides[0]
            + head * cached_v_strides[1]
            + position * cached_v_strides[2]
            + dim * cached_v_strides[3],
            v,
            mask,
        )
        position_mask = mask & (head == 0) & (dim == 0)
        next_position = tl.load(
            key_positions + row * (context + chunk_length) + position + row_length,
            position_mask,
            other=-1,
        )
        tl.store(
            cached_positions + slot * context + position, next_position, position_mask
        )
        if tl.program_id(1) == 0:
            offset = tl.load(offsets + slot, valid, other=0)
            tl.store(offsets + slot, offset + row_length, valid)
        else:
            pass

else:
    streaming_kv_gather_kernel = None
    streaming_kv_commit_kernel = None


def can_fuse_streaming_kv(
    cached_k: torch.Tensor,
    cached_v: torch.Tensor,
    cached_positions: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    valid_rows: torch.Tensor,
) -> bool:
    """Check the inference/layout boundary, independently of execution B and T."""
    if (
        streaming_kv_gather_kernel is None
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or cached_k.device.type != "cuda"
        or cached_k.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or cached_v.dtype != cached_k.dtype
        or cached_k.ndim != 4
        or cached_v.shape != cached_k.shape
        or any(size <= 0 for size in cached_k.shape)
        or any(stride <= 0 for stride in (*cached_k.stride(), *cached_v.stride()))
        or slots.ndim != 1
        or slots.numel() == 0
    ):
        return False
    else:
        pass
    capacity, _, context, _ = cached_k.shape
    return (
        all(
            t.device == cached_k.device
            for t in (cached_v, cached_positions, offsets, slots, valid_rows)
        )
        and cached_positions.dtype == offsets.dtype == slots.dtype == torch.long
        and valid_rows.dtype == torch.bool
        and cached_positions.shape == (capacity, context)
        and offsets.shape == (capacity,)
        and valid_rows.shape == slots.shape
        and cached_positions.is_contiguous()
        and offsets.stride() == slots.stride() == valid_rows.stride() == (1,)
    )


def gather_streaming_kv(
    cached_k: torch.Tensor,
    cached_v: torch.Tensor,
    cached_positions: torch.Tensor,
    current_k: torch.Tensor,
    current_v: torch.Tensor,
    query_positions: torch.Tensor,
    slots: torch.Tensor,
    input_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather and append chronological K/V for eligible indexed inference.

    The caller checks ``can_fuse_streaming_kv`` first. Current K/V must match
    the cache dtype/head shape; query_positions is contiguous [B, T]. K/V may
    be strided. The returned tensors own separate contiguous storage.
    """
    batch_size, num_heads, chunk_length, head_dim = current_k.shape
    context = cached_k.shape[2]
    shape = (batch_size, num_heads, context + chunk_length, head_dim)
    all_k = current_k.new_empty(shape)
    all_v = torch.empty_like(all_k)
    key_positions = query_positions.new_empty((batch_size, context + chunk_length))
    block_size = _STREAMING_KV_BLOCK_SIZE
    with torch.cuda.device(current_k.device):
        streaming_kv_gather_kernel[
            (
                batch_size,
                triton.cdiv(
                    num_heads * (context + chunk_length) * head_dim, block_size
                ),
            )
        ](
            cached_k,
            cached_v,
            cached_positions,
            current_k,
            current_v,
            query_positions,
            slots,
            input_lengths,
            all_k,
            all_v,
            key_positions,
            cached_k.stride(),
            cached_v.stride(),
            current_k.stride(),
            current_v.stride(),
            num_heads,
            context,
            chunk_length,
            head_dim,
            block_size,
            input_lengths.stride(0) if input_lengths is not None else 0,
            input_lengths is not None,
            num_warps=4,
        )
    return all_k, all_v, key_positions


def commit_streaming_kv_(
    cached_k: torch.Tensor,
    cached_v: torch.Tensor,
    cached_positions: torch.Tensor,
    offsets: torch.Tensor,
    all_k: torch.Tensor,
    all_v: torch.Tensor,
    key_positions: torch.Tensor,
    slots: torch.Tensor,
    valid_rows: torch.Tensor,
    input_lengths: torch.Tensor | None = None,
) -> None:
    """Commit a gather result to unique valid slots, preserving inactive rows.

    Inputs follow ``can_fuse_streaming_kv`` and ``gather_streaming_kv``. Run
    gather and commit in order on the same stream; the gather outputs must not
    alias the persistent cache. Invalid rows never access persistent offsets.
    """
    batch_size, num_heads, length, head_dim = all_k.shape
    context = cached_k.shape[2]
    chunk_length = length - context
    copy_elements = batch_size * num_heads * context * head_dim
    block_size = _STREAMING_KV_BLOCK_SIZE * (
        2 if copy_elements >= STREAMING_WIDE_COPY_MIN_ELEMENTS else 1
    )
    with torch.cuda.device(all_k.device):
        streaming_kv_commit_kernel[
            (batch_size, triton.cdiv(num_heads * context * head_dim, block_size))
        ](
            cached_k,
            cached_v,
            cached_positions,
            offsets,
            all_k,
            all_v,
            key_positions,
            slots,
            valid_rows,
            input_lengths,
            cached_k.stride(),
            cached_v.stride(),
            num_heads,
            context,
            chunk_length,
            head_dim,
            block_size,
            input_lengths.stride(0) if input_lengths is not None else 0,
            input_lengths is not None,
            num_warps=4,
        )


if triton is not None and hasattr(tl, "inline_asm_elementwise"):

    @triton.jit
    def streaming_attention_prepare_kernel(
        q,
        k,
        v,
        cached_k,
        cached_v,
        cached_positions,
        offsets,
        slots,
        cos_sin,
        input_lengths,
        q_out,
        all_k,
        all_v,
        query_positions,
        key_positions,
        attention_mask,
        q_strides: tl.constexpr,
        k_strides: tl.constexpr,
        v_strides: tl.constexpr,
        cached_k_strides: tl.constexpr,
        cached_v_strides: tl.constexpr,
        num_heads: tl.constexpr,
        context: tl.constexpr,
        chunk_length: tl.constexpr,
        head_dim: tl.constexpr,
        history_blocks: tl.constexpr,
        rope_blocks: tl.constexpr,
        block_size: tl.constexpr,
        length_stride: tl.constexpr,
        has_lengths: tl.constexpr,
    ):
        row = tl.program_id(0)
        block = tl.program_id(1)
        lanes = tl.arange(0, block_size)
        length: tl.constexpr = context + chunk_length
        slot = tl.load(slots + row)
        offset = tl.load(offsets + slot)
        if has_lengths:
            row_length = tl.load(input_lengths + row * length_stride)
        else:
            row_length = chunk_length
        if block < history_blocks:
            index = block * block_size + lanes
            mask = index < num_heads * context * head_dim
            head = index // (context * head_dim)
            token = (index // head_dim) % context
            dim = index % head_dim
            old_key = tl.load(
                cached_k
                + slot * cached_k_strides[0]
                + head * cached_k_strides[1]
                + token * cached_k_strides[2]
                + dim * cached_k_strides[3],
                mask,
                other=0,
            )
            old_value = tl.load(
                cached_v
                + slot * cached_v_strides[0]
                + head * cached_v_strides[1]
                + token * cached_v_strides[2]
                + dim * cached_v_strides[3],
                mask,
                other=0,
            )
            destination = ((row * num_heads + head) * length + token) * head_dim + dim
            tl.store(all_k + destination, old_key, mask)
            tl.store(all_v + destination, old_value, mask)
            position_mask = mask & (head == 0) & (dim == 0)
            position = tl.load(
                cached_positions + slot * context + token, position_mask, other=-1
            )
            tl.store(key_positions + row * length + token, position, position_mask)
        elif block < history_blocks + rope_blocks:
            half_dim: tl.constexpr = head_dim // 2
            index = (block - history_blocks) * block_size + lanes
            mask = index < chunk_length * num_heads * half_dim
            token = index // (num_heads * half_dim)
            head = (index // half_dim) % num_heads
            pair = index % half_dim
            position = offset + token
            # note (Zhang Yiyang): Dummy queries must stay inside the fixed RoPE table.
            rope_position = tl.where(token < row_length, position, 0)
            cos = tl.load(cos_sin + rope_position * head_dim + pair, mask, other=0).to(
                tl.float32
            )
            sin = tl.load(
                cos_sin + rope_position * head_dim + half_dim + pair, mask, other=0
            ).to(tl.float32)
            query_base = (
                q
                + row * q_strides[0]
                + head * q_strides[1]
                + token * q_strides[2]
                + pair * 2 * q_strides[3]
            )
            key_base = (
                k
                + row * k_strides[0]
                + head * k_strides[1]
                + token * k_strides[2]
                + pair * 2 * k_strides[3]
            )
            value_base = (
                v
                + row * v_strides[0]
                + head * v_strides[1]
                + token * v_strides[2]
                + pair * 2 * v_strides[3]
            )
            components = tl.arange(0, 2)
            # note (Zhang Yiyang): Load adjacent components together to avoid stride-two transactions.
            qr, qi = tl.split(
                tl.load(
                    query_base[:, None] + components[None, :] * q_strides[3],
                    mask[:, None],
                    other=0,
                ).to(tl.float32)
            )
            kr, ki = tl.split(
                tl.load(
                    key_base[:, None] + components[None, :] * k_strides[3],
                    mask[:, None],
                    other=0,
                ).to(tl.float32)
            )
            qor, qoi, kor, koi = exact_interleaved_rope_values(qr, qi, kr, ki, cos, sin)
            query_destination = (
                (row * chunk_length + token) * num_heads + head
            ) * head_dim + pair * 2
            kv_destination = (
                (row * num_heads + head) * length + context + token
            ) * head_dim + pair * 2
            tl.store(
                q_out + query_destination[:, None] + components[None, :],
                tl.join(qor, qoi),
                mask[:, None],
            )
            tl.store(
                all_k + kv_destination[:, None] + components[None, :],
                tl.join(kor, koi),
                mask[:, None],
            )
            values = tl.load(
                value_base[:, None] + components[None, :] * v_strides[3],
                mask[:, None],
                other=0,
            )
            tl.store(
                all_v + kv_destination[:, None] + components[None, :],
                values,
                mask[:, None],
            )
            position_mask = mask & (head == 0) & (pair == 0)
            tl.store(
                query_positions + row * chunk_length + token, position, position_mask
            )
            tl.store(
                key_positions + row * length + context + token,
                tl.where(token < row_length, position, -1),
                position_mask,
            )
        else:
            index = (block - history_blocks - rope_blocks) * block_size + lanes
            mask = index < chunk_length * length
            query_index = index // length
            key_index = index % length
            query_position = offset + query_index
            old_position = tl.load(
                cached_positions + slot * context + key_index,
                mask & (key_index < context),
                other=-1,
            )
            key_position = tl.where(
                key_index < context,
                old_position,
                tl.where(
                    key_index - context < row_length, offset + key_index - context, -1
                ),
            )
            distance = query_position - key_position
            visible = (key_position >= 0) & (distance >= 0) & (distance < context)
            tl.store(
                attention_mask + row * chunk_length * length + index, visible, mask
            )

else:
    streaming_attention_prepare_kernel = None


def prepare_streaming_attention(
    q: torch.Tensor,
    current_k: torch.Tensor,
    current_v: torch.Tensor,
    cached_k: torch.Tensor,
    cached_v: torch.Tensor,
    cached_positions: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    input_lengths: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    batch_size, num_heads, chunk_length, head_dim = q.shape
    context = cached_k.shape[2]
    length = context + chunk_length
    query_positions = torch.empty(
        (batch_size, chunk_length), dtype=torch.long, device=q.device
    )
    key_positions = torch.empty((batch_size, length), dtype=torch.long, device=q.device)
    all_k = torch.empty(
        (batch_size, num_heads, length, head_dim),
        dtype=current_k.dtype,
        device=q.device,
    )
    all_v = torch.empty_like(all_k)
    q_out = torch.empty(
        (batch_size, chunk_length, num_heads, head_dim), dtype=q.dtype, device=q.device
    )
    attention_mask = torch.empty(
        (batch_size, chunk_length, length), dtype=torch.bool, device=q.device
    )
    wide_copy = (
        batch_size * num_heads * context * head_dim >= STREAMING_WIDE_COPY_MIN_ELEMENTS
    )
    block_size = STREAMING_ATTENTION_BLOCK_SIZE * (2 if wide_copy else 1)
    history_blocks = triton.cdiv(num_heads * context * head_dim, block_size)
    rope_blocks = triton.cdiv(chunk_length * num_heads * (head_dim // 2), block_size)
    mask_blocks = triton.cdiv(chunk_length * length, block_size)
    with torch.cuda.device(q.device):
        streaming_attention_prepare_kernel[
            (batch_size, history_blocks + rope_blocks + mask_blocks)
        ](
            q,
            current_k,
            current_v,
            cached_k,
            cached_v,
            cached_positions,
            offsets,
            slots,
            cos_sin_cache,
            input_lengths,
            q_out,
            all_k,
            all_v,
            query_positions,
            key_positions,
            attention_mask,
            q.stride(),
            current_k.stride(),
            current_v.stride(),
            cached_k.stride(),
            cached_v.stride(),
            num_heads,
            context,
            chunk_length,
            head_dim,
            history_blocks,
            rope_blocks,
            block_size,
            input_lengths.stride(0) if input_lengths is not None else 0,
            input_lengths is not None,
            num_warps=2 if wide_copy else 4,
            enable_fp_fusion=False,
        )
    return (
        q_out.transpose(1, 2),
        all_k,
        all_v,
        query_positions,
        key_positions,
        attention_mask,
    )


if triton is not None:

    @triton.jit(do_not_specialize=["elements"])
    def scaled_residual_add_kernel(
        residual,
        values,
        scale,
        output,
        elements,
        channels: tl.constexpr,
        RESIDUAL_DTYPE: tl.constexpr,
        PRODUCT_DTYPE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        elements = tl.multiple_of(elements, channels & -channels)
        block_start = tl.program_id(0).to(tl.int64) * BLOCK
        lanes = tl.arange(0, BLOCK)
        offsets = block_start + lanes
        scale_offsets = ((block_start % channels).to(tl.int32) + lanes) % channels
        skip = (
            tl.load(residual + offsets, offsets < elements, other=0)
            .to(RESIDUAL_DTYPE)
            .to(tl.float32)
        )
        branch = tl.load(values + offsets, offsets < elements, other=0).to(tl.float32)
        multiplier = tl.load(scale + scale_offsets).to(tl.float32)
        # note (Zhang Yiyang): The original scale multiplication rounds before addition.
        product = (branch * multiplier).to(PRODUCT_DTYPE).to(tl.float32)
        tl.store(output + offsets, skip + product, offsets < elements)

else:
    scaled_residual_add_kernel = None


def scaled_residual_add(
    residual: torch.Tensor,
    values: torch.Tensor,
    scale: torch.Tensor,
    residual_dtype: torch.dtype,
) -> torch.Tensor:
    if (
        triton is not None
        and residual.is_cuda
        and residual.is_contiguous()
        and values.is_contiguous()
        and scale.is_contiguous()
        and not torch.is_grad_enabled()
        and residual_dtype in (torch.float32, torch.bfloat16, torch.float16)
        and values.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and scale.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        dtypes = {
            torch.float32: tl.float32,
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
        }
        product_dtype = torch.promote_types(values.dtype, scale.dtype)
        output_dtype = torch.promote_types(residual_dtype, product_dtype)
        output = torch.empty(residual.shape, dtype=output_dtype, device=residual.device)
        with torch.cuda.device(residual.device):
            scaled_residual_add_kernel[(triton.cdiv(residual.numel(), 512),)](
                residual,
                values,
                scale,
                output,
                residual.numel(),
                scale.numel(),
                dtypes[residual_dtype],
                dtypes[product_dtype],
                512,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return output
    else:
        return residual.to(dtype=residual_dtype) + scale * values


if triton is not None:

    @triton.jit
    def streaming_layer_norm_kernel(
        values,
        residual,
        scale,
        weight,
        bias,
        normalized,
        summed,
        channels: tl.constexpr,
        epsilon: tl.constexpr,
        has_residual: tl.constexpr,
        product_dtype: tl.constexpr,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0)
        columns = tl.arange(0, block_size)
        mask = columns < channels
        offsets = row * channels + columns
        value = tl.load(values + offsets, mask, other=0).to(tl.float32)
        if has_residual:
            multiplier = tl.load(scale + columns, mask, other=0).to(tl.float32)
            skip = tl.load(residual + offsets, mask, other=0).to(tl.float32)
            # note (Zhang Yiyang): Preserve the scale multiplication's materialized dtype.
            product = (value * multiplier).to(product_dtype).to(tl.float32)
            value = skip + product
            tl.store(summed + offsets, value, mask)
        else:
            pass
        mean = tl.sum(value, 0) / channels
        difference = tl.where(mask, value - mean, 0)
        variance = tl.sum(difference * difference, 0) / channels
        inverse_std = tl.rsqrt(variance + epsilon)
        gamma = tl.load(weight + columns, mask, other=0).to(tl.float32)
        beta = tl.load(bias + columns, mask, other=0).to(tl.float32)
        output = (value - mean) * inverse_std * gamma + beta
        tl.store(normalized + offsets, output, mask)

else:
    streaming_layer_norm_kernel = None


def streaming_layer_norm(
    values: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    epsilon: float,
    output_dtype: torch.dtype,
    residual: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Normalize in FP32 and store the projection dtype, optionally adding a residual."""
    if residual is not None:
        assert scale is not None
    else:
        pass
    if triton is None:
        summed = (
            values.float() if residual is None else residual.float() + values * scale
        )
        normalized = torch.nn.functional.layer_norm(
            summed, (values.shape[-1],), weight.float(), bias.float(), epsilon
        )
        return normalized.to(output_dtype), summed if residual is not None else None
    else:
        channels = values.shape[-1]
        normalized = torch.empty(values.shape, device=values.device, dtype=output_dtype)
        summed = (
            None
            if residual is None
            else torch.empty_like(residual, dtype=torch.float32)
        )
        dtypes = {
            torch.float32: tl.float32,
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
        }
        product_dtype = (
            torch.float32
            if scale is None
            else torch.promote_types(values.dtype, scale.dtype)
        )
        with torch.cuda.device(values.device):
            streaming_layer_norm_kernel[(values.numel() // channels,)](
                values,
                residual,
                scale,
                weight,
                bias,
                normalized,
                summed,
                channels,
                epsilon,
                residual is not None,
                dtypes[product_dtype],
                triton.next_power_of_2(channels),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return normalized, summed


__all__ = [
    "apply_exact_interleaved_rope_inplace",
    "can_fuse_streaming_kv",
    "commit_streaming_kv_",
    "gather_streaming_kv",
    "prepare_streaming_attention",
    "scaled_residual_add",
    "streaming_layer_norm",
    "waveform_pcm16",
]
