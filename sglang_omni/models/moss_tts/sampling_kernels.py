# SPDX-License-Identifier: Apache-2.0
"""Graph-friendly seeded sampling kernels owned by MOSS-TTS."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.sampling.murmur_hash import fmix32, murmur3_mix, murmur_hash32
from sglang.srt.layers.sampler import multinomial_with_seed
from triton.language.extra import libdevice

_UINT32_MAX_F64 = tl.constexpr(float(torch.iinfo(torch.uint32).max))


@triton.jit
def seeded_gumbel_argmax_kernel(
    scores_ptr,
    seeds_ptr,
    positions_ptr,
    output_ptr,
    VOCAB_SIZE: tl.constexpr,
    SCORE_ROW_STRIDE: tl.constexpr,
    SCORE_COL_STRIDE: tl.constexpr,
    SEED_STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Generate seeded Gumbel noise and reduce one vocabulary row in one pass."""

    row = tl.program_id(0)
    token_ids = tl.arange(0, BLOCK_SIZE)
    valid = token_ids < VOCAB_SIZE
    seed = tl.load(seeds_ptr + row * SEED_STRIDE).to(tl.uint64)
    position = tl.load(positions_ptr + row * POSITION_STRIDE).to(tl.uint32)

    hash_value: tl.uint32 = 0
    hash_value = murmur3_mix(hash_value, (seed & 0xFFFFFFFF).to(tl.uint32))
    hash_value = murmur3_mix(
        hash_value,
        ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32),
    )
    hash_value = murmur3_mix(hash_value, position)
    hash_value = murmur3_mix(hash_value, token_ids.to(tl.uint32))
    hash_value ^= 16
    hash_value = fmix32(hash_value)

    # Match multinomial_with_seed exactly, including hash_value == UINT32_MAX.
    uniform = hash_value.to(tl.float64) / _UINT32_MAX_F64
    log_uniform = libdevice.log(uniform)
    # Clamp both ends like sglang's multinomial_with_seed: a uniform of exactly
    # 1 would give +inf noise and a NaN score against a -inf logprob, so the
    # top bucket is capped at the hash spacing (2 ** -32).
    log_uniform = tl.minimum(
        tl.maximum(log_uniform, -1.7976931348623157e308), -2.3283064365386963e-10
    )
    gumbel = -libdevice.log(-log_uniform)
    score = tl.load(
        scores_ptr + row * SCORE_ROW_STRIDE + token_ids * SCORE_COL_STRIDE,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float64)
    value = score + gumbel

    is_nan = value != value
    nan_index = tl.min(tl.where(valid & is_nan, token_ids, 2147483647), axis=0)
    non_nan_value = tl.where(valid & ~is_nan, value, -float("inf"))
    max_value = tl.max(non_nan_value, axis=0)
    max_index = tl.min(
        tl.where(
            valid & ~is_nan & (non_nan_value == max_value),
            token_ids,
            2147483647,
        ),
        axis=0,
    )
    tl.store(
        output_ptr + row,
        tl.where(nan_index != 2147483647, nan_index, max_index),
    )


def seeded_gumbel_argmax(
    scores: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Sample rows without materializing a full-vocabulary Gumbel tensor."""

    if scores.ndim != 2:
        raise ValueError(f"seeded Gumbel scores must be rank 2, got {scores.shape}")
    else:
        pass
    rows, vocab_size = scores.shape
    if seeds.shape != (rows,) or positions.shape != (rows,):
        raise ValueError("seeded Gumbel metadata shape mismatch")
    else:
        pass
    if scores.device.type != "cuda" or not (
        seeds.device == scores.device
        and positions.device == scores.device
        and output.device == scores.device
    ):
        raise ValueError("seeded_gumbel_argmax requires one CUDA device")
    else:
        pass
    if scores.dtype != torch.float32:
        raise TypeError(f"seeded Gumbel scores must be float32, got {scores.dtype}")
    else:
        pass
    if seeds.dtype != torch.int64 or positions.dtype != torch.int64:
        raise TypeError("seeded Gumbel seeds and positions must be int64")
    else:
        pass
    if output.dtype != torch.int64 or output.ndim != 1 or output.numel() < rows:
        raise ValueError(
            "seeded Gumbel output must be a sufficiently large int64 vector"
        )
    else:
        pass
    if output.stride(0) != 1:
        raise ValueError("seeded Gumbel output must have stride 1")
    else:
        pass

    block_size = triton.next_power_of_2(vocab_size)
    if block_size > 2048:
        raise ValueError(
            f"seeded Gumbel one-pass vocabulary exceeds 2048: {vocab_size}"
        )
    else:
        pass
    result = output[:rows]
    seeded_gumbel_argmax_kernel[(rows,)](
        scores,
        seeds,
        positions,
        result,
        VOCAB_SIZE=vocab_size,
        SCORE_ROW_STRIDE=scores.stride(0),
        SCORE_COL_STRIDE=scores.stride(1),
        SEED_STRIDE=seeds.stride(0),
        POSITION_STRIDE=positions.stride(0),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return result


@torch.compile(dynamic=True)
def multinomial_with_seed_and_token_ids(
    logprobs: torch.Tensor,
    seed: torch.Tensor,
    positions: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Seeded Gumbel-max using original vocabulary ids as RNG columns."""

    seed = seed.to(torch.uint64)
    hashed = murmur_hash32(seed, positions, token_ids)
    noise = hashed.to(torch.float64) / torch.iinfo(torch.uint32).max
    noise.log_().clamp_(min=torch.finfo(noise.dtype).min, max=-(2.0**-32)).neg_()
    noise.log_().neg_()
    noise.add_(logprobs.to(torch.float64))
    return torch.argmax(noise, dim=1)


_F64_MIN = tl.constexpr(-1.7976931348623157e308)
# Note (Jiaxin Deng): sglang caps log(uniform) at both ends, so a hash of
# UINT32_MAX no longer yields +inf gumbel; the fused draw follows the cap.
_F64_LOG_CAP = tl.constexpr(-(2.0**-32))

# Note (Jiaxin Deng): single-block cap; larger vocabularies keep the sort-based
# path because one program can no longer hold the row.
MAX_FUSED_SAMPLE_VOCAB = 2048


# note (Zhang Yiyang): A warp-sized prefix covers the default top-k with room for ties.
PARTIAL_SAMPLE_CANDIDATES = 32
HAS_TRITON_TOPK = hasattr(tl, "topk")


@triton.jit
def draw_sorted_sample(
    skey,
    top_k,
    top_p,
    seed,
    position,
    VOCAB: tl.constexpr,
    SORT_BLOCK: tl.constexpr,
):
    s_idx = tl.full((), 4294967295, tl.int64) - (skey - ((skey >> 32) << 32))
    s_bits_orderable = (skey >> 32) + tl.full((), 2147483648, tl.int64)
    s_bits = s_bits_orderable.to(tl.int32)
    s_bits = s_bits ^ (((~s_bits) >> 31) | -2147483648)
    s_scores = s_bits.to(tl.float32, bitcast=True)
    lane = tl.arange(0, SORT_BLOCK)
    s_valid = lane < VOCAB
    s_scores = tl.where(s_valid, s_scores, -float("inf"))

    k_active = (top_k > 0) & (top_k < VOCAB)
    k_clamped = tl.minimum(tl.maximum(top_k, 1), VOCAB)
    kth = tl.sum(tl.where(lane.to(tl.int64) == k_clamped - 1, s_scores, 0.0), axis=0)
    threshold = tl.where(k_active, kth, -float("inf"))
    masked_sorted = tl.where(s_scores < threshold, -float("inf"), s_scores)

    p_active = (top_p > 0.0) & (top_p < 1.0)
    row_max = tl.max(masked_sorted, axis=0)
    finite_max = row_max > -float("inf")
    # Note (Jiaxin Deng): masking on == -inf lets NaN and +inf lanes poison z the
    # way torch.softmax poisons the baseline row, so both fall back identically.
    exp_term = tl.where(
        masked_sorted == -float("inf"),
        0.0,
        tl.exp(masked_sorted - tl.where(finite_max, row_max, 0.0)),
    )
    z = tl.sum(exp_term, axis=0)
    probs_sorted = tl.where(z > 0, exp_term / z, 0.0)
    inclusive = tl.cumsum(probs_sorted, axis=0)
    remove = ((inclusive - probs_sorted) > top_p) & p_active
    final_sorted = tl.where(remove, -float("inf"), masked_sorted)

    # Match multinomial_with_seed exactly, including hash_value == UINT32_MAX;
    # the hash keys on original token ids so lane order is irrelevant.
    hash_value: tl.uint32 = 0
    hash_value = murmur3_mix(hash_value, (seed & 0xFFFFFFFF).to(tl.uint32))
    hash_value = murmur3_mix(hash_value, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    hash_value = murmur3_mix(hash_value, position)
    hash_value = murmur3_mix(hash_value, s_idx.to(tl.uint32))
    hash_value ^= 16
    hash_value = fmix32(hash_value)
    uniform = hash_value.to(tl.float64) / _UINT32_MAX_F64
    log_uniform = tl.minimum(tl.maximum(libdevice.log(uniform), _F64_MIN), _F64_LOG_CAP)
    gumbel = -libdevice.log(-log_uniform)
    value = final_sorted.to(tl.float64) + gumbel

    is_nan = value != value
    nan_index = tl.min(tl.where(s_valid & is_nan, s_idx, 2147483647), axis=0)
    non_nan = tl.where(s_valid & ~is_nan, value, -float("inf"))
    max_value = tl.max(non_nan, axis=0)
    max_index = tl.min(
        tl.where(s_valid & ~is_nan & (non_nan == max_value), s_idx, 2147483647),
        axis=0,
    )
    sampled = tl.where(nan_index != 2147483647, nan_index, max_index)

    return sampled, z


FOUR_WARP_SQUARE_SUM_COLUMN_BITS = (0, 1, 2, 10, 7, 6, 5, 4, 3, 9, 8)
SEAM_NORM_WIDTH = 2 ** len(FOUR_WARP_SQUARE_SUM_COLUMN_BITS)
# note (zhaochenyang20): the four-warp kernels' 16-byte loads give a thread those 8-column runs only for 2-byte rows (an fp32 row splits into 4-column runs and another tree), and the seam is proven on bf16 rows.
SEAM_NORM_DTYPE = torch.bfloat16
# Axes of a row's [2] * 11 view, column bit 10 first, ordered so that the bit paired first is last and every level sums the last axis.
SQUARE_SUM_PAIR_ORDER = tl.constexpr(
    tuple(
        len(FOUR_WARP_SQUARE_SUM_COLUMN_BITS) - 1 - bit
        for bit in reversed(FOUR_WARP_SQUARE_SUM_COLUMN_BITS)
    )
)
SQUARE_SUM_PAIR_SHAPE = tl.constexpr((2,) * len(FOUR_WARP_SQUARE_SUM_COLUMN_BITS))
SQUARE_SUM_LEVELS = tl.constexpr(len(FOUR_WARP_SQUARE_SUM_COLUMN_BITS))
# note (zhaochenyang20): the unfused kernels compile without fp fusion, so their squares and their epsilon add are separately rounded; these PTX instructions carry an explicit rounding mode, which ptxas never contracts into an fma, unlike libdevice's mul_rn, which flushes subnormal squares here.
ROUNDED_MULTIPLY = tl.constexpr("mul.rn.f32 $0, $1, $2;")
ROUNDED_ADD = tl.constexpr("add.rn.f32 $0, $1, $2;")


@triton.jit
def uncontracted(instruction: tl.constexpr, left, right):
    """Return left and right combined by one round-to-nearest fp32 PTX instruction."""
    return tl.inline_asm_elementwise(
        instruction,
        "=r,r,r",
        [left, right],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def four_warp_square_sum(values):
    """Return the sum of a 2048-column row's squares in the order the four-warp rounded RMSNorm kernels add them.

    Each level is one two-operand fp32 add per pair, so the sum does not depend on this kernel's layout.
    """
    pairs = tl.permute(
        tl.reshape(
            uncontracted(ROUNDED_MULTIPLY, values, values), SQUARE_SUM_PAIR_SHAPE
        ),
        SQUARE_SUM_PAIR_ORDER,
    )
    for _ in tl.static_range(SQUARE_SUM_LEVELS):
        pairs = tl.sum(pairs, axis=-1)
    return pairs


@triton.jit
def finish_seam(feedback, row, seam, EPS: tl.constexpr):
    # The donor's four-warp BF16 reduction order differs from the local norm.
    # Both round the residual and conditioning additions to BF16 at the same points.
    col = tl.arange(0, 2048)
    idx = row * 2048 + col
    hidden = tl.load(seam[0] + idx).to(tl.float32)
    if len(seam) >= 5:
        block = tl.load(seam[4] + idx).to(tl.float32)
        hidden = (hidden + block).to(tl.bfloat16).to(tl.float32)
    else:
        pass
    if len(seam) == 6:
        previous = tl.load(seam[5] + idx).to(tl.float32)
        feedback = (previous + feedback).to(tl.bfloat16).to(tl.float32)
    else:
        pass
    value = (hidden + feedback).to(tl.bfloat16).to(tl.float32)
    tl.store(seam[2] + idx, value)
    squares = four_warp_square_sum(value)
    variance = uncontracted(
        ROUNDED_MULTIPLY, squares, tl.full((), 1.0 / 2048, tl.float32)
    )
    scale = tl.rsqrt(uncontracted(ROUNDED_ADD, variance, tl.full((), EPS, tl.float32)))
    weight = tl.load(seam[1] + col).to(tl.float32)
    tl.store(seam[3] + idx, (value * scale) * weight)
    return feedback


@triton.jit(do_not_specialize=["position_offset", "output_channel_stride"])
def fused_seeded_sample_kernel(
    logits_ptr,
    temperature_ptr,
    top_p_ptr,
    top_k_ptr,
    seeds_ptr,
    positions_ptr,
    repetition_penalty_ptr,
    history_ptr,
    position_offset,
    output_ptr,
    output_channel_stride,
    VOCAB: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    CHANNELS: tl.constexpr,
    CHANNEL_STRIDE: tl.constexpr,
    HISTORY_ROW_STRIDE: tl.constexpr,
    HISTORY_CHANNEL_STRIDE: tl.constexpr,
    HISTORY_COL_STRIDE: tl.constexpr,
    HAS_HISTORY: tl.constexpr,
    HAS_POSITION_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PARTIAL: tl.constexpr,
    PARTIAL_BLOCK: tl.constexpr,
    FRAME_STRIDE: tl.constexpr = 0,
    feedback_ptr=None,
    weights=(),
    arrivals_ptr=None,
    HIDDEN: tl.constexpr = 0,
    seam=(),
    EPS: tl.constexpr = 0.0,
    UPDATE_HISTORY: tl.constexpr = False,
    logprobs_ptr=None,
    LOGPROB_ROW_STRIDE: tl.constexpr = 0,
    LOGPROB_CHANNEL_STRIDE: tl.constexpr = 0,
    FULL_VOCAB: tl.constexpr = False,
):
    row = tl.program_id(0)
    channel = tl.program_id(1) if CHANNELS > 1 else 0
    idx = tl.arange(0, BLOCK)
    valid = idx < VOCAB

    logits = tl.load(
        logits_ptr + row * ROW_STRIDE + channel * CHANNEL_STRIDE + idx,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    if HAS_HISTORY:
        penalty = tl.load(repetition_penalty_ptr + row).to(tl.float32)
        seen = tl.load(
            history_ptr
            + row * HISTORY_ROW_STRIDE
            + channel * HISTORY_CHANNEL_STRIDE
            + idx * HISTORY_COL_STRIDE,
            mask=valid,
            other=False,
        )
        # note (Zhang Yiyang): Preserve the FP32 torch division before sampling.
        penalized = tl.where(logits < 0, logits * penalty, tl.div_rn(logits, penalty))
        logits = tl.where(seen, penalized, logits)
    else:
        pass

    temp = tl.load(temperature_ptr + row).to(tl.float32)
    top_p = tl.load(top_p_ptr + row).to(tl.float32)
    top_k = tl.load(top_k_ptr + row).to(tl.int64)
    do_sample = temp > 0
    safe_temp = tl.where(do_sample, temp, 1.0)
    scores = logits / safe_temp

    seed = tl.load(seeds_ptr + row).to(tl.uint64)
    position = tl.load(positions_ptr + row).to(tl.uint32)
    position += channel
    if HAS_POSITION_OFFSET:
        position += position_offset
    else:
        pass
    if FULL_VOCAB:
        # Neutral RL sampling (top_p=1, top_k=-1) needs no vocabulary sorting.
        exact_scores = tl.div_rn(logits, safe_temp)
        row_max = tl.max(tl.where(valid, exact_scores, -float("inf")), axis=0)
        finite_max = row_max > -float("inf")
        shifted = tl.where(
            valid,
            exact_scores - tl.where(finite_max, row_max, 0.0),
            -float("inf"),
        )
        z = tl.sum(tl.where(valid, tl.exp(shifted), 0.0), axis=0)
        hash_value: tl.uint32 = 0
        hash_value = murmur3_mix(hash_value, (seed & 0xFFFFFFFF).to(tl.uint32))
        hash_value = murmur3_mix(
            hash_value, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
        )
        hash_value = murmur3_mix(hash_value, position)
        hash_value = murmur3_mix(hash_value, idx.to(tl.uint32))
        hash_value ^= 16
        hash_value = fmix32(hash_value)
        uniform = hash_value.to(tl.float64) / _UINT32_MAX_F64
        log_uniform = tl.minimum(
            tl.maximum(libdevice.log(uniform), _F64_MIN), _F64_LOG_CAP
        )
        gumbel = -libdevice.log(-log_uniform)
        gumbel_scores = exact_scores.to(tl.float64) + gumbel
        is_nan = gumbel_scores != gumbel_scores
        nan_index = tl.min(
            tl.where(valid & is_nan, idx.to(tl.int64), 2147483647), axis=0
        )
        non_nan = tl.where(valid & ~is_nan, gumbel_scores, -float("inf"))
        max_value = tl.max(non_nan, axis=0)
        max_index = tl.min(
            tl.where(
                valid & ~is_nan & (non_nan == max_value), idx.to(tl.int64), 2147483647
            ),
            axis=0,
        )
        sampled = tl.where(nan_index != 2147483647, nan_index, max_index)
    else:
        # Note (Jiaxin Deng): key packs orderable score bits above a complemented
        # index so equal scores keep input order, matching cub's stable radix sort
        # (torch.sort) bit-for-bit at nucleus tie boundaries. -0.0 canonicalizes to
        # +0.0 first: the zeros compare equal numerically, so bit-distinct keys
        # would break that input-order tie rule.
        key_scores = tl.where(scores == 0.0, 0.0, scores)
        bits = key_scores.to(tl.int32, bitcast=True)
        orderable = (bits ^ ((bits >> 31) | -2147483648)).to(tl.uint32).to(tl.int64)
        biased = orderable - tl.full((), 2147483648, tl.int64)
        idx64 = idx.to(tl.int64)
        inv_idx = tl.full((), 4294967295, tl.int64) - idx64
        key = (biased << 32) + inv_idx
        key = tl.where(
            valid, key, tl.full(key.shape, -9223372036854775807, tl.int64)
        )
        if USE_PARTIAL and BLOCK > PARTIAL_BLOCK:
            if (top_k > 0) & (top_k < PARTIAL_BLOCK):
                partial_keys = tl.topk(key, PARTIAL_BLOCK)
                partial_orderable = (partial_keys >> 32) + tl.full(
                    (), 2147483648, tl.int64
                )
                partial_bits = partial_orderable.to(tl.int32)
                partial_bits ^= ((~partial_bits) >> 31) | -2147483648
                partial_scores = partial_bits.to(tl.float32, bitcast=True)
                partial_lanes = tl.arange(0, PARTIAL_BLOCK)
                kth = tl.sum(
                    tl.where(
                        partial_lanes.to(tl.int64) == top_k - 1, partial_scores, 0.0
                    ),
                    axis=0,
                )
                no_nan = (
                    tl.sum(((scores != scores) & valid).to(tl.int32), axis=0) == 0
                )
                finite_max = tl.max(scores, axis=0) < float("inf")
                # note (Zhang Yiyang): Every tie at the cutoff must fit in the selected prefix.
                fits = (tl.min(partial_scores, axis=0) < kth) & no_nan & finite_max
                if fits:
                    sampled, z = draw_sorted_sample(
                        partial_keys,
                        top_k,
                        top_p,
                        seed,
                        position,
                        VOCAB,
                        PARTIAL_BLOCK,
                    )
                else:
                    sampled, z = draw_sorted_sample(
                        tl.sort(key, descending=True),
                        top_k,
                        top_p,
                        seed,
                        position,
                        VOCAB,
                        BLOCK,
                    )
            else:
                sampled, z = draw_sorted_sample(
                    tl.sort(key, descending=True),
                    top_k,
                    top_p,
                    seed,
                    position,
                    VOCAB,
                    BLOCK,
                )
        else:
            sampled, z = draw_sorted_sample(
                tl.sort(key, descending=True), top_k, top_p, seed, position, VOCAB, BLOCK
            )

    # Note (Jiaxin Deng): torch.argmax ranks NaN above every number, so a NaN row
    # must select its first NaN lane; comparing against a NaN max matches none.
    logit_is_nan = logits != logits
    nan_greedy = tl.min(tl.where(valid & logit_is_nan, idx, 2147483647), axis=0)
    finite = valid & ~logit_is_nan
    max_logit = tl.max(tl.where(finite, logits, -float("inf")), axis=0)
    finite_greedy = tl.min(
        tl.where(finite & (logits == max_logit), idx, 2147483647), axis=0
    )
    greedy = tl.where(nan_greedy != 2147483647, nan_greedy, finite_greedy)
    use_fallback = (~do_sample) | (z <= 0) | (z != z)
    result = tl.where(use_fallback, greedy.to(tl.int64), sampled)
    if UPDATE_HISTORY:
        # note (Zhang Yiyang): Each row/channel has one writer; the next decode reads after this kernel.
        tl.store(
            history_ptr
            + row * HISTORY_ROW_STRIDE
            + channel * HISTORY_CHANNEL_STRIDE
            + result * HISTORY_COL_STRIDE,
            True,
            mask=penalty != 1.0,
        )
    else:
        pass
    if FRAME_STRIDE:
        tl.store(output_ptr + row * FRAME_STRIDE + channel, result)
    else:
        tl.store(output_ptr + channel * output_channel_stride + row, result)
    if FULL_VOCAB:
        selected = tl.sum(tl.where(valid & (idx.to(tl.int64) == result), shifted, 0.0), axis=0)
        tl.store(
            logprobs_ptr + row * LOGPROB_ROW_STRIDE + channel * LOGPROB_CHANNEL_STRIDE,
            selected - tl.log(z),
        )
    else:
        pass
    if HIDDEN:
        # Each head publishes its code in a separate 16-bit field. Only the
        # last arrival gathers the embeddings, in their original head order.
        field = (result.to(tl.int64) + 1) << (16 * channel)
        if CHANNELS > 1:
            previous = tl.atomic_add(arrivals_ptr + row, field, sem="relaxed")
            complete = True
            word = previous + field
            for h in tl.static_range(CHANNELS):
                complete = complete & (((word >> (16 * h)) & 65535) != 0)
        else:
            word = field
            complete = True
        if complete:
            if CHANNELS > 1:
                tl.atomic_xchg(arrivals_ptr + row, 0)
            else:
                pass
            tile: tl.constexpr = HIDDEN if len(seam) else 256
            for start in range(0, HIDDEN, tile):
                col = start + tl.arange(0, tile)
                total = tl.full((tile,), 0, tl.float32)
                for h in tl.static_range(CHANNELS):
                    code = ((word >> (16 * h)) & 65535) - 1
                    value = tl.load(
                        weights[h] + code * HIDDEN + col, col < HIDDEN, other=0
                    )
                    total = (
                        (total + value.to(tl.float32))
                        .to(feedback_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                if len(seam):
                    total = finish_seam(total, row, seam, EPS)
                else:
                    pass
                tl.store(feedback_ptr + row * HIDDEN + col, total, col < HIDDEN)
        else:
            pass
    else:
        pass


def sample_seeded_fused(
    logits: torch.Tensor,
    *,
    temperature: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    repetition_penalty: torch.Tensor | None = None,
    history: torch.Tensor | None = None,
    position_offset: int = 0,
    frames: torch.Tensor | None = None,
    feedback: torch.Tensor | None = None,
    weights: tuple[torch.Tensor, ...] = (),
    arrivals: torch.Tensor | None = None,
    seam: tuple[torch.Tensor, ...] = (),
    seam_epsilon: float = 0.0,
    update_history: bool = False,
    full_vocab_logprobs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel seeded sampler for vocab <= 2048.

    Numerically equivalent to :func:`sample_seeded_branchless` rather than bit
    identical by construction: the in-kernel softmax and cumsum reduce in a
    different order than aten, so at an exact nucleus boundary the kept set may
    differ by the boundary token. The tie order (input order), the greedy and
    NaN fallbacks, and the seeded draw are exact.

    ``update_history`` records the selected code for non-unit penalties.
    The default leaves the supplied history unchanged.
    """

    assert logits.ndim in (2, 3)
    rows, vocab = logits.shape[0], logits.shape[-1]
    channels = logits.shape[1] if logits.ndim == 3 else 1
    if vocab > MAX_FUSED_SAMPLE_VOCAB:
        raise ValueError(
            f"fused seeded sampler supports vocab <= {MAX_FUSED_SAMPLE_VOCAB}, got {vocab}"
        )
    else:
        pass
    if rows == 0:
        return torch.empty(logits.shape[:-1], device=logits.device, dtype=torch.int64)
    else:
        pass
    if (
        top_k.dtype.is_floating_point
        or top_k.dtype.is_complex
        or top_k.dtype == torch.bool
    ):
        raise TypeError(f"top_k must be an integer tensor, got {top_k.dtype}")
    else:
        pass
    top_k = top_k.to(torch.int64)
    logits = logits.contiguous()
    assert history is None or repetition_penalty is not None
    assert not update_history or history is not None
    if repetition_penalty is not None:
        repetition_penalty = repetition_penalty.float().contiguous()
    else:
        pass
    # note (Zhang Yiyang): Each channel remains contiguous for prefill prediction writes.
    if frames is None:
        out = torch.empty(
            (channels, rows) if logits.ndim == 3 else (rows,),
            device=logits.device,
            dtype=torch.int64,
        )
    else:
        assert frames.shape == (rows, channels) and frames.stride(1) == 1
        assert feedback is None or (
            channels <= 3 and len(weights) == channels and arrivals is not None
        )
        out = frames
    block = triton.next_power_of_2(vocab)
    fused_seeded_sample_kernel[(rows, channels)](
        logits,
        temperature.float().contiguous(),
        top_p.float().contiguous(),
        top_k.contiguous(),
        seeds.to(torch.int64).contiguous(),
        positions.to(torch.int64).contiguous(),
        repetition_penalty,
        history,
        position_offset,
        out,
        rows if logits.ndim == 3 else 0,
        VOCAB=vocab,
        ROW_STRIDE=logits.stride(0),
        CHANNELS=channels,
        CHANNEL_STRIDE=logits.stride(1) if logits.ndim == 3 else 0,
        HISTORY_ROW_STRIDE=history.stride(0) if history is not None else 0,
        HISTORY_CHANNEL_STRIDE=(
            history.stride(1) if history is not None and logits.ndim == 3 else 0
        ),
        HISTORY_COL_STRIDE=history.stride(-1) if history is not None else 0,
        HAS_HISTORY=history is not None,
        HAS_POSITION_OFFSET=position_offset != 0,
        BLOCK=block,
        USE_PARTIAL=HAS_TRITON_TOPK,
        PARTIAL_BLOCK=PARTIAL_SAMPLE_CANDIDATES,
        FRAME_STRIDE=0 if frames is None else frames.stride(0),
        feedback_ptr=feedback,
        weights=weights,
        arrivals_ptr=arrivals,
        HIDDEN=0 if feedback is None else feedback.shape[1],
        seam=seam,
        EPS=seam_epsilon,
        UPDATE_HISTORY=update_history,
        logprobs_ptr=full_vocab_logprobs,
        LOGPROB_ROW_STRIDE=(
            full_vocab_logprobs.stride(0) if full_vocab_logprobs is not None else 0
        ),
        LOGPROB_CHANNEL_STRIDE=(
            full_vocab_logprobs.stride(1)
            if full_vocab_logprobs is not None and logits.ndim == 3
            else 0
        ),
        FULL_VOCAB=full_vocab_logprobs is not None,
        num_warps=8 if block >= 1024 else 4,
    )
    if frames is not None:
        return frames
    else:
        pass
    return out.transpose(0, 1) if logits.ndim == 3 else out


def sample_seeded_branchless(
    logits: torch.Tensor,
    *,
    temperature: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Seeded temperature/top-k/top-p sampling without host control flow."""

    vocab = logits.shape[-1]
    do_sample = temperature > 0
    safe_temp = torch.where(do_sample, temperature, torch.ones_like(temperature))
    scores = logits / safe_temp.unsqueeze(1)

    k_active = (top_k > 0) & (top_k < vocab)
    k_clamped = top_k.clamp(min=1, max=vocab)
    # Note (Jiaxin Deng): an unstable sort leaves the tie order backend dependent
    # (a two lane row reverses on cu130) and that picks the token at a nucleus edge.
    sorted_scores, sorted_indices = torch.sort(
        scores, descending=True, dim=-1, stable=True
    )
    kth = sorted_scores.gather(1, (k_clamped - 1).unsqueeze(1))
    threshold = torch.where(
        k_active.unsqueeze(1), kth, torch.full_like(kth, float("-inf"))
    )
    scores = scores.masked_fill(scores < threshold, float("-inf"))

    p_active = (top_p > 0.0) & (top_p < 1.0)
    sorted_masked = sorted_scores.masked_fill(sorted_scores < threshold, float("-inf"))
    probs_sorted = torch.softmax(sorted_masked, dim=-1)
    cumulative = torch.cumsum(probs_sorted, dim=-1)
    remove = cumulative > top_p.unsqueeze(1)
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    remove = remove & p_active.unsqueeze(1)
    remove_scattered = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, sorted_indices, remove
    )
    scores = scores.masked_fill(remove_scattered, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    sampled = multinomial_with_seed(scores, seeds, positions).view(-1)
    fallback = (~do_sample) | (probs.sum(dim=-1) <= 0)
    return torch.where(fallback, torch.argmax(logits, dim=-1), sampled)


__all__ = [
    "MAX_FUSED_SAMPLE_VOCAB",
    "multinomial_with_seed_and_token_ids",
    "sample_seeded_branchless",
    "sample_seeded_fused",
    "seeded_gumbel_argmax",
]
