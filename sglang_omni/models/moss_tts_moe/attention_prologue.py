# SPDX-License-Identifier: Apache-2.0
"""Exact BF16 decode QK normalization, rotary embedding and KV cache storage."""

import torch
import triton
import triton.language as tl
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.models.qwen3 import Qwen3Attention


@triton.jit
def warp_qk_norm_scale(
    first: tl.tensor, second: tl.tensor, epsilon: tl.constexpr
) -> tl.tensor:
    # note (Zhang Yiyang): Match SGLang QK-norm's four contiguous values per lane and descending butterfly reduction.
    values = tl.reshape(tl.cat(first, second, dim=1), (first.shape[0], 32, 2, 2))
    even, odd = tl.split(values)
    value0, value2 = tl.split(even)
    value1, value3 = tl.split(odd)
    squares = value0 * value0
    squares = tl.fma(value1, value1, squares)
    squares = tl.fma(value2, value2, squares)
    squares = tl.fma(value3, value3, squares)
    lanes = tl.arange(0, 32)[None, :]
    for shift in tl.static_range(5):
        peers = tl.broadcast_to(lanes ^ (16 >> shift), squares.shape)
        squares = squares + tl.gather(squares, peers, axis=1)
    total = tl.sum(tl.where(lanes == 0, squares, 0.0), axis=1)
    return tl.rsqrt(tl.fma(total, 1.0 / 128, epsilon))


@triton.jit
def qk_norm_rope_store_kernel(
    qkv: tl.tensor,
    query: tl.tensor,
    key_cache: tl.tensor,
    value_cache: tl.tensor,
    query_norm_weight: tl.tensor,
    key_norm_weight: tl.tensor,
    cos_sin_cache: tl.tensor,
    positions: tl.tensor,
    cache_locations: tl.tensor,
    qkv_row_stride: int,
    key_cache_row_stride: int,
    value_cache_row_stride: int,
    cos_sin_row_stride: int,
    query_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    epsilon: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    head = tl.program_id(1)
    half_dim: tl.constexpr = head_dim // 2
    columns = tl.arange(0, half_dim)
    value_columns = tl.arange(0, head_dim)
    is_query = columns * 0 + head < query_heads
    is_key = columns * 0 + head >= query_heads
    is_value = value_columns * 0 + head >= query_heads
    position = tl.load(positions + token)
    location = tl.load(cache_locations + token)
    source = qkv + token * qkv_row_stride + head * head_dim
    first = tl.load(source + columns).to(tl.float32)
    second = tl.load(source + half_dim + columns).to(tl.float32)
    value = tl.load(source + kv_heads * head_dim + value_columns, mask=is_value)
    cos = tl.load(cos_sin_cache + position * cos_sin_row_stride + columns).to(
        tl.float32
    )
    sin = tl.load(
        cos_sin_cache + position * cos_sin_row_stride + half_dim + columns
    ).to(tl.float32)
    first_weight = tl.where(
        is_query,
        tl.load(query_norm_weight + columns),
        tl.load(key_norm_weight + columns),
    ).to(tl.float32)
    second_weight = tl.where(
        is_query,
        tl.load(query_norm_weight + half_dim + columns),
        tl.load(key_norm_weight + half_dim + columns),
    ).to(tl.float32)
    scale = tl.sum(warp_qk_norm_scale(first[None, :], second[None, :], epsilon), axis=0)
    # note (zhaochenyang20): the separate QK-norm kernel stores bf16 before RoPE reads it, so the normalized head rounds here too.
    first = (first * scale * first_weight).to(qkv.dtype.element_ty).to(tl.float32)
    second = (second * scale * second_weight).to(qkv.dtype.element_ty).to(tl.float32)
    rotated_first = tl.fma(first, cos, -(second * sin)).to(query.dtype.element_ty)
    rotated_second = tl.fma(second, cos, first * sin).to(query.dtype.element_ty)
    query_row = query + token * (query_heads * head_dim) + head * head_dim
    tl.store(query_row + columns, rotated_first, mask=is_query)
    tl.store(query_row + half_dim + columns, rotated_second, mask=is_query)
    key_row = (
        key_cache + location * key_cache_row_stride + (head - query_heads) * head_dim
    )
    tl.store(key_row + columns, rotated_first, mask=is_key)
    tl.store(key_row + half_dim + columns, rotated_second, mask=is_key)
    value_row = (
        value_cache
        + location * value_cache_row_stride
        + (head - query_heads) * head_dim
    )
    tl.store(value_row + value_columns, value, mask=is_value)


def qk_norm_rope_store(
    qkv: torch.Tensor,
    query_norm: RMSNorm,
    key_norm: RMSNorm,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cache_locations: torch.Tensor,
    query_heads: int,
) -> torch.Tensor:
    """Return the normed NeoX-rotated query heads and write each token's key/value heads to its cache row."""
    kv_heads, head_dim = key_cache.shape[1:]
    assert head_dim == 128
    assert query_norm.variance_epsilon == key_norm.variance_epsilon
    assert qkv.shape[1] == (query_heads + 2 * kv_heads) * head_dim
    query = qkv.new_empty((qkv.shape[0], query_heads * head_dim))
    qk_norm_rope_store_kernel[(qkv.shape[0], query_heads + kv_heads)](
        qkv,
        query,
        key_cache,
        value_cache,
        query_norm.weight,
        key_norm.weight,
        cos_sin_cache,
        positions,
        cache_locations,
        qkv.stride(0),
        key_cache.stride(0),
        value_cache.stride(0),
        cos_sin_cache.stride(0),
        query_heads,
        kv_heads,
        head_dim,
        query_norm.variance_epsilon,
        num_warps=1,
    )
    return query


class MossTTSMoEAttention(Qwen3Attention):
    fuse_decode_prologue: bool = False

    @classmethod
    def from_attention(cls, attention: Qwen3Attention) -> "MossTTSMoEAttention":
        adapter = cls.__new__(cls)
        adapter.__dict__ = attention.__dict__.copy()
        adapter.fuse_decode_prologue = True
        return adapter

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if (
            not self.fuse_decode_prologue
            or not forward_batch.forward_mode.is_decode()
            or hidden_states.dtype != torch.bfloat16
            or forward_batch.spec_info is not None
            or not torch.cuda.is_current_stream_capturing()
        ):
            return super().forward(positions, hidden_states, forward_batch)
        else:
            pass
        backend = get_attn_backend()
        if not isinstance(backend, FlashInferAttnBackend):
            return super().forward(positions, hidden_states, forward_batch)
        elif (
            backend.flashinfer_kv_cache_dtype != torch.bfloat16
            or backend.decode_uses_dequant_workspace
            or backend.is_dllm_model
            or backend.use_sliding_window_kv_pool
            or backend.dispatch_reason is not None
            or backend.num_wrappers != 1
            or backend.kv_index_translator is None
            or backend.kv_index_translator.is_translating
            or backend.page_size != 1
            or forward_batch.req_pool_indices is None
            or forward_batch.seq_lens is None
        ):
            return super().forward(positions, hidden_states, forward_batch)
        else:
            pass
        key_cache, value_cache = backend.token_to_kv_pool.get_kv_buffer(
            self.attn.layer_id
        )
        if self.head_dim != 128 or any(
            cache.dtype != torch.bfloat16
            or cache.shape[1:] != (self.num_kv_heads, self.head_dim)
            or cache.stride()[1:] != (self.head_dim, 1)
            for cache in (key_cache, value_cache)
        ):
            return super().forward(positions, hidden_states, forward_batch)
        else:
            pass
        packed_query_key_value, _ = self.qkv_proj(hidden_states)
        query = qk_norm_rope_store(
            packed_query_key_value,
            self.q_norm,
            self.k_norm,
            self.rotary_emb.cos_sin_cache,
            positions,
            key_cache,
            value_cache,
            forward_batch.out_cache_loc,
            self.num_heads,
        )
        attention = self.attn(query, None, None, forward_batch, save_kv_cache=False)
        output, _ = self.o_proj(attention)
        return output
