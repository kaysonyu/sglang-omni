# SPDX-License-Identifier: Apache-2.0
"""Exact QK normalization and rotary cache writes across local head layouts."""

import pytest
import torch
from sglang.kernels.ops.attention.rope import apply_rope_with_cos_sin_cache_inplace
from sglang.kernels.ops.layernorm.norm import fused_inplace_qknorm
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.qwen3 import Qwen3Attention

from sglang_omni.models.moss_tts_moe.attention_prologue import (
    MossTTSMoEAttention,
    qk_norm_rope_store,
)


def test_opt_in_adapter_keeps_native_module_and_parameter_identity() -> None:
    original = Qwen3Attention.__new__(Qwen3Attention)
    torch.nn.Module.__init__(original)
    original.register_parameter("probe", torch.nn.Parameter(torch.ones(3)))
    adapter = MossTTSMoEAttention.from_attention(original)
    assert type(original) is Qwen3Attention
    assert not getattr(original, "fuse_decode_prologue", False)
    assert adapter.fuse_decode_prologue
    assert adapter.probe is original.probe
    assert list(adapter.state_dict()) == list(original.state_dict())


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="SM120 decode prologue",
)
@pytest.mark.parametrize("query_heads,kv_heads", [(16, 8), (8, 4), (4, 2)])
@pytest.mark.parametrize("rows", [1, 13, 64])
def test_prologue_preserves_native_rounding_and_untouched_cache_rows(
    query_heads: int, kv_heads: int, rows: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(153)
    width = (query_heads + 2 * kv_heads) * 128
    packed = torch.randn(
        rows, width + 128, generator=generator, device="cuda"
    ).bfloat16()[:, :width]
    query_norm, key_norm = [
        RMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    with torch.no_grad():
        for norm in (query_norm, key_norm):
            norm.weight.copy_(
                1 + 0.1 * torch.randn(128, generator=generator, device="cuda")
            )
    angles = torch.arange(4096, device="cuda", dtype=torch.float32)[:, None] / (
        1e6 ** (torch.arange(0, 128, 2, device="cuda", dtype=torch.float32) / 128)
    )
    rotary_cache = torch.cat((angles.cos(), angles.sin()), -1)
    positions = torch.randint(0, 4096, (rows,), generator=generator, device="cuda")
    locations = torch.randperm(rows * 3 + 17, generator=generator, device="cuda")[:rows]
    key_cache = torch.full(
        (rows * 3 + 17, kv_heads, 128),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    value_cache = key_cache.clone()
    expected_keys, expected_values = key_cache.clone(), value_cache.clone()
    heads = packed.clone().view(rows, query_heads + 2 * kv_heads, 128)
    query, key, value = heads.split([query_heads, kv_heads, kv_heads], dim=1)
    fused_inplace_qknorm(query, key, query_norm.weight, key_norm.weight, eps=1e-6)
    apply_rope_with_cos_sin_cache_inplace(
        positions=positions, q=query, k=key, cos_sin_cache=rotary_cache, is_neox=True
    )
    expected_keys.index_copy_(0, locations, key)
    expected_values.index_copy_(0, locations, value)
    with torch.inference_mode():
        eager = qk_norm_rope_store(
            packed,
            query_norm,
            key_norm,
            rotary_cache,
            positions,
            key_cache,
            value_cache,
            locations,
            query_heads,
        )
        assert torch.equal(eager.view_as(query), query)
        assert torch.equal(key_cache.view(torch.uint8), expected_keys.view(torch.uint8))
        assert torch.equal(
            value_cache.view(torch.uint8), expected_values.view(torch.uint8)
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = qk_norm_rope_store(
                packed,
                query_norm,
                key_norm,
                rotary_cache,
                positions,
                key_cache,
                value_cache,
                locations,
                query_heads,
            )
        for _ in range(2):
            graph.replay()
            assert torch.equal(captured, eager)
            assert torch.equal(
                key_cache.view(torch.uint8), expected_keys.view(torch.uint8)
            )
            assert torch.equal(
                value_cache.view(torch.uint8), expected_values.view(torch.uint8)
            )
