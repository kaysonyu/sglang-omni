# SPDX-License-Identifier: Apache-2.0
"""Chronological streaming cache fusion, mutation, and fallback coverage."""

from __future__ import annotations

import copy

import pytest
import torch

from sglang_omni.models.moss_tts import attention as attention_impl
from sglang_omni.models.moss_tts import vocoder_kernels as kernels
from sglang_omni.models.moss_tts.audio_tokenizer import RotaryEmbedding

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA is required",
)


def assert_bytes_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    )


def make_inputs(batch, heads, context, length, dim, dtype, *, device="cuda"):
    capacity = batch + 4
    # note (Zhang Yiyang): Exercise sliced cache rows and packed-QKV layout.
    cached_k = torch.randn(
        capacity, heads, context, dim * 2, device=device, dtype=dtype
    )[..., ::2]
    cached_v = torch.randn(
        capacity, context, heads, dim, device=device, dtype=dtype
    ).permute(0, 2, 1, 3)
    offsets = torch.arange(capacity, device=device) + context + 3
    positions = (
        offsets[:, None] - context + torch.arange(context, device=device)[None, :]
    )
    slots = torch.randperm(capacity, device=device)[:batch]
    valid = torch.arange(batch, device=device) % 3 != 1
    packed = torch.randn(batch, length, 3, heads, dim, device=device, dtype=dtype)
    current_k, current_v = packed[:, :, 1].transpose(1, 2), packed[:, :, 2].transpose(
        1, 2
    )
    query_positions = (
        offsets[slots, None] + torch.arange(length, device=device)[None, :]
    )
    return (
        cached_k,
        cached_v,
        positions,
        offsets,
        slots,
        valid,
        current_k,
        current_v,
        query_positions,
    )


def make_reference(inputs):
    ck, cv, cp, offsets, slots, valid, k, v, qp = inputs
    context = ck.shape[2]
    all_k = torch.cat((ck.index_select(0, slots), k), dim=2)
    all_v = torch.cat((cv.index_select(0, slots), v), dim=2)
    positions = torch.cat((cp.index_select(0, slots), qp), dim=1)
    next_state = [x.clone() for x in (ck, cv, cp, offsets)]
    # note (Zhang Yiyang): Invalid rows can refer to inactive real slots.
    live_slots = slots[valid]
    next_state[0].index_copy_(0, live_slots, all_k[valid, :, -context:, :])
    next_state[1].index_copy_(0, live_slots, all_v[valid, :, -context:, :])
    next_state[2].index_copy_(0, live_slots, positions[valid, -context:])
    next_state[3][live_slots] += k.shape[2]
    return (all_k, all_v, positions), next_state


def fused(inputs):
    ck, cv, cp, offsets, slots, valid, k, v, qp = inputs
    all_k, all_v, positions = kernels.gather_streaming_kv(ck, cv, cp, k, v, qp, slots)
    kernels.commit_streaming_kv_(
        ck, cv, cp, offsets, all_k, all_v, positions, slots, valid
    )
    return all_k, all_v, positions


@pytest.mark.accelerator
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 2, 1, 1, 8),
        (3, 3, 17, 1, 7),
        (3, 3, 17, 17, 7),
        (3, 3, 17, 21, 7),
        (2, 20, 125, 5, 64),
        (16, 12, 400, 160, 64),
        (4, 12, 400, 800, 64),
    ],
)
@torch.no_grad()
def test_streaming_kv_matches_chronological_reference(shape, dtype):
    inputs = make_inputs(*shape, dtype)
    assert kernels.can_fuse_streaming_kv(*inputs[:6])
    expected, expected_state = make_reference(inputs)
    actual = fused(inputs)
    for got, want in zip(actual, expected):
        assert_bytes_equal(got, want)
    for got, want in zip(inputs[:4], expected_state):
        assert_bytes_equal(got, want)


@pytest.mark.accelerator
@requires_cuda
@torch.no_grad()
def test_streaming_kv_graph_replays_dynamic_slots_and_valid_rows():
    inputs = make_inputs(4, 3, 17, 5, 8, torch.bfloat16)
    initial = [t.clone() for t in inputs[:4]]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused(inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fused(inputs)
    for tensor, value in zip(inputs[:4], initial):
        tensor.copy_(value)
    for step in range(6):
        inputs[4].copy_(inputs[4].roll(1))
        inputs[5].copy_(
            torch.tensor([step % 2 == 0, False, True, step % 3 == 0], device="cuda")
        )
        inputs[8].copy_(inputs[3][inputs[4], None] + torch.arange(5, device="cuda"))
        expected, expected_state = make_reference(inputs)
        graph.replay()
        for got, want in zip(actual, expected):
            assert_bytes_equal(got, want)
        for got, want in zip(inputs[:4], expected_state):
            assert_bytes_equal(got, want)


@pytest.mark.accelerator
@requires_cuda
@torch.no_grad()
def test_streaming_kv_preserves_inactive_nan_and_signed_zero_bytes():
    inputs = make_inputs(3, 2, 4, 5, 8, torch.bfloat16)
    # note (Zhang Yiyang): Invalid real slots retain stale/nonfinite bytes.
    # Cached values need no arithmetic, even when their positions are invalid.
    inputs[0].fill_(float("nan"))
    inputs[1].fill_(-0.0)
    inputs[2].fill_(-1)
    inputs[5].zero_()
    expected, expected_state = make_reference(inputs)
    actual = fused(inputs)
    for got, want in zip(actual, expected):
        assert_bytes_equal(got, want)
    for got, want in zip(inputs[:4], expected_state):
        assert_bytes_equal(got, want)


@pytest.mark.accelerator
@requires_cuda
@pytest.mark.parametrize(
    "layout", ["slots", "valid", "offsets", "positions", "broadcast_cache"]
)
@torch.no_grad()
def test_streaming_kv_rejects_unsupported_metadata_or_writable_layout(layout):
    inputs = list(make_inputs(3, 2, 4, 5, 8, torch.bfloat16))
    assert kernels.can_fuse_streaming_kv(*inputs[:6])
    index = {"slots": 4, "valid": 5, "offsets": 3, "positions": 2}.get(layout)
    if layout == "broadcast_cache":
        inputs[0] = inputs[0][:1].expand_as(inputs[0])
    else:
        original = inputs[index]
        backing = original.new_empty((*original.shape[:-1], original.shape[-1] * 2))
        backing[..., ::2].copy_(original)
        inputs[index] = backing[..., ::2]
    assert not kernels.can_fuse_streaming_kv(*inputs[:6])


@torch.no_grad()
def test_streaming_kv_cpu_uses_torch_fallback():
    inputs = make_inputs(3, 2, 4, 5, 8, torch.float32, device="cpu")
    assert not kernels.can_fuse_streaming_kv(*inputs[:6])


@pytest.mark.accelerator
@requires_cuda
def test_streaming_kv_grad_and_missing_triton_use_fallback(monkeypatch):
    inputs = make_inputs(3, 2, 4, 5, 8, torch.bfloat16)
    assert not kernels.can_fuse_streaming_kv(*inputs[:6])
    with torch.no_grad():
        assert kernels.can_fuse_streaming_kv(*inputs[:6])
        monkeypatch.setattr(kernels, "streaming_kv_gather_kernel", None)
        assert not kernels.can_fuse_streaming_kv(*inputs[:6])


@pytest.mark.accelerator
@requires_cuda
@pytest.mark.parametrize(
    "context,strided_metadata", [(17, False), (17, True), (None, False)]
)
@torch.no_grad()
def test_indexed_attention_fusion_and_fallback_match_torch(
    monkeypatch, context, strided_metadata
):
    model = attention_impl.MossAudioTokenizerAttention(
        in_proj=torch.nn.Linear(
            48, 144, bias=False, device="cuda", dtype=torch.bfloat16
        ),
        out_proj=torch.nn.Linear(
            48, 48, bias=False, device="cuda", dtype=torch.bfloat16
        ),
        embed_dim=48,
        num_heads=3,
        causal=True,
        context=context,
        rope=None,
    ).eval()
    reference = copy.deepcopy(model)
    can_fuse = attention_impl.can_fuse_streaming_kv
    used = []
    gather = attention_impl.gather_streaming_kv

    def record_gather(*args):
        used.append(True)
        return gather(*args)

    monkeypatch.setattr(attention_impl, "gather_streaming_kv", record_gather)
    with model.streaming(8), reference.streaming(8):
        for step, length in enumerate([1, 17, 21, 2, 5]):
            slots = torch.tensor([6, 1, 3], device="cuda").roll(step)
            valid = torch.tensor([True, False, step % 2 == 0], device="cuda")
            if strided_metadata:
                backing = torch.zeros(6, device="cuda", dtype=torch.long)
                backing[::2].copy_(slots)
                slots = backing[::2]
            if step == 3:
                for m in (model, reference):
                    m.streaming_state.reset_slots(torch.tensor([3], device="cuda"))
            chunk = torch.randn(3, length, 48, device="cuda", dtype=torch.bfloat16)
            execution = attention_impl.StreamingExecutionContext(slots, valid)
            with monkeypatch.context() as patch:
                patch.setattr(
                    attention_impl, "can_fuse_streaming_kv", lambda *args: False
                )
                expected = reference(chunk, execution_context=execution)
            assert attention_impl.can_fuse_streaming_kv is can_fuse
            actual = model(chunk, execution_context=execution)
            assert_bytes_equal(actual, expected)
            for name in [
                "offset",
                "cached_keys",
                "cached_values",
                "cached_positions",
                "exec_mask",
            ]:
                assert_bytes_equal(
                    getattr(model.streaming_state, name),
                    getattr(reference.streaming_state, name),
                )
        # note (Zhang Yiyang): Empty chunks retain output and state behavior.
        empty = chunk[:, :0]
        assert_bytes_equal(
            model(empty, execution_context=execution),
            reference(empty, execution_context=execution),
        )
    assert bool(used) == (context is not None and not strided_metadata)


@pytest.mark.accelerator
@requires_cuda
@torch.no_grad()
@pytest.mark.parametrize("direct", [False, True])
def test_indexed_attention_commits_only_after_output_projection(monkeypatch, direct):
    width, heads, context = (1280, 20, 125) if direct else (48, 3, 17)
    model = attention_impl.MossAudioTokenizerAttention(
        in_proj=torch.nn.Linear(
            width, width * 3, bias=False, device="cuda", dtype=torch.bfloat16
        ),
        out_proj=torch.nn.Linear(
            width, width, bias=False, device="cuda", dtype=torch.bfloat16
        ),
        embed_dim=width,
        num_heads=heads,
        causal=True,
        context=context,
        rope=None,
    )

    def fail_projection(x):
        raise RuntimeError("projection failed")

    monkeypatch.setattr(model.out_proj, "forward", fail_projection)
    with model.streaming(4):
        state = model.streaming_state
        model.ensure_streaming_cache(state, 4, torch.device("cuda"), torch.bfloat16)
        names = ["offset", "cached_keys", "cached_values", "cached_positions"]
        before = {name: getattr(state, name).clone() for name in names}
        with pytest.raises(RuntimeError, match="projection failed"):
            model(
                torch.randn(2, 5, width, device="cuda", dtype=torch.bfloat16),
                execution_context=attention_impl.StreamingExecutionContext(
                    torch.tensor([2, 0], device="cuda"),
                    torch.tensor([True, False], device="cuda"),
                ),
            )
        for name in names:
            assert_bytes_equal(getattr(state, name), before[name])


@pytest.mark.accelerator
@requires_cuda
@torch.no_grad()
def test_streaming_kv_fullgraph_tracks_cache_mutations():
    inputs = make_inputs(3, 2, 17, 5, 8, torch.bfloat16)
    compiled = torch.compile(fused, fullgraph=True)
    for _ in range(3):
        expected, expected_state = make_reference(inputs)
        actual = compiled(inputs)
        for got, want in zip(actual, expected):
            assert_bytes_equal(got, want)
        for got, want in zip(inputs[:4], expected_state):
            assert_bytes_equal(got, want)


@pytest.mark.accelerator
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("frames", [1, 5, 21])
@pytest.mark.parametrize("capture", [False, True])
@torch.no_grad()
@pytest.mark.parametrize("ragged", [False, True])
def test_streaming_rope_slot_reuse(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    frames: int,
    capture: bool,
    ragged: bool,
) -> None:
    torch.manual_seed(92)
    model = attention_impl.MossAudioTokenizerAttention(
        in_proj=torch.nn.Linear(128, 384, bias=False, dtype=dtype, device="cuda"),
        out_proj=torch.nn.Linear(128, 128, bias=False, dtype=dtype, device="cuda"),
        embed_dim=128,
        num_heads=2,
        causal=True,
        context=17,
        rope=RotaryEmbedding(10000.0),
        packed_rope_cache=attention_impl.MossPackedRopeCache(
            max_period=10000.0, streaming_max_positions=512
        ),
    ).eval()
    reference = copy.deepcopy(model)
    chunk = torch.randn(3, frames, 128, dtype=dtype, device="cuda")
    slots = torch.tensor([5, 1, 3], device="cuda")
    valid = torch.tensor([True, False, True], device="cuda")
    lengths = torch.where(valid, frames, 0) if ragged else None
    execution = attention_impl.StreamingExecutionContext(slots, valid)
    all_slots = torch.arange(7, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with model.streaming(7), reference.streaming(7):
        model(chunk, execution_context=execution, input_lengths=lengths)
        reference(chunk, execution_context=execution, input_lengths=lengths)
        if capture:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    model(chunk, execution_context=execution, input_lengths=lengths)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(graph):
                captured_output = model(
                    chunk, execution_context=execution, input_lengths=lengths
                )
        for stage in (model, reference):
            stage.streaming_state.reset_slots(all_slots)
        for step in range(7):
            chunk.normal_()
            slots.copy_(torch.tensor([5, 1, 3], device="cuda").roll(step))
            valid.copy_(torch.tensor([True, step % 2 == 0, False], device="cuda"))
            if ragged:
                lengths.copy_(
                    torch.where(
                        valid, (torch.arange(3, device="cuda") + step) % frames + 1, 0
                    )
                )
            if step == 3:
                for stage in (model, reference):
                    stage.streaming_state.reset_slots(torch.tensor([3], device="cuda"))
            with monkeypatch.context() as patch:
                patch.setattr(
                    attention_impl, "can_fuse_streaming_kv", lambda *values: False
                )
                expected = reference(
                    chunk, execution_context=execution, input_lengths=lengths
                )
            if capture:
                graph.replay()
                actual = captured_output
            else:
                actual = model(
                    chunk, execution_context=execution, input_lengths=lengths
                )
            assert torch.equal(
                actual.contiguous().view(torch.uint8),
                expected.contiguous().view(torch.uint8),
            ), (frames, dtype, capture, step)
        if ragged:
            # note (Zhang Yiyang): Reset caches retain ignored bytes, so initialize equal history before making it valid.
            boundary_keys = torch.randn_like(model.streaming_state.cached_keys)
            boundary_values = torch.randn_like(model.streaming_state.cached_values)
            for stage in (model, reference):
                stage.streaming_state.cached_keys.copy_(boundary_keys)
                stage.streaming_state.cached_values.copy_(boundary_values)
                stage.streaming_state.offset.fill_(511)
                stage.streaming_state.cached_positions.copy_(
                    torch.arange(494, 511, device="cuda")[None, :]
                )
            lengths.copy_(torch.tensor([1, 0, 1], device="cuda"))
            valid.copy_(lengths > 0)
            with monkeypatch.context() as patch:
                patch.setattr(
                    attention_impl, "can_fuse_streaming_kv", lambda *values: False
                )
                expected = reference(
                    chunk, execution_context=execution, input_lengths=lengths
                )
            if capture:
                graph.replay()
                actual = captured_output
            else:
                actual = model(
                    chunk, execution_context=execution, input_lengths=lengths
                )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                model.streaming_state.offset[slots],
                torch.tensor([512, 511, 512], device="cuda"),
                rtol=0,
                atol=0,
            )


@pytest.mark.accelerator
@requires_cuda
@pytest.mark.parametrize("channels", [768, 1280])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_residual", [False, True])
@torch.no_grad()
def test_streaming_layer_norm_preserves_residual_precision(
    channels: int,
    dtype: torch.dtype,
    output_dtype: torch.dtype,
    has_residual: bool,
) -> None:
    torch.manual_seed(57)
    values = torch.randn(17, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn_like(weight)
    residual = torch.randn_like(values, dtype=torch.float32) if has_residual else None
    scale = torch.randn_like(weight) if has_residual else None
    summed = values.float() if residual is None else residual + scale * values
    expected = torch.nn.functional.layer_norm(
        summed, (channels,), weight.float(), bias.float(), 1e-5
    )
    actual, actual_residual = kernels.streaming_layer_norm(
        values, weight, bias, 1e-5, output_dtype, residual=residual, scale=scale
    )
    assert actual.dtype is output_dtype
    if output_dtype is torch.float32:
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
    else:
        torch.testing.assert_close(actual.float(), expected, rtol=0.004, atol=1e-5)
    if has_residual:
        assert_bytes_equal(actual_residual, summed)
    else:
        assert actual_residual is None


@requires_cuda
def test_direct_attention_resolves_unindexed_cuda_before_caching(monkeypatch):
    from sglang_omni.models.moss_tts import slot_attention

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(slot_attention, "is_hopper_device", lambda index: index == 1)
    for index in (0, 1, 0):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: index)
        assert slot_attention.supports_direct_slot_attention(torch.device("cuda")) == (
            index == 1
        )


@pytest.mark.accelerator
@requires_cuda
@torch.no_grad()
@pytest.mark.parametrize(
    "heads,context,frames", [(20, 125, 4), (3, 17, 25), (2, 128, 32)]
)
def test_direct_slot_attention_with_partial_rows(heads, context, frames):
    from sglang_omni.models.moss_tts.slot_attention import (
        commit_current_slot_keys,
        direct_slot_attention,
    )

    device = torch.device("cuda", torch.cuda.device_count() - 1)
    ck, cv, cp, offsets, slots, valid, k, v, qp = make_inputs(
        3, heads, context, frames, 64, torch.bfloat16, device=device
    )
    cp[:, : context // 2] = -1
    lengths = torch.tensor([frames, 0, frames - 2], device=device)
    q = torch.randn_like(k)
    all_k, all_v = torch.cat([ck[slots], k], dim=2), torch.cat([cv[slots], v], dim=2)
    current_pos = qp.masked_fill(
        torch.arange(frames, device=device)[None] >= lengths[:, None], -1
    )
    positions = torch.cat([cp[slots], current_pos], dim=1)
    delta = qp[:, :, None] - positions[:, None]
    mask = ((positions[:, None] >= 0) & (delta >= 0) & (delta < context))[:, None]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, all_k, all_v, attn_mask=mask
    )
    out = direct_slot_attention(q, ck, cv, cp, k, v, qp, slots, lengths)
    torch.testing.assert_close(
        out, expected.transpose(1, 2).reshape(3, frames, -1), atol=0.02, rtol=0.02
    )
    state = [t.clone() for t in (ck, cv, cp, offsets)]
    for i, slot in enumerate(slots):
        if valid[i]:
            length = int(lengths[i])
            state[0][slot] = all_k[i, :, length : length + context]
            state[1][slot] = all_v[i, :, length : length + context]
            state[2][slot] = positions[i, length : length + context]
            state[3][slot] += length
    commit_current_slot_keys(ck, cv, cp, offsets, k, v, qp, slots, valid, lengths)
    for actual, expected in zip((ck, cv, cp, offsets), state):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "flash_version,context,available,expected",
    [
        (3, 125, True, False),
        (4, 125, True, True),
        (4, 250, True, True),
        (4, 400, True, True),
        (4, 17, True, False),
        (4, 125, False, False),
    ],
)
def test_streaming_flash_dispatch_keeps_validated_device_and_context(
    monkeypatch: pytest.MonkeyPatch,
    flash_version: int,
    context: int,
    available: bool,
    expected: bool,
) -> None:
    """Streaming FA4 must preserve fallback on other architectures and contexts."""
    model = attention_impl.MossAudioTokenizerAttention(
        in_proj=torch.nn.Linear(128, 384, bias=False),
        out_proj=torch.nn.Linear(128, 128, bias=False),
        embed_dim=128,
        num_heads=2,
        causal=True,
        context=context,
        rope=None,
    )
    monkeypatch.setattr(
        attention_impl, "packed_flash_version", lambda device: flash_version
    )
    monkeypatch.setattr(
        attention_impl, "is_flash_attention_v4_available", lambda: available
    )
    assert (model.streaming_flash_attn is not None) is expected
    if expected:
        assert (
            model.streaming_flash_attn.keywords["score_mod"]
            is kernels.streaming_left_padding_score
        )
        assert model.streaming_flash_attn.keywords["window_size"] == (context - 1, 0)
    else:
        pass


@pytest.mark.accelerator
@requires_cuda
@pytest.mark.parametrize("context", [125, 250, 400])
@pytest.mark.parametrize("frames", [2, 10, 25])
@torch.no_grad()
def test_sm120_streaming_flash_replays_changing_left_padding(
    context: int, frames: int
) -> None:
    """Dynamic cache offsets must mask unused history identically during replay."""
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 streaming FA4 required")
    else:
        pass
    torch.manual_seed(217)
    model = attention_impl.MossAudioTokenizerAttention(
        in_proj=torch.nn.Linear(
            128, 384, bias=False, dtype=torch.bfloat16, device="cuda"
        ),
        out_proj=torch.nn.Linear(
            128, 128, bias=False, dtype=torch.bfloat16, device="cuda"
        ),
        embed_dim=128,
        num_heads=2,
        causal=True,
        context=context,
        rope=None,
    ).eval()
    query = torch.randn(2, 2, frames, 64, dtype=torch.bfloat16, device="cuda")
    keys = torch.randn(2, 2, context + frames, 64, dtype=torch.bfloat16, device="cuda")
    values = torch.randn_like(keys)
    query_positions = torch.arange(frames, device="cuda").expand(2, -1).clone()
    key_positions = (
        torch.arange(context + frames, device="cuda").expand(2, -1).clone() - context
    )
    flash_function = model.streaming_flash_attn
    assert flash_function is not None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            model.streaming_attention(
                query, keys, values, query_positions, key_positions
            )
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = model.streaming_attention(
            query, keys, values, query_positions, key_positions
        )
    for offset in (0, 17, context + 13):
        query_positions.copy_(torch.arange(frames, device="cuda")[None, :] + offset)
        key_positions.copy_(
            torch.arange(context + frames, device="cuda")[None, :] + offset - context
        )
        eager = model.streaming_attention(
            query, keys, values, query_positions, key_positions
        )
        graph.replay()
        assert torch.equal(captured, eager)
        model.streaming_flash_attn = None
        reference = model.streaming_attention(
            query, keys, values, query_positions, key_positions
        )
        model.streaming_flash_attn = flash_function
        torch.testing.assert_close(eager, reference, rtol=0.02, atol=0.02)
