# SPDX-License-Identifier: Apache-2.0
"""Native MOSS-Audio-Tokenizer decoder state, slot reuse and mixed streaming/offline regression tests."""

from __future__ import annotations

import copy

import pytest
import torch

from sglang_omni.models.moss_tts.attention import (
    AttentionStreamingState,
    MossAudioTokenizerAttention,
    StreamingExecutionContext,
)
from sglang_omni.models.moss_tts.audio_tokenizer import (
    MossAudioTokenizerTransformer,
    MossAudioTokenizerVocoder,
)
from sglang_omni.models.moss_tts.codec_session import CodecStreamSession


def tiny_repository_vocoder(
    *,
    positional_embedding: str = "rope",
    context_durations: tuple[float, ...] = (4.0,),
    num_layers: int = 1,
) -> MossAudioTokenizerVocoder:
    config = {
        "sampling_rate": 8,
        "downsample_rate": 1,
        "number_channels": 1,
        "enable_channel_interleave": False,
        "quantizer_kwargs": {
            "input_dim": 4,
            "rvq_dim": 4,
            "output_dim": 4,
            "num_quantizers": 1,
            "codebook_size": 8,
            "codebook_dim": 4,
            "quantizer_type": "rlfq",
        },
        "decoder_kwargs": [
            {
                "module_type": "Transformer",
                "input_dimension": 4,
                "output_dimension": 4,
                "d_model": 4,
                "num_heads": 2,
                "num_layers": num_layers,
                "dim_feedforward": 8,
                "causal": True,
                "positional_embedding": positional_embedding,
                "max_period": 10_000,
                "positional_scale": 1.0,
                "norm": "layer_norm",
                "gating": "none",
                "context_duration": context_duration,
            }
            for context_duration in context_durations
        ],
    }
    torch.manual_seed(7)
    model = MossAudioTokenizerVocoder(
        config,
        parameter_device="cpu",
        decoder_dtype=torch.float32,
        compute_dtype=torch.float32,
        attention_backend="sdpa",
    )
    model.eval()
    return model


@pytest.mark.parametrize(
    "slots,lengths,valid,error",
    [
        ([0, 0], [3, 3], [True, True], "unique"),
        ([0, 2], [3, 3], [True, True], "real decoder state slots"),
        ([0, 1], [3, 4], [True, True], "lengths in"),
        ([0, 2], [3, 1], [True, False], "codes_lengths=0"),
    ],
)
def test_native_decoder_rejects_invalid_lengths_or_aliased_rows(
    slots, lengths, valid, error
):
    model = tiny_repository_vocoder()
    model.initialize_decoder_state_pool(2, scratch_capacity=1)
    try:
        with pytest.raises(ValueError, match=error):
            model.decode_streaming_tensors(
                torch.zeros(1, 2, 3, dtype=torch.long),
                torch.tensor(lengths),
                torch.tensor(slots),
                torch.tensor(valid),
            )
    finally:
        model.close_decoder_state_pool()


def test_native_decoder_continues_rows_after_length_padding() -> None:
    from sglang_omni.models.moss_tts_local.streaming_vocoder import CodecStreamSession

    session = CodecStreamSession(
        tiny_repository_vocoder(), stream_slots=3, n_vq=1, frame_sizes=[3, 5]
    )
    references = [
        CodecStreamSession(tiny_repository_vocoder(), stream_slots=1, n_vq=1)
        for _ in range(3)
    ]
    try:
        for lengths in ({2: 1, 0: 3}, {0: 2, 1: 4, 2: 5}, {1: 1, 0: 4}):
            codes = {
                slot: torch.randint(0, 8, (1, length))
                for slot, length in lengths.items()
            }
            actual = session.step(codes)
            for slot, row_codes in codes.items():
                expected = references[slot].step({0: row_codes})[0]
                torch.testing.assert_close(actual[slot], expected, rtol=1e-5, atol=1e-5)
    finally:
        session.close()
        for reference in references:
            reference.close()


def test_padding_rows_never_reach_valid_audio_or_decoder_state(monkeypatch) -> None:
    """Padding rows keep their attention outputs; audio and every decoder state match per-layer zeroing byte for byte."""
    model = tiny_repository_vocoder(context_durations=(0.5,), num_layers=3)
    reference = tiny_repository_vocoder(context_durations=(0.5,), num_layers=3)
    reference_attentions = {
        module
        for module in reference.decoder.modules()
        if isinstance(module, MossAudioTokenizerAttention)
    }
    forward_streaming_indexed = MossAudioTokenizerAttention.forward_streaming_indexed

    def zero_reference_padding_rows(
        attention: MossAudioTokenizerAttention,
        x: torch.Tensor,
        state: AttentionStreamingState,
        execution_context: StreamingExecutionContext,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        output = forward_streaming_indexed(
            attention, x, state, execution_context, *args, **kwargs
        )
        if attention in reference_attentions:
            return output.masked_fill(~execution_context.valid_rows.view(-1, 1, 1), 0)
        else:
            return output

    monkeypatch.setattr(
        MossAudioTokenizerAttention,
        "forward_streaming_indexed",
        zero_reference_padding_rows,
    )
    for codec in (model, reference):
        codec.initialize_decoder_state_pool(3, scratch_capacity=3)
    steps = [([2, 0], 3), ([0, 1, 2], 5), ([1], 2), ([2, 1], 4), ([0], 6)]
    try:
        with torch.no_grad():
            for step, (slots, length) in enumerate(steps):
                if step == 3:
                    for codec in (model, reference):
                        codec.reset_decoder_state_slots(torch.tensor([2]))
                else:
                    pass
                padding = 4 - len(slots)
                valid = torch.tensor([True] * len(slots) + [False] * padding)
                codes = torch.randint(0, 8, (1, 4, length))
                padded_codes = codes.clone()
                padded_codes[:, ~valid] = 0
                state_slot_ids = torch.tensor(slots + [3, 4, 5][:padding])
                actual = model.decode_streaming_tensors(
                    codes, valid.long() * length, state_slot_ids, valid
                )
                expected = reference.decode_streaming_tensors(
                    padded_codes, valid.long() * length, state_slot_ids, valid
                )
                compared = [*zip(actual, expected)]
                for module, reference_module in zip(
                    model.decoder_streaming_modules,
                    reference.decoder_streaming_modules,
                    strict=True,
                ):
                    for name in [
                        "offset",
                        "cached_keys",
                        "cached_values",
                        "cached_positions",
                        "exec_mask",
                    ]:
                        if hasattr(module.streaming_state, name):
                            compared.append(
                                (
                                    getattr(module.streaming_state, name),
                                    getattr(reference_module.streaming_state, name),
                                )
                            )
                        else:
                            pass
                for got, want in compared:
                    assert torch.equal(
                        got.contiguous().view(torch.uint8),
                        want.contiguous().view(torch.uint8),
                    )
                assert torch.count_nonzero(actual[0][~valid]) == 0
    finally:
        model.close_decoder_state_pool()
        reference.close_decoder_state_pool()


def test_repository_codec_native_pool_keeps_compact_slots_isolated() -> None:
    from sglang_omni.models.moss_tts.codec_session import CodecStreamSession

    session = CodecStreamSession(tiny_repository_vocoder(), stream_slots=4, n_vq=1)
    first, second, third = [session.acquire() for _ in range(3)]
    references = {
        slot: CodecStreamSession(tiny_repository_vocoder(), stream_slots=1, n_vq=1)
        for slot in (first, second, third)
    }
    for reference in references.values():
        assert reference.acquire() == 0

    def check_step(slots, length):
        codes = {slot: torch.randint(0, 8, (1, length)) for slot in slots}
        actual = session.step(codes)
        for slot in slots:
            expected = references[slot].step({0: codes[slot]})[0]
            torch.testing.assert_close(actual[slot], expected)

    try:
        check_step([third, first, second], 2)
        check_step([first, third], 5)
        check_step([second], 1)
        # note (Zhang Yiyang): Reusing a completed request's slot must leave
        # the other requests' histories intact, including idle requests.
        session.release(first)
        assert session.acquire() == first
        references[first].close()
        references[first] = CodecStreamSession(
            tiny_repository_vocoder(), stream_slots=1, n_vq=1
        )
        assert references[first].acquire() == 0
        check_step([third, first], 3)
        check_step([second, third, first], 2)
    finally:
        session.close()
        for reference in references.values():
            reference.close()


def test_released_slots_share_one_reset_and_restart_clean(monkeypatch) -> None:
    """Each release reset every decoder layer's state on its own; releases now share one reset."""
    session = CodecStreamSession(tiny_repository_vocoder(), stream_slots=4, n_vq=1)
    reference = CodecStreamSession(tiny_repository_vocoder(), stream_slots=1, n_vq=1)
    reset_calls = []
    reset = session.reset_slots

    def record_reset(slots: list[int]) -> None:
        reset_calls.append(list(slots))
        reset(slots)

    monkeypatch.setattr(session, "reset_slots", record_reset)
    try:
        slots = [session.acquire() for _ in range(3)]
        session.step({slot: torch.randint(0, 8, (1, 3)) for slot in slots})
        for slot in slots:
            session.release(slot)
        assert reset_calls == []
        reused = session.acquire()
        assert len(reset_calls) == 1 and sorted(reset_calls[0]) == sorted(slots)
        assert reference.acquire() == 0
        codes = torch.randint(0, 8, (1, 4))
        torch.testing.assert_close(
            session.step({reused: codes})[reused], reference.step({0: codes})[0]
        )
    finally:
        session.close()
        reference.close()


def test_explicit_reset_clears_only_reset_released_slots(monkeypatch):
    session = CodecStreamSession(tiny_repository_vocoder(), stream_slots=3, n_vq=1)
    try:
        first, second = session.acquire(), session.acquire()
        session.release(first)
        session.release(second)
        session.reset_slots([second])
        assert session.released_stream_slots == [first]

        def unexpected_reset(slots):
            pytest.fail("An explicitly reset slot should not reset again on acquire")

        monkeypatch.setattr(session, "reset_slots", unexpected_reset)
        assert session.acquire() == second
    finally:
        session.close()


@torch.no_grad()
def test_sequential_decode_keeps_pooled_position_storage():
    model = tiny_repository_vocoder()
    model.initialize_decoder_state_pool(2)
    try:
        attention = next(
            m
            for m in model.decoder.modules()
            if isinstance(m, MossAudioTokenizerAttention)
        )
        state = attention.streaming_state
        position_view = state.cached_positions
        attention(torch.randn(2, 3, attention.embed_dim))
        assert state.cached_positions is position_view
        assert torch.any(position_view[0] >= 0)
        other_positions = position_view[1].clone()
        model.reset_decoder_state_slots(torch.tensor([0]))
        assert torch.all(position_view[0] == -1)
        assert state.offset[0] == 0
        assert torch.equal(position_view[1], other_positions)
    finally:
        model.close_decoder_state_pool()


@pytest.mark.parametrize("offline_batch_size", [1, 3, 4])
def test_native_scheduler_keeps_offline_decode_out_of_streaming_state(
    offline_batch_size: int,
) -> None:
    from sglang_omni.models.moss_tts_local.streaming_vocoder import (
        MossTTSLocalStreamingVocoderScheduler,
    )

    model = tiny_repository_vocoder(positional_embedding="rope")
    scheduler = MossTTSLocalStreamingVocoderScheduler(
        model,
        n_vq=1,
        sample_rate=8,
        attention_backend="sdpa",
        stream_slots=3,
        max_batch_size=4,
        vocoder_cuda_graph=False,
    )
    rows = [
        torch.arange(2 + i).remainder(8).view(-1, 1) for i in range(offline_batch_size)
    ]
    expected_offline = scheduler.decode_codes_rows(rows)
    session = scheduler.ensure_session()
    first = {2: torch.tensor([[1, 2, 3]])}
    second = {2: torch.tensor([[4, 5]])}
    try:
        session.step(first)
        expected_stream = session.step(second)[2]
        session.reset_slots([2])
        session.step(first)
        # Non-streaming traffic can arrive at any batch width while a stream
        # owns its slot. Its output and the stream's continuation must not change.
        actual_offline = scheduler.decode_codes_rows(rows)
        actual_stream = session.step(second)[2]
        for actual, expected in zip(actual_offline, expected_offline, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_stream, expected_stream, rtol=0, atol=0)
        # The wrappers isolate state without duplicating model weights.
        assert list(scheduler.nonstream_decoder.parameters()) == list(
            model.decoder.parameters()
        )
    finally:
        session.close()


def test_indexed_attention_matches_sequential_across_chunk_sizes() -> None:
    model = tiny_repository_vocoder(
        positional_embedding="rope", context_durations=(0.5,)
    )
    reference = tiny_repository_vocoder(
        positional_embedding="rope", context_durations=(0.5,)
    )
    model.initialize_decoder_state_pool(3)
    try:
        with reference.streaming(1), torch.no_grad():
            for length in [2, 5, 1, 2, 1, 7, 1, 1]:
                codes = torch.randint(0, 8, (1, 1, length))
                # note (Zhang Yiyang): Keep the reference on sequential
                # attention, independent of indexed state-pool execution.
                hidden = reference.quantizer.decode_codes(codes)
                expected_audio, expected_lengths = reference.decoder(
                    hidden,
                    torch.tensor([length]),
                )
                actual = model.decode_streaming_tensors(
                    codes,
                    torch.tensor([length]),
                    torch.tensor([2]),
                    torch.tensor([True]),
                )
                torch.testing.assert_close(actual[0], expected_audio)
                torch.testing.assert_close(actual[1], expected_lengths)
    finally:
        model.close_decoder_state_pool()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
@pytest.mark.parametrize("context", [17, 160])
def test_shared_attention_metadata_tracks_slot_reuse_and_ragged_graph_replay(context):
    torch.manual_seed(19)
    model = MossAudioTokenizerTransformer(
        {
            "d_model": 192,
            "num_heads": 3,
            "num_layers": 3,
            "dim_feedforward": 384,
            "causal": True,
            "norm": "layer_norm",
            "positional_embedding": "rope",
            "gating": "none",
            "layer_scale": 0.01,
        },
        context=context,
        device="cuda",
        dtype=torch.bfloat16,
    ).eval()
    model.packed_rope_cache.streaming_max_positions = 512
    reference = copy.deepcopy(model)
    slots = torch.tensor([2, 0, 5, 3], device="cuda")
    lengths = torch.tensor([5, 2, 0, 3], device="cuda")
    valid = lengths > 0
    execution = StreamingExecutionContext(slots, valid)
    inputs = torch.randn(4, 5, 192, device="cuda", dtype=torch.bfloat16)
    with model.streaming(6), reference.streaming(6):
        for _ in range(2):
            model(inputs, input_lengths=lengths, execution_context=execution)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = model(inputs, input_lengths=lengths, execution_context=execution)
        for layer in model.layers:
            layer.self_attn.streaming_state.reset_slots(torch.arange(6, device="cuda"))
        for index, sizes in enumerate(
            ([5, 2, 0, 3], [1, 4, 5, 0], [3, 5, 2, 4], [5, 5, 5, 5], [0, 0, 0, 0])
        ):
            if index == 2:
                for item in (model, reference):
                    for layer in item.layers:
                        layer.self_attn.streaming_state.reset_slots(slots[1:2])
            else:
                pass
            lengths.copy_(torch.tensor(sizes, device="cuda"))
            valid.copy_(lengths > 0)
            inputs.normal_()
            expected = inputs
            for layer in reference.layers:
                expected = layer(
                    expected, input_lengths=lengths, execution_context=execution
                )
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            for left, right in zip(model.layers, reference.layers, strict=True):
                left_state = left.self_attn.streaming_state
                right_state = right.self_attn.streaming_state
                torch.testing.assert_close(
                    left_state.offset, right_state.offset, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    left_state.cached_positions,
                    right_state.cached_positions,
                    rtol=0,
                    atol=0,
                )
