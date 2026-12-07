# SPDX-License-Identifier: Apache-2.0
"""MoE schedule, carrier, loader and streaming contracts."""

from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from torch import nn

from sglang_omni.config.schema import FactoryArgs
from sglang_omni.models.moss_tts.model_runner import MossTTSModelRunner
from sglang_omni.models.moss_tts.sampling_kernels import sample_seeded_fused
from sglang_omni.models.moss_tts_moe import engine_builder, model_runner
from sglang_omni.models.moss_tts_moe import stages as stage_module
from sglang_omni.models.moss_tts_moe.config import MossTTSMoEPipelineConfig
from sglang_omni.models.moss_tts_moe.engine_builder import MossTTSMoEEngineBuilder
from sglang_omni.models.moss_tts_moe.model_runner import (
    MossTTSMoEModelRunner,
    prism_request_inputs,
)
from sglang_omni.models.moss_tts_moe.request_builders import (
    MoERequestData,
    MoEStreamOutputBuilder,
    apply_prism_result,
)
from sglang_omni.models.moss_tts_moe.sglang_model import (
    MoEBatchInputs,
    MoEDecodeInputs,
    MossTTSMoESGLangModel,
)
from sglang_omni.scheduling import omni_scheduler
from sglang_omni.scheduling.types import RequestOutput, SchedulerRequest


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.accelerator,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA required"
                ),
            ],
        ),
    ]
)
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)


@pytest.fixture
def runner() -> MossTTSMoEModelRunner:
    runner = MossTTSMoEModelRunner.__new__(MossTTSMoEModelRunner)
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    runner.model = SimpleNamespace(
        config=SimpleNamespace(
            text_pad_idx=0,
            n_vq=2,
            prism_input_rvq_channels=(1,),
            speech_vocab_size=1024,
            audio_end_token_id=9,
            audio_assistant_gen_slot_token_id=8,
        ),
        n_vq=2,
        device=torch.device("cpu"),
        decode_inputs=None,
    )
    return runner


def make_request(
    request_id: str,
    codes: list[list[int]],
    *,
    seed: int = 42,
    sampling: dict[str, int | float] | None = None,
) -> SchedulerRequest:
    data = MoERequestData(
        prompt=prompt(),
        output_codes=[torch.tensor(row) for row in codes],
        sampling_seed=seed,
    )
    data.state.generation_kwargs = {
        "audio_temperature": 1.7,
        "audio_top_p": 0.8,
        "audio_top_k": 25,
        "audio_repetition_penalty": 1.0,
    } | (sampling or {})
    return SchedulerRequest(request_id=request_id, data=data)


def batch_inputs(rows: list[list[int]]) -> MoEBatchInputs:
    rows = torch.tensor(rows)
    count, width = rows.shape
    return MoEBatchInputs(
        rows=rows,
        item_kind=torch.zeros(count, dtype=torch.long),
        audio_role=torch.zeros(count, dtype=torch.long),
        retention=torch.ones(count, width - 1, dtype=torch.bool),
        successor_mask=torch.zeros(count, dtype=torch.bool),
        successor_codes=torch.zeros(count, width - 1, dtype=torch.long),
        sample_indices=torch.tensor([count - 1]),
        sample=lambda logits, channel: logits.argmax(-1),
    )


def batch_result(
    logits: list[list[float]],
    codes: list[list[int]],
    device: torch.device,
) -> SimpleNamespace:
    return SimpleNamespace(
        logits_output=LogitsProcessorOutput(
            next_token_logits=torch.tensor(logits, device=device),
            customized_info={"audio_codes": torch.tensor(codes, device=device)},
        )
    )


def unit(
    kind: Literal["ordinary", "loop"],
    index: int,
    start: int,
    stop: int,
    heads: tuple[int, ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        kind=kind, index=index, layer_start=start, layer_stop=stop, rvq_heads=heads
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reapply, expected", [(True, 94.0), (False, 82.0)])
def test_loop_residual_and_conditioning(
    reapply: bool, expected: float, dtype: torch.dtype
) -> None:
    visited_slots = []

    class DoubleLayer(nn.Module):
        mlp_only = False

        def __init__(self) -> None:
            super().__init__()
            self.self_attn = SimpleNamespace(attn=SimpleNamespace(layer_id=None))

        def forward(
            self,
            hidden: torch.Tensor,
            positions: torch.Tensor,
            forward_batch: SimpleNamespace,
        ) -> torch.Tensor:
            visited_slots.append(self.self_attn.attn.layer_id)
            return hidden * 2

    model = embedding_model()
    model.n_vq = 4
    model.transformer.embed_tokens = nn.Embedding.from_pretrained(torch.ones(2, 2))
    model.transformer.layers = nn.ModuleList([DoubleLayer() for _ in range(3)])
    model.audio_embeddings = nn.ModuleList(
        nn.Embedding.from_pretrained(torch.full((2, 2), value))
        for value in (3.0, 5.0, 7.0, 0.0)
    )
    model.audio_lm_heads = nn.ModuleList(
        [nn.Linear(2, 2, bias=False) for _ in range(4)]
    )
    model.prediction_norms = nn.ModuleList([nn.Identity() for _ in range(4)])
    model.stop_head = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.stop_head.weight.copy_(torch.tensor([[0.1, 0.3], [0.7, 0.2]]))
    model.to(dtype)
    model.topology = SimpleNamespace(
        execution_units=(
            unit("ordinary", 0, 0, 1, (1,)),
            unit("loop", 1, 1, 2, (2,)),
            unit("loop", 1, 1, 2, (3,)),
            unit("ordinary", 2, 2, 3, (4,)),
        ),
        prediction_norm_index_by_execution_unit=(0, 1, 2, 3),
        reapply_rvq_conditioning_in_loop=reapply,
    )
    model.batch_inputs = batch_inputs([[1, 0, 0, 0, 0]])
    model.batch_inputs.sample = lambda logits, channel: torch.zeros(1, dtype=torch.long)
    predictions = []
    for norm in (model.prediction_norms[0], model.prediction_norms[-1]):
        norm.register_forward_hook(
            lambda module, args, output: predictions.append(output.clone())
        )
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        output = model(torch.tensor([1]), torch.tensor([0]), SimpleNamespace())
    torch.testing.assert_close(
        predictions[-1], torch.full((1, 2), expected, dtype=dtype)
    )
    expected_stop = torch.nn.functional.linear(
        predictions[0].float(), model.stop_head.weight.float()
    )
    assert output.next_token_logits.dtype == torch.float32
    torch.testing.assert_close(output.next_token_logits, expected_stop, rtol=0, atol=0)
    assert visited_slots == [0, 1, 2, 3]
    assert output.customized_info["audio_codes"].tolist() == [[0, 0, 0, 0]]


def prompt() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[3, 0, 0], [7, 0, 0]]),
        "item_kind": torch.zeros(2, dtype=torch.long),
        "audio_role": torch.zeros(2, dtype=torch.long),
        "target_history_retention_mask": torch.ones(2, 2, dtype=torch.bool),
        "successor_audio_mask": torch.zeros(2, dtype=torch.bool),
        "successor_audio_codes": torch.zeros(2, 2, dtype=torch.long),
    }


def test_reprefill_reconstructs_generated_successors_without_mutating_prompt() -> None:
    data = MoERequestData(
        prompt=prompt(), output_codes=[torch.tensor([1, 2]), torch.tensor([3, 4])]
    )
    config = SimpleNamespace(text_pad_idx=0, n_vq=2, prism_input_rvq_channels=(1,))
    full = prism_request_inputs(data, config, prefill=True)
    assert full["input_ids"].tolist() == [[3, 0, 0], [7, 0, 0], [0, 1, 2], [0, 3, 4]]
    assert full["successor_audio_mask"].tolist() == [False, True, True, False]
    assert full["successor_audio_codes"].tolist() == [[0, 0], [1, 2], [3, 4], [0, 0]]
    assert full["target_history_retention_mask"][-2:].tolist() == [[True, False]] * 2
    assert not data.prompt["successor_audio_mask"].any()
    decode = prism_request_inputs(data, config, prefill=False)
    for name, value in decode.items():
        torch.testing.assert_close(value, full[name][-1:])


def embedding_model() -> MossTTSMoESGLangModel:
    model = MossTTSMoESGLangModel.__new__(MossTTSMoESGLangModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        text_pad_idx=0, prism_input_rvq_channels=(1,), embedding_head_usage="untied"
    )
    model.decode_inputs = None
    model.model = None
    model.n_vq = 2
    model.transformer = nn.Module()
    model.transformer.embed_tokens = nn.Embedding.from_pretrained(
        torch.tensor([[9.0, 9.0], [1.0, 2.0]])
    )
    model.audio_embeddings = nn.ModuleList(
        [
            nn.Embedding.from_pretrained(torch.tensor([[3.0, 4.0], [5.0, 6.0]])),
            nn.Embedding.from_pretrained(torch.tensor([[7.0, 8.0], [9.0, 10.0]])),
        ]
    )
    model.audio_lm_heads = nn.ModuleList(
        [nn.Linear(2, 2, bias=False) for _ in range(2)]
    )
    return model


def test_typed_embedding_preserves_reference_channels_and_active_code_zero() -> None:
    model = embedding_model()
    inputs = batch_inputs([[1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]])
    inputs.item_kind = torch.tensor([0, 1, 1, 1])
    inputs.audio_role = torch.tensor([0, 1, 2, 2])
    inputs.retention = torch.tensor(
        [[True, True], [True, True], [True, True], [False, True]]
    )
    torch.testing.assert_close(
        model.prepare_inputs(inputs),
        torch.tensor([[1.0, 2.0], [12.0, 14.0], [3.0, 4.0], [0.0, 0.0]]),
    )


def test_loading_independent_heads_and_reloading_preserves_storage() -> None:
    model = embedding_model()
    embedding = model.audio_embeddings[0].weight
    head = model.audio_lm_heads[0].weight
    addresses = embedding.data_ptr(), head.data_ptr()
    weights = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    weights["audio_embeddings.0.weight"] = torch.ones(2, 2)
    weights["audio_lm_heads.0.weight"] = torch.full((2, 2), 3.0)
    model.load_weights(weights.items())
    weights["audio_lm_heads.0.weight"] = torch.full((2, 2), 4.0)
    model.load_weights(weights.items())
    assert (embedding.data_ptr(), head.data_ptr()) == addresses
    assert torch.all(embedding == 1)
    assert torch.all(head == 4)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("usage", ["untied", "tied_head_authoritative"])
@torch.no_grad()
def test_typed_embedding_graph_preserves_masks_and_weight_updates(usage: str) -> None:
    model = embedding_model()
    model.config.embedding_head_usage = usage
    generator = torch.Generator().manual_seed(42)
    for parameter in model.parameters():
        parameter.copy_(torch.randn(parameter.shape, generator=generator))
    model.bfloat16()
    inputs = batch_inputs([[1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]])
    inputs.item_kind = torch.tensor([0, 1, 1, 1])
    inputs.audio_role = torch.tensor([0, 1, 2, 2])
    inputs.retention = torch.tensor(
        [[True, True], [False, False], [True, True], [False, True]]
    )
    expected_before = model.prepare_inputs(inputs)
    weight_name = (
        "audio_lm_heads.0.weight"
        if usage == "tied_head_authoritative"
        else "audio_embeddings.0.weight"
    )
    original_weight = model.audio_weight(0).clone()
    updated_weight = original_weight + 1
    model.load_weights(
        {**dict(model.named_parameters()), weight_name: updated_weight}.items()
    )
    expected_after = model.prepare_inputs(inputs)
    model.load_weights(
        {**dict(model.named_parameters()), weight_name: original_weight}.items()
    )
    model.cuda()
    gpu_inputs = MoEBatchInputs(
        **{
            name: value.cuda() if isinstance(value, torch.Tensor) else value
            for name, value in vars(inputs).items()
        }
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.prepare_inputs(gpu_inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model.prepare_inputs(gpu_inputs)
    graph.replay()
    torch.testing.assert_close(output.cpu(), expected_before, rtol=0, atol=0)
    model.load_weights(
        {**dict(model.named_parameters()), weight_name: updated_weight}.items()
    )
    graph.replay()
    torch.testing.assert_close(output.cpu(), expected_after, rtol=0, atol=0)
    torch.testing.assert_close(gpu_inputs.rows.cpu(), inputs.rows, rtol=0, atol=0)


@pytest.mark.parametrize("frames", [1, 3, 7])
@pytest.mark.parametrize("stop", [True, False])
def test_stop_step_is_excluded_but_length_limited_frame_is_kept(
    runner: MossTTSMoEModelRunner,
    frames: int,
    stop: bool,
    device: torch.device,
) -> None:
    data = MoERequestData(
        prompt=prompt(),
        stream_metadata={"stream": True, "n_vq": 2},
        req=SimpleNamespace(
            sampling_params=SimpleNamespace(stop_token_ids=[9]),
            finished=lambda: False,
            is_retracted=False,
        ),
    )
    request = SchedulerRequest(request_id="test", data=data)
    stream = MoEStreamOutputBuilder()
    chunks = []
    for index in range(frames):
        result = batch_result(
            [[0.0, 1.0]] if stop and index == frames - 1 else [[4.0, 0.0]],
            [[index, index + 1]],
            device,
        )
        runner.post_decode(result, None, None, [request])
        output = RequestOutput(request_id="test", data=result.next_token_ids.item())
        runner.post_process_outputs(
            result, SimpleNamespace(requests=[request]), {"test": output}
        )
        chunks.extend(stream("test", data, output))
    chunks.extend(stream.flush("test", data))
    assert result.next_token_ids.item() == (9 if stop else 8)
    expected_frames = frames - int(stop)
    assert len(data.output_codes) == expected_frames
    if expected_frames:
        torch.testing.assert_close(
            torch.cat([chunk.data[:, 1:] for chunk in chunks]),
            torch.stack(data.output_codes),
        )
    else:
        assert chunks == []
        with pytest.raises(RuntimeError, match="generated no audio frames"):
            apply_prism_result(data)
    assert stream.flush("test", data) == []


@pytest.mark.parametrize("vocoder_cuda_graph", [None, False, True])
def test_pipeline_registers_separate_architecture_with_decode_graphs(
    vocoder_cuda_graph: bool | None,
) -> None:
    config = MossTTSMoEPipelineConfig(
        model_path="model", vocoder_cuda_graph=vocoder_cuda_graph
    )
    assert config.architecture == "MossTTSMoEModel"
    assert not config.stage_named("tts_engine").engine.disable_cuda_graph
    assert (
        config.stage_named("tts_engine").engine.cuda_graph_backend_prefill == "disabled"
    )
    assert config.stage_named("tts_engine").stream_to == ["vocoder"]
    assert config.stage_factory_kwargs("vocoder") == {
        "codec_model_path": config.codec_model_path,
        "vocoder_cuda_graph": vocoder_cuda_graph,
        "gpu_codes_handoff": config.use_gpu_codes_handoff(),
    }


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"tp_size": 2}, "TP=1"),
        ({"disable_radix_cache": False}, "radix cache"),
        ({"chunked_prefill_size": 512}, "chunked prefill"),
        ({"enable_torch_compile": True}, "without torch.compile"),
        ({"disable_overlap_schedule": False}, "synchronous"),
    ],
)
def test_unsupported_engine_modes_fail_before_loading(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, int | bool], message: str
) -> None:
    config = SimpleNamespace(
        tp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        enable_dp_attention=False,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        enable_torch_compile=False,
        disable_overlap_schedule=True,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="disabled"),
            prefill=SimpleNamespace(backend="disabled"),
        ),
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    monkeypatch.setattr(engine_builder, "resolved_view", lambda args: config)
    with pytest.raises(ValueError, match=message):
        MossTTSMoEEngineBuilder().validate_before_infrastructure(config)


def test_sampling_tracks_request_seed_and_history_after_batch_reordering(
    runner: MossTTSMoEModelRunner,
) -> None:
    requests = [
        make_request(
            str(index),
            [[1, 2]] * (index + 1),
            seed=seed,
            sampling={"audio_top_k": 5, "audio_repetition_penalty": 1.2},
        )
        for index, seed in enumerate((17, 42))
    ]
    logits = torch.tensor([[1.0, -1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 3.0, -2.0, 0.0]])
    runner.prepare(requests, prefill=False)
    first = runner.model.batch_inputs.sample(logits.clone(), 0)
    runner.prepare(requests[::-1], prefill=False)
    second = runner.model.batch_inputs.sample(logits.flip(0).clone(), 0)
    torch.testing.assert_close(first, second.flip(0))


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_sampler_uses_fused_path_with_request_parameters(
    runner: MossTTSMoEModelRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.model.device = torch.device("cuda")
    sampler = Mock(wraps=sample_seeded_fused)
    monkeypatch.setattr(model_runner, "sample_seeded_fused", sampler)
    request = make_request(
        "sample", [[1, 2]], sampling={"audio_repetition_penalty": 1.2}
    )
    runner.prepare([request], prefill=False)
    logits = torch.randn(
        1, 1024, device="cuda", generator=torch.Generator(device="cuda").manual_seed(42)
    )
    expected_logits = logits.clone()
    expected_logits[:, 2] = torch.where(
        expected_logits[:, 2] < 0,
        expected_logits[:, 2] * 1.2,
        expected_logits[:, 2] / 1.2,
    )
    expected = MossTTSModelRunner.sample_tokens(
        expected_logits,
        temperature=1.7,
        top_p=0.8,
        top_k=25,
        seeds=torch.tensor([request.data.sampling_seed], device="cuda"),
        positions=torch.tensor([3], device="cuda"),
    )
    actual = runner.model.batch_inputs.sample(logits, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert sampler.call_count == 1


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_graph_refreshes_seed_history_and_batch_rows(
    runner: MossTTSMoEModelRunner,
) -> None:
    device = torch.device("cuda")
    config = runner.model.config
    buffers = MoEDecodeInputs(config, 4, device)
    runner.model.device = device
    requests = [
        make_request(
            str(index),
            [[1 + index, 2 + index]],
            seed=42 + index,
            sampling={
                "audio_temperature": temperature,
                "audio_top_p": top_p,
                "audio_top_k": top_k,
                "audio_repetition_penalty": penalty,
            },
        )
        for index, (temperature, top_p, top_k, penalty) in enumerate(
            [(1.7, 0.8, 25, 1.0), (0.0, 1.0, 0, 1.2), (0.8, 0.9, 50, 0.9)]
        )
    ]
    logits = torch.randn(
        4, 1024, device=device, generator=torch.Generator(device=device).manual_seed(42)
    )
    # note (Zhang Yiyang): Capture padded rows before any real request is staged.
    inputs = buffers.for_batch(4)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            inputs.sample(logits, 0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sampled = inputs.sample(logits, 0)
        captured_rows = inputs.rows.clone()

    for active in (requests, requests[::-1], requests[1:2]):
        runner.model.decode_inputs = None
        runner.prepare(active, prefill=False)
        expected = runner.model.batch_inputs.sample(logits[: len(active)].clone(), 0)
        runner.model.decode_inputs = buffers
        runner.prepare(active, prefill=False)
        graph.replay()
        torch.testing.assert_close(sampled[: len(active)], expected, rtol=0, atol=0)
        assert captured_rows[: len(active), 0].tolist() == [config.text_pad_idx] * len(
            active
        )
        torch.testing.assert_close(
            captured_rows[: len(active), 1:].cpu(),
            torch.stack([request.data.output_codes[-1] for request in active]),
        )
        for request in active:
            request.data.output_codes.append(torch.tensor([3, 4]))
            request.data.sampling_seed += 7
            request.data.state.generation_kwargs["audio_repetition_penalty"] = 1.0


@pytest.mark.parametrize("generated_frames", [0, 2])
def test_prefill_prepares_native_request_lengths(
    runner: MossTTSMoEModelRunner, generated_frames: int
) -> None:
    """Native prefill requests previously raised AttributeError before inference."""
    request = Req(
        rid="prefill",
        origin_input_text="",
        origin_input_ids=[3, 7],
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    request.output_ids.extend([7] * generated_frames)
    omni_scheduler.OmniScheduler.normalize_req_token_arrays(request)
    request.refresh_fill_ids()
    request.extend_end = len(request.full_untruncated_fill_ids)
    scheduled = make_request("prefill", [[1, 2]] * generated_frames)
    scheduled.data.req = request
    runner.prepare([scheduled], prefill=True)
    assert runner.model.batch_inputs.rows.tolist() == [
        [3, 0, 0],
        [7, 0, 0],
        *([[0, 1, 2]] * generated_frames),
    ]
    assert runner.model.batch_inputs.sample_indices.tolist() == [1 + generated_frames]


def test_stop_probability_threshold_and_mixed_batch(
    runner: MossTTSMoEModelRunner,
    monkeypatch: pytest.MonkeyPatch,
    device: torch.device,
) -> None:
    result = batch_result(
        [[4.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[0, 1], [2, 3], [4, 5]],
        device,
    )
    requests = [
        SchedulerRequest(request_id=str(i), data=MoERequestData()) for i in range(3)
    ]
    runner.post_decode(result, None, None, requests)
    ids = result.next_token_ids.cpu().tolist()
    assert ids == [8, 9, 9]
    outputs = {
        str(i): RequestOutput(request_id=str(i), data=token)
        for i, token in enumerate(ids)
    }
    runner.post_process_outputs(result, SimpleNamespace(requests=requests), outputs)
    assert [len(request.data.output_codes) for request in requests] == [1, 0, 0]
    monkeypatch.setattr(
        model_runner,
        "PRISM_STOP_THRESHOLD",
        result.logits_output.next_token_logits.softmax(-1)[1, 1].item(),
    )
    runner.post_decode(result, None, None, requests)
    assert result.next_token_ids.cpu().tolist() == [8, 8, 9]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pending_decode_uses_latest_device_frame_and_resolves_in_order(runner):
    device = torch.device("cuda")
    runner.model.device = device
    runner.model.decode_inputs = MoEDecodeInputs(runner.model.config, 4, device)
    runner.next_host_staging = lambda shape, dtype: torch.empty(
        shape, dtype=dtype, pin_memory=True
    )
    requests = [make_request("left", [[1, 2]]), make_request("right", [[3, 4]])]
    first = batch_result([[4.0, 0.0], [4.0, 0.0]], [[5, 6], [7, 8]], device)
    first_host = runner.post_decode_launch(first, None, requests)
    runner.prepare(requests, prefill=False)
    assert runner.model.decode_inputs.rows[:2, 1:].tolist() == [[5, 6], [7, 8]]
    assert runner.model.decode_inputs.positions[:2].tolist() == [4, 4]
    second = batch_result([[4.0, 0.0], [4.0, 0.0]], [[9, 10], [11, 12]], device)
    second_host = runner.post_decode_launch(second, None, requests)
    torch.cuda.synchronize()
    outputs = {
        r.request_id: RequestOutput(request_id=r.request_id, data=8) for r in requests
    }
    runner.post_decode_resolve(first_host, first, None, None, requests)
    runner.post_process_outputs(first, SimpleNamespace(requests=requests), outputs)
    assert [r.data.output_codes[-1].tolist() for r in requests] == [[5, 6], [7, 8]]
    runner.prepare(requests[::-1], prefill=False)
    assert runner.model.decode_inputs.rows[:2, 1:].tolist() == [[11, 12], [9, 10]]
    assert runner.model.decode_inputs.positions[:2].tolist() == [6, 6]
    requests[1].data.req = SimpleNamespace(finished=lambda: False, is_retracted=True)
    runner.post_decode_resolve(second_host, second, None, None, requests)
    runner.post_process_outputs(second, SimpleNamespace(requests=requests), outputs)
    assert requests[0].data.output_codes[-1].tolist() == [9, 10]
    assert len(requests[1].data.output_codes) == 2


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_reprefill_discards_speculative_sampling_state(runner):
    runner.model.device = torch.device("cuda")
    buffers = MoEDecodeInputs(runner.model.config, 4, runner.model.device)
    runner.model.decode_inputs = buffers
    request = make_request("retry", [[1, 2]])
    request.data.sampling_steps = 3
    request.data.next_codes_device = torch.tensor([9, 10], device="cuda")
    request.data.req = SimpleNamespace(prefix_len=0, extend_len=3)
    buffers.previous_upload = object()
    runner.prepare([request], prefill=True)
    assert request.data.sampling_steps == 1
    assert request.data.next_codes_device is None
    assert buffers.previous_upload is None
    assert runner.model.batch_inputs.rows[-1, 1:].tolist() == [1, 2]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_device_penalty_history_survives_pending_frames_and_row_reordering(runner):
    runner.model.device = torch.device("cuda")
    runner.model.fused_decode_history = True
    buffers = MoEDecodeInputs(runner.model.config, 4, runner.model.device)
    runner.model.decode_inputs = buffers
    runner.next_host_staging = lambda shape, dtype: torch.empty(
        shape, dtype=dtype, pin_memory=True
    )
    requests = [
        make_request(
            str(i),
            [[i + 1, i + 2]],
            sampling={"audio_temperature": 0.0, "audio_repetition_penalty": 1.2},
        )
        for i in range(2)
    ]
    runner.prepare(requests, prefill=False)
    expected = buffers.history[:2].clone()
    logits = torch.zeros(2, 2, 1024, device="cuda")
    logits[:, 0, 5] = 6
    logits[:, 1, 6] = 6
    selected = model_runner.sample_seeded_fused(
        logits,
        temperature=buffers.temperature[:2],
        top_p=buffers.top_p[:2],
        top_k=buffers.top_k[:2],
        seeds=buffers.seeds[:2],
        positions=buffers.positions[:2],
        repetition_penalty=buffers.penalty[:2],
        history=buffers.history[:2],
        update_history=True,
    )
    expected.scatter_(2, selected[:, :, None], True)
    result = batch_result(
        [[4.0, 0.0], [4.0, 0.0]], [[0, 0], [0, 0]], torch.device("cuda")
    )
    result.logits_output.customized_info["audio_codes"] = selected
    runner.post_decode_launch(result, None, requests)
    runner.prepare(requests, prefill=False)
    assert torch.equal(buffers.history[:2], expected)
    runner.prepare(requests[::-1], prefill=False)
    assert torch.equal(buffers.history[:2], expected.flip(0))
    requests[0].data.state.generation_kwargs["audio_repetition_penalty"] = 0.9
    runner.prepare(requests, prefill=False)
    assert torch.equal(buffers.history[:2], expected)


@pytest.mark.parametrize("wait_ms,notice_ms", [(None, None), (15.0, 0.0), (20.0, 4.0)])
@pytest.mark.parametrize("refill_count", [None, 3])
def test_prefill_wait_configuration_reaches_the_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    wait_ms: float | None,
    notice_ms: float | None,
    refill_count: int | None,
) -> None:
    options = FactoryArgs(
        prefill_coalesce_wait_ms=wait_ms,
        prefill_coalesce_notice_wait_ms=notice_ms,
        refill_chunk_count=refill_count,
    ).model_dump(exclude_none=True)
    builder = MossTTSMoEEngineBuilder(**options)
    scheduler_options = builder.extra_scheduler_kwargs()
    assert scheduler_options["prefill_coalesce_wait_ms"] == (
        32.0 if wait_ms is None else wait_ms
    )
    assert scheduler_options["prefill_coalesce_notice_wait_ms"] == (
        12.0 if notice_ms is None else notice_ms
    )
    constructor = Mock()
    monkeypatch.setattr(stage_module, "MossTTSMoEEngineBuilder", constructor)
    stage_module.create_sglang_tts_engine_executor("model", **options)
    assert constructor.call_args.kwargs["prefill_coalesce_wait_ms"] == wait_ms
    assert constructor.call_args.kwargs["prefill_coalesce_notice_wait_ms"] == notice_ms
    assert constructor.call_args.kwargs["refill_chunk_count"] == refill_count
    request_builder, _ = builder.make_adapters(Mock())
    assert request_builder.keywords["refill_chunk_count"] == refill_count
    pipeline = MossTTSMoEPipelineConfig(model_path="model")
    pipeline.stage_named("vocoder").factory.refill_chunk_count = refill_count
    assert (
        pipeline.stage_factory_kwargs("tts_engine")["refill_chunk_count"]
        == refill_count
    )


@pytest.mark.parametrize(
    "options",
    [
        {"prefill_coalesce_wait_ms": 0.0},
        {"prefill_coalesce_wait_ms": -1.0},
        {"prefill_coalesce_wait_ms": float("inf")},
        {"prefill_coalesce_notice_wait_ms": -1.0},
        {"prefill_coalesce_notice_wait_ms": float("nan")},
        {"prefill_coalesce_notice_wait_ms": float("inf")},
    ],
)
def test_invalid_prefill_waits_fail_before_infrastructure(
    options: dict[str, float],
) -> None:
    with pytest.raises(ValueError, match="finite"):
        MossTTSMoEEngineBuilder(**options)


@pytest.mark.parametrize("refill_count", [0, -1, 1.5])
def test_refill_count_requires_whole_positive_packets(
    refill_count: int | float,
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        MossTTSMoEEngineBuilder(refill_chunk_count=refill_count)


@pytest.mark.parametrize("enabled", [False, True])
def test_decode_prologue_is_an_explicit_factory_option(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    from sglang_omni.models.moss_tts_moe import stages
    from sglang_omni.models.moss_tts_moe.engine_builder import MossTTSMoEEngineBuilder

    assert not MossTTSMoEEngineBuilder().enable_decode_attention_prologue
    assert (
        MossTTSMoEEngineBuilder(
            enable_decode_attention_prologue=enabled
        ).enable_decode_attention_prologue
        is enabled
    )
    constructor = Mock()
    monkeypatch.setattr(stages, "MossTTSMoEEngineBuilder", constructor)
    stages.create_sglang_tts_engine_executor(
        "model", enable_decode_attention_prologue=enabled
    )
    assert constructor.call_args.kwargs["enable_decode_attention_prologue"] is enabled


@pytest.mark.parametrize(
    "enable_rl,explicit_idle,expected_idle",
    [
        (False, None, False),
        (True, None, True),
        (False, True, True),
        (True, False, False),
    ],
)
def test_rl_idle_prefill_coalescing_and_async_decode_min_batch_defaults(
    monkeypatch: pytest.MonkeyPatch,
    enable_rl: bool,
    explicit_idle: bool | None,
    expected_idle: bool,
) -> None:
    builder = MossTTSMoEEngineBuilder(
        enable_rl=enable_rl,
        prefill_coalesce_when_idle=explicit_idle,
    )
    scheduler_options = builder.extra_scheduler_kwargs()
    assert builder.async_decode_min_batch_size == 1
    assert scheduler_options["async_decode_min_batch_size"] == 1
    assert scheduler_options["prefill_coalesce_when_idle"] is expected_idle

    constructor = Mock()
    monkeypatch.setattr(stage_module, "MossTTSMoEEngineBuilder", constructor)
    stage_module.create_sglang_tts_engine_executor(
        "model",
        enable_rl=enable_rl,
        prefill_coalesce_when_idle=explicit_idle,
    )
    assert constructor.call_args.kwargs["async_decode_min_batch_size"] == 1
    assert constructor.call_args.kwargs["prefill_coalesce_when_idle"] is explicit_idle

    with pytest.raises(ValueError, match="async_decode_min_batch_size"):
        MossTTSMoEEngineBuilder(async_decode_min_batch_size=0)
    with pytest.raises(ValueError, match="prefill_coalesce_when_idle"):
        MossTTSMoEEngineBuilder(prefill_coalesce_when_idle=1)  # type: ignore[arg-type]
