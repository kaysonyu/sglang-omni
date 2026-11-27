# SPDX-License-Identifier: Apache-2.0
"""Parallel placement, replicated sampling and real checkpoint shard contracts."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as distributed
from safetensors import safe_open
from sglang.srt.distributed import get_tp_group
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from transformers import AutoConfig, AutoTokenizer

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.moss_tts.hf_loading import (
    load_moss_processor_class,
    moss_transformers_processor_compat,
)
from sglang_omni.models.moss_tts_moe import engine_builder as engine_module
from sglang_omni.models.moss_tts_moe.config import Variants
from sglang_omni.models.moss_tts_moe.engine_builder import MossTTSMoEEngineBuilder
from sglang_omni.models.moss_tts_moe.request_builders import preprocess_prism_payload
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage


@pytest.mark.parametrize(
    "variant, tensor_parallel_size, expert_parallel_size, handoff",
    [
        ("split", 1, 1, False),
        ("pro6000_split", 1, 1, False),
        ("tp2", 2, 1, True),
        ("ep2", 2, 2, True),
        ("tp4", 4, 1, True),
        ("ep4", 4, 4, True),
        ("tp2_split", 2, 1, False),
        ("ep2_split", 2, 2, False),
        ("dp2", 1, 1, False),
        ("tp2_dp2", 2, 1, False),
    ],
)
def test_examples_resolve_transport_and_engine_topology(
    variant: str, tensor_parallel_size: int, expert_parallel_size: int, handoff: bool
) -> None:
    config = ConfigManager.from_file(
        str(
            Path(__file__).parents[3]
            / "examples/configs"
            / f"moss_tts_moe_{variant}.yaml"
        )
    ).config
    engine = config.stage_named("tts_engine")
    assert engine.tp_size == tensor_parallel_size
    assert engine.engine.overrides().get("ep_size", 1) == expert_parallel_size
    assert config.use_gpu_codes_handoff() is handoff
    assert config.stage_factory_kwargs("tts_engine")["gpu_codes_handoff"] is handoff
    assert config.stage_factory_kwargs("vocoder")["gpu_codes_handoff"] is handoff
    if tensor_parallel_size > 1:
        assert (
            config.resolved_stage_env_defaults("tts_engine")[
                "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"
            ]
            == "false"
        )
        engine.env["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] = "true"
        assert (
            config.resolved_stage_env_defaults("tts_engine")[
                "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"
            ]
            == "true"
        )
    else:
        pass
    if variant == "split":
        assert (
            Variants["split"](model_path="model").gpu_placement == config.gpu_placement
        )


def test_follower_never_constructs_a_gpu_codes_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = Mock()
    worker.model_runner.model.device = torch.device("cuda:1")
    builder = MossTTSMoEEngineBuilder(tp_rank=1, tp_size=2, gpu_codes_root=tmp_path)
    plain_runner = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(engine_module, "MossTTSMoEModelRunner", plain_runner)
    monkeypatch.setattr(
        engine_module,
        "GpuCodesRunner",
        Mock(side_effect=AssertionError("Follower opened a GPU producer")),
    )
    output_processor = Mock()
    output = builder.make_model_runner(worker, output_processor)
    assert output is plain_runner.return_value
    plain_runner.assert_called_once_with(worker, output_processor)
    assert not list(tmp_path.iterdir())
    assert builder.infra_kwargs()["tp_rank"] == 1


def parallel_rank_check(
    rank: int,
    tensor_parallel_size: int,
    expert_parallel_size: int,
    nccl_port: int,
    checkpoint_path: str,
    output_directory: str,
    batch_size: int = 4,
    exercise_batch_sizes: bool = False,
) -> None:
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    scheduler = MossTTSMoEEngineBuilder(
        tp_rank=rank,
        tp_size=tensor_parallel_size,
        ep_size=expert_parallel_size,
        nccl_port=nccl_port,
        enable_async_decode=False,
    ).build(
        checkpoint_path,
        gpu_id=rank,
        server_args_overrides={
            "context_length": 4096,
            "max_total_tokens": max(8192, batch_size * 256),
            "max_running_requests": batch_size,
            "cuda_graph_max_bs": batch_size,
            "disable_cuda_graph_padding": exercise_batch_sizes,
            "mem_fraction_static": 0.5,
            "attention_backend": (
                "flashinfer"
                if torch.cuda.get_device_capability(rank)[0] == 12
                else "fa3"
            ),
        },
    )
    worker = scheduler.model_runner.tp_worker
    model = scheduler.model_runner.model
    assert len(model.loaded_checkpoint_tensors) == 390
    checkpoint = Path(checkpoint_path)
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for layer in (1, 14, 27):
        experts = model.transformer.layers[layer].mlp.experts
        prefix = f"transformer.layers.{layer}.mlp.experts"
        local_experts = 96 // expert_parallel_size
        local_width = 768 // (tensor_parallel_size // expert_parallel_size)
        for suffix, parameter in (
            ("gate_up_proj", experts.w13_weight),
            ("down_proj", experts.w2_weight),
        ):
            name = f"{prefix}.{suffix}"
            with safe_open(
                checkpoint / weight_map[name], framework="pt", device="cpu"
            ) as weights:
                expected = weights.get_tensor(name)
            if expert_parallel_size > 1:
                expected = expected[rank * local_experts : (rank + 1) * local_experts]
            elif suffix == "gate_up_proj":
                gate, up = expected.chunk(2, dim=1)
                expected = torch.cat(
                    (
                        gate[:, rank * local_width : (rank + 1) * local_width],
                        up[:, rank * local_width : (rank + 1) * local_width],
                    ),
                    dim=1,
                )
            else:
                expected = expected[:, :, rank * local_width : (rank + 1) * local_width]
            assert torch.equal(parameter.cpu(), expected)
    records: list[dict[str, str | int | bool]] = []
    original_forward = worker.forward_batch_generation

    def forward(
        forward_batch: ForwardBatch, *, batch: ScheduleBatch | None = None
    ) -> GenerationBatchResult:
        history = model.decode_inputs.history.clone()
        result = original_forward(forward_batch, batch=batch)
        codes = result.logits_output.customized_info["audio_codes"][
            : forward_batch.batch_size
        ].clone()
        stop = result.logits_output.next_token_logits.clone()
        assert stop.dtype == torch.float32 and codes.shape[1] == 24
        matches_eager = True
        if result.can_run_cuda_graph:
            after = model.decode_inputs.history.clone()
            graph = worker.model_runner.decode_cuda_graph_runner
            try:
                worker.model_runner.decode_cuda_graph_runner = None
                model.decode_inputs.history.copy_(history)
                eager = original_forward(forward_batch, batch=batch)
                matches_eager = torch.equal(
                    codes,
                    eager.logits_output.customized_info["audio_codes"][
                        : forward_batch.batch_size
                    ],
                )
                matches_eager = matches_eager and torch.equal(
                    stop, eager.logits_output.next_token_logits
                )
            finally:
                worker.model_runner.decode_cuda_graph_runner = graph
                model.decode_inputs.history.copy_(after)
        records.append(
            {
                "batch": forward_batch.batch_size,
                "graph": bool(result.can_run_cuda_graph),
                "matches_eager": matches_eager,
                "codes": hashlib.sha256(
                    codes.cpu().contiguous().view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
                "stop": hashlib.sha256(
                    stop.cpu().contiguous().view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
                "lengths": str(forward_batch.seq_lens.cpu().tolist()),
            }
        )
        if exercise_batch_sizes:
            # note (Zhang Yiyang): Compare real logits, then force continuation so request budgets exercise every batch size.
            result.logits_output.next_token_logits[:, 0] = 0
            result.logits_output.next_token_logits[:, 1] = -100
        else:
            pass
        return result

    worker.forward_batch_generation = forward
    failures: list[BaseException] = []

    def run_scheduler() -> None:
        try:
            torch.cuda.set_device(rank)
            scheduler.start()
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=run_scheduler, daemon=True)
    if not exercise_batch_sizes or rank != 0:
        thread.start()
    else:
        pass
    try:
        if rank == 0:
            with moss_transformers_processor_compat():
                processor = load_moss_processor_class(checkpoint_path)(
                    tokenizer=AutoTokenizer.from_pretrained(
                        checkpoint_path, trust_remote_code=True
                    ),
                    audio_tokenizer=None,
                    model_config=AutoConfig.from_pretrained(
                        checkpoint_path, trust_remote_code=True
                    ),
                )
            for index in range(batch_size):
                payload = preprocess_prism_payload(
                    StagePayload(
                        request_id=str(index),
                        data={},
                        request=OmniRequest(
                            inputs="Hello, this is a parallel speech test.",
                            params={
                                "max_new_tokens": (
                                    index + 2 if exercise_batch_sizes else 8
                                ),
                                "seed": 42 + index,
                            },
                        ),
                    ),
                    processor=processor,
                    reference_encoder=None,
                )
                scheduler.inbox.put(
                    IncomingMessage(
                        request_id=str(index), type="new_request", data=payload
                    )
                )
            if exercise_batch_sizes:
                thread.start()
            else:
                pass
            pending = {str(index) for index in range(batch_size)}
            while pending:
                try:
                    message = scheduler.outbox.get(timeout=120)
                except queue.Empty as error:
                    raise RuntimeError(
                        f"Parallel request timeout: {failures}"
                    ) from error
                if message.type == "error":
                    raise RuntimeError(str(message))
                elif message.type == "result":
                    pending.remove(message.request_id)
            scheduler.inbox.put(IncomingMessage(request_id="", type="stop"))
        thread.join(timeout=150)
        assert not thread.is_alive() and not failures, failures
        assert sum(record["graph"] for record in records) >= 2
        gathered = [None] * tensor_parallel_size
        distributed.all_gather_object(gathered, records, group=get_tp_group().cpu_group)
        assert all(value == records for value in gathered)
        Path(output_directory, f"rank{rank}.json").write_text(json.dumps(records))
        assert all(record["matches_eager"] for record in records)
        if exercise_batch_sizes:
            assert {record["batch"] for record in records if record["graph"]} == set(
                range(1, batch_size + 1)
            )
        else:
            pass
    finally:
        scheduler.stop()
        distributed.destroy_process_group()


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "tensor_parallel_size,expert_parallel_size", [(2, 1), (2, 2), (4, 1), (4, 4)]
)
def test_real_parallel_checkpoint_and_multistep_graph(
    tmp_path: Path, tensor_parallel_size: int, expert_parallel_size: int
) -> None:
    checkpoint = os.environ.get("MOSS_TTS_MOE_TEST_MODEL")
    if not checkpoint or torch.cuda.device_count() < tensor_parallel_size:
        pytest.skip("A local checkpoint and enough idle visible GPUs are required")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    torch.multiprocessing.spawn(
        parallel_rank_check,
        args=(
            tensor_parallel_size,
            expert_parallel_size,
            port,
            checkpoint,
            str(tmp_path),
        ),
        nprocs=tensor_parallel_size,
        join=True,
    )


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="SM120 FlashInfer decode graphs",
)
@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_real_decode_graph_without_padding_matches_every_eager_batch(
    tmp_path: Path, tensor_parallel_size: int
) -> None:
    checkpoint = os.environ.get("MOSS_TTS_MOE_TEST_MODEL")
    if not checkpoint or torch.cuda.device_count() < tensor_parallel_size:
        pytest.skip("A local checkpoint and enough idle visible GPUs are required")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    torch.multiprocessing.spawn(
        parallel_rank_check,
        args=(
            tensor_parallel_size,
            1,
            port,
            checkpoint,
            str(tmp_path),
            32,
            True,
        ),
        nprocs=tensor_parallel_size,
        join=True,
    )
