# SPDX-License-Identifier: Apache-2.0
"""GPU codes visibility, lease lifetime, and graph packing contracts."""

import multiprocessing as mp
import threading
from pathlib import Path
from types import MethodType
from types import SimpleNamespace as S
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.scheduler import GenerationBatchResult

from sglang_omni.models.moss_tts_local.streaming_vocoder import LocalStreamState
from sglang_omni.models.moss_tts_moe import engine_builder
from sglang_omni.models.moss_tts_moe.config import MossTTSMoEPipelineConfig
from sglang_omni.models.moss_tts_moe.gpu_codes_buffer import (
    BufferLease,
    CodesConsumer,
    CodesProducer,
    CodeWrite,
    GraphCodesPacker,
    pack_frames_kernel,
)
from sglang_omni.models.moss_tts_moe.gpu_codes_runner import (
    GpuCodesOutputBuilder,
    GpuCodesRunner,
)
from sglang_omni.models.moss_tts_moe.gpu_codes_vocoder import CodesRead, GpuCodesVocoder
from sglang_omni.models.moss_tts_moe.request_builders import (
    MoERequestData,
    MoEStreamOutputBuilder,
)
from sglang_omni.scheduling.streaming_vocoder import INITIAL_CODEC_CHUNK_FRAMES_PARAM
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)


def consume(root, pipe):
    consumer = CodesConsumer(Path(root), torch.device("cuda:0"))
    pipe.send("attached")
    while True:
        command = pipe.recv()
        if command is None:
            break
        slots, positions, expected, event = command
        torch.cuda.current_stream().wait_event(consumer.events[event])
        actual = torch.stack(
            [
                consumer.buffer[slot, position]
                for slot, position in zip(slots, positions)
            ]
        ).cpu()
        assert actual.tolist() == expected
        for slot in slots:
            consumer.control[slot, 4] = consumer.control[slot, 0]
        pipe.send("checked")
    del consumer
    torch.cuda.synchronize()
    pipe.send("closed")


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ipc_visibility_generation_fence_and_reuse(tmp_path):
    producer = CodesProducer(tmp_path, 64, 24, torch.device("cuda:0"))
    assert not np.any(producer.control)
    assert not torch.any(producer.generations)
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=consume, args=(str(tmp_path), child))
    process.start()
    try:
        assert parent.poll(60) and parent.recv() == "attached"
        for step, count in enumerate([1, 3, 8, 16, 32, 64, 3, 64]):
            leases = [producer.acquire(f"{step}-{i}") for i in range(count)]
            requests = [CodeWrite(lease=lease, position=step) for lease in leases]
            expected = (
                torch.arange(count * 24, dtype=torch.long).reshape(count, 24)
                + step * 10000
            )
            receipt = producer.write(expected.cuda(), requests)
            views, event = receipt.frames, receipt.event_index
            for lease in leases:
                lease.committed_event = event
                producer.publish(lease, step + 1)
            parent.send(
                ([x.slot for x in leases], [step] * count, expected.tolist(), event)
            )
            assert parent.poll(60) and parent.recv() == "checked"
            torch.testing.assert_close(
                torch.stack(views).cpu(), expected, rtol=0, atol=0
            )
            for lease in leases:
                producer.finish(lease.request_id)
        old = producer.acquire("old")
        old_request = CodeWrite(lease=old, position=0)
        old_value = torch.full((1, 24), 77, dtype=torch.long, device="cuda")
        producer.write(old_value, [old_request])
        torch.cuda.synchronize()
        producer.control[old.slot, 4] = old.generation
        producer.finish("old")
        new = producer.acquire("new")
        assert new.slot == old.slot
        new_request = CodeWrite(lease=new, position=0)
        values = torch.full((1, 24), 88, dtype=torch.long, device="cuda")
        producer.write(values, [new_request])
        producer.write(old_value, [old_request])
        torch.cuda.synchronize()
        torch.testing.assert_close(
            producer.buffer[new.slot, 0].cpu(), values[0].cpu(), rtol=0, atol=0
        )
        parent.send(None)
        assert parent.poll(60) and parent.recv() == "closed"
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [1, 3, 8, 16, 32, 64])
@pytest.mark.parametrize("frames", [1, 4, 10, 25])
def test_direct_graph_pack_padding_and_allocation(rows, frames):
    packer = GraphCodesPacker(64, 25, 24, torch.device("cuda:0"))
    values = torch.arange(rows * frames * 24, dtype=torch.long, device="cuda").reshape(
        rows, frames, 24
    )
    count = max(1, rows - 1)
    slot_frames = {
        row: [frame for frame in values[row, : max(1, frames - row % 3)]]
        for row in range(count)
    }
    entry = S(
        static_codes=torch.full(
            (24, rows, frames), -999, dtype=torch.long, device="cuda"
        ),
        static_lengths=torch.zeros(rows, dtype=torch.long, device="cuda"),
        static_state_slot_ids=torch.zeros(rows, dtype=torch.long, device="cuda"),
        static_valid_rows=torch.zeros(rows, dtype=torch.bool, device="cuda"),
    )
    packer.prepare(entry, slot_frames, 64)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    pointer = entry.static_codes.data_ptr()
    packer.prepare(entry, slot_frames, 64)
    torch.cuda.synchronize()
    assert (
        torch.cuda.memory_allocated() == before
        and entry.static_codes.data_ptr() == pointer
    )
    expected = torch.zeros((24, rows, frames), dtype=torch.long)
    for row, frame_list in slot_frames.items():
        expected[:, row, : len(frame_list)] = values[row, : len(frame_list)].T.cpu()
    torch.testing.assert_close(entry.static_codes.cpu(), expected, rtol=0, atol=0)
    assert entry.static_lengths.cpu().tolist() == [
        len(v) for v in slot_frames.values()
    ] + [0] * (rows - count)
    assert entry.static_valid_rows.cpu().tolist() == [True] * count + [False] * (
        rows - count
    )
    assert entry.static_state_slot_ids.cpu().tolist() == list(slot_frames) + list(
        range(64, 64 + rows - count)
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_handoff_setup_warms_all_packing_buckets(tmp_path, monkeypatch):
    """Packing a later graph bucket previously compiled during live streaming."""
    batch_sizes, frame_sizes = (1, 2, 4, 8, 16, 32, 64), (4, 10, 25)
    graphs = {
        (rows, frames): S(
            static_codes=torch.empty(
                (24, rows, frames), dtype=torch.long, device="cuda"
            ),
            static_lengths=torch.empty(rows, dtype=torch.long, device="cuda"),
            static_state_slot_ids=torch.empty(rows, dtype=torch.long, device="cuda"),
            static_valid_rows=torch.empty(rows, dtype=torch.bool, device="cuda"),
        )
        for rows in batch_sizes
        for frames in frame_sizes
    }
    session = S(
        batch_sizes=batch_sizes,
        frame_sizes=frame_sizes,
        device=torch.device("cuda"),
        cg_runner=S(graphs=graphs),
    )
    scheduler = S(
        ensure_session=lambda: session, stream_chunk_frames=25, stream_slots=64, n_vq=24
    )
    pack_frames_kernel.device_caches[torch.cuda.current_device()][0].clear()
    GpuCodesVocoder.setup_gpu_handoff(
        scheduler,
        tmp_path,
    )
    monkeypatch.setattr(
        pack_frames_kernel,
        "_do_compile",
        Mock(side_effect=AssertionError("Request-time codes packing JIT")),
    )
    values = torch.arange(24, dtype=torch.long, device="cuda")
    for (rows, frames), entry in graphs.items():
        scheduler.direct_packer.prepare(entry, {0: [values] * frames}, 64)
        torch.testing.assert_close(
            entry.static_codes[:, 0], values[:, None].expand(-1, frames)
        )
        assert not torch.any(entry.static_codes[:, 1:])


@pytest.mark.parametrize(
    "initial,prefix_frames,refill_frames,refill_count",
    [
        (1, 0, None, None),
        (4, 7, None, None),
        (5, 0, None, None),
        (9, 7, None, None),
        (2, 0, 3, None),
        (2, 7, 3, None),
        (2, 0, 3, 3),
        (2, 7, 3, 3),
    ],
)
def test_publication_preserves_chunk_thresholds_and_prefix(
    initial, prefix_frames, refill_frames, refill_count
):
    producer = S(channels=24, control=np.zeros((3, 8), dtype=np.int64))
    producer.publish = MethodType(CodesProducer.publish, producer)
    metadata = {
        INITIAL_CODEC_CHUNK_FRAMES_PARAM: initial,
        "stream": True,
        "n_vq": 24,
        "modality": "audio_codes",
    }
    if refill_frames is not None:
        metadata["refill_chunk_frames"] = refill_frames
    if refill_count is not None:
        metadata["refill_chunk_count"] = refill_count
    else:
        pass
    prefix = (
        torch.arange(prefix_frames * 24).reshape(prefix_frames, 24)
        if prefix_frames
        else None
    )
    states = [
        MoERequestData(
            req=S(sampling_params=S(stop_token_ids=[9])),
            prompt={"input_ids": torch.zeros(1, 25, dtype=torch.long)},
            stream_metadata=metadata,
            audio_prefix_codes=prefix,
        )
        for _ in range(2)
    ]
    states[1].gpu_codes_lease = BufferLease(0, 7, "test")
    builders = [MoEStreamOutputBuilder(), GpuCodesOutputBuilder(producer)]
    published = 0
    publication_frames = []
    controls = []
    for step in range(19):
        for state in states:
            state.output_codes.append(torch.full((24,), step, dtype=torch.long))
        old = builders[0]("test", states[0], RequestOutput(request_id="test", data=8))
        controls.extend(
            builders[1]("test", states[1], RequestOutput(request_id="test", data=8))
        )
        if old:
            published = step + 1
            publication_frames.append(published)
        assert int(producer.control[0, 1]) == published
    if refill_count == 3:
        assert publication_frames == [2, 5, 8, 11]
    else:
        pass
    builders[1].flush("test", states[1])
    assert int(producer.control[0, 1]) == 19
    assert len(controls) == 1
    message = controls[0]
    assert message.metadata["gpu_codes_control"] is True
    assert message.data.shape == (prefix_frames + 1, 25)
    assert message.data[0, :2].tolist() == [0, 7]
    assert message.data.device.type == "cpu"
    if prefix is not None:
        torch.testing.assert_close(message.data[1:, 1:], prefix)
    assert (
        builders[1]("test", states[1], RequestOutput(request_id="test", data=9)) == []
    )
    assert int(producer.control[0, 1]) == 19


def test_capacity_falls_back_until_consumer_acknowledges():
    producer = CodesProducer.__new__(CodesProducer)
    producer.control = np.zeros((3, 8), dtype=np.int64)
    producer.lease_lock = threading.Lock()
    producer.retired = []
    producer.leases = {}
    producer.free_slots = [0]
    producer.next_generation = 1
    first = producer.acquire("first")
    producer.finish("first", aborted=True)
    assert producer.acquire("waiting") is None
    producer.control[first.slot, 4] = first.generation
    second = producer.acquire("second")
    assert second.slot == first.slot and second.generation > first.generation


def test_gpu_handoff_requires_same_device_and_one_consumer(monkeypatch):
    monkeypatch.setattr("sglang_omni.models.moss_tts_moe.config.sys.platform", "linux")
    monkeypatch.setattr(
        "sglang_omni.models.moss_tts_moe.config.platform.machine", lambda: "x86_64"
    )
    config = MossTTSMoEPipelineConfig(model_path="model")
    assert config.stage_factory_kwargs("tts_engine")["gpu_codes_handoff"] is True
    config.stage_named("vocoder").gpu = 1
    assert config.stage_factory_kwargs("tts_engine")["gpu_codes_handoff"] is False
    config.stage_named("vocoder").gpu = 0
    config.gpu_codes_handoff = False
    assert config.stage_factory_kwargs("vocoder")["gpu_codes_handoff"] is False


def test_tts_factory_wires_gpu_lease_cleanup_without_generation_only_arguments(
    monkeypatch,
):
    """The TTS factory does not supply the generic generation factory's extras argument."""
    runner = GpuCodesRunner.__new__(GpuCodesRunner)
    producer = S(finish=Mock())
    runner.producer = producer
    monkeypatch.setattr(engine_builder, "MoEScheduler", lambda **keywords: keywords)
    builder = engine_builder.MossTTSMoEEngineBuilder()
    scheduler = builder.make_scheduler(
        model_worker=None,
        tree_cache=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        server_args=None,
        model_config=None,
        model_runner=runner,
        request_builder=None,
        result_adapter=None,
    )
    assert scheduler["stream_output_builder"].producer is producer
    scheduler["abort_callback"]("cancelled")
    producer.finish.assert_called_once_with("cancelled", aborted=True)
    scheduler["request_finished_callback"]("finished")
    assert producer.finish.call_args.args == ("finished",)


def test_default_transport_matches_first_refill_and_steady_codec_frames():
    """The first frame used to wait for a later five-frame transport block."""
    data = MoERequestData(
        req=S(sampling_params=S(stop_token_ids=[9])),
        prompt={"input_ids": torch.zeros(1, 25, dtype=torch.long)},
        stream_metadata={"stream": True, "n_vq": 24},
    )
    builder = MoEStreamOutputBuilder()
    messages = []
    for step in range(45):
        data.output_codes.append(torch.full((24,), step, dtype=torch.long))
        messages.extend(builder("test", data, RequestOutput(request_id="test", data=8)))
    assert [message.data.shape[0] for message in messages] == [4, 10, 25]
    messages.extend(builder.flush("test", data))
    assert [message.data.shape[0] for message in messages] == [4, 10, 25, 6]
    torch.testing.assert_close(
        torch.cat([message.data[:, 1:] for message in messages]),
        torch.stack(data.output_codes),
        rtol=0,
        atol=0,
    )


def test_eos_waits_for_atomic_batch_publication(monkeypatch):
    """EOS arriving during a publication must not drop the final GPU codes."""
    scheduler = GpuCodesVocoder.__new__(GpuCodesVocoder)
    control = np.zeros((2, 8), dtype=np.int64)
    control[0, :4] = [7, 4, 0, 1]
    control[-1, 4] = 1
    frames = torch.arange(8).reshape(1, 4, 2)
    scheduler.consumer = S(control=control, buffer=frames, events=["written"])
    scheduler.direct_reads = {"req": CodesRead(slot=0, generation=7)}
    scheduler.direct_prefixes = {}
    scheduler.direct_done = set()
    scheduler.pending_done = set()
    scheduler.stream_states = {"req": LocalStreamState()}
    scheduler.ensure_session = lambda: S(device=torch.device("cpu"))
    waited = []
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: S(wait_event=waited.append)
    )
    scheduler.on_stream_done("req")
    assert "req" not in scheduler.pending_done
    control[-1, 4] = 2
    scheduler.poll_codes()
    assert "req" in scheduler.pending_done
    assert waited == ["written"]
    torch.testing.assert_close(
        torch.stack(scheduler.stream_states["req"].pending), frames[0]
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("direct", [(True, True), (True, False), (False, False)])
def test_runner_mixed_batches_keep_codes_and_drop_stop_frame(tmp_path, direct):
    runner = GpuCodesRunner.__new__(GpuCodesRunner)
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    runner.model = S(
        config=S(audio_end_token_id=9, audio_assistant_gen_slot_token_id=8),
        batch_inputs=None,
    )
    runner.producer = CodesProducer(tmp_path, 2, 2, torch.device("cuda:0"))
    runner.host_staging_buffers = []
    runner.staging_slot = 0
    states = [
        MoERequestData(
            req=S(finished=lambda: False, is_retracted=False),
            gpu_codes_lease=runner.producer.acquire(str(index)) if enabled else None,
        )
        for index, enabled in enumerate(direct)
    ]
    requests = [
        SchedulerRequest(request_id=str(index), data=data)
        for index, data in enumerate(states)
    ]
    codes = torch.tensor([[11, 12], [21, 22]], device="cuda")
    result = GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=torch.tensor([[5.0, 0.0], [5.0, 0.0]], device="cuda"),
            customized_info={"audio_codes": codes},
        )
    )
    runner.post_decode(result, None, None, requests)
    torch.cuda.synchronize()
    runner.post_process_outputs(
        result,
        SchedulerOutput(requests=requests, batch_data=None),
        {
            "0": RequestOutput(request_id="0", data=8),
            "1": RequestOutput(request_id="1", data=9),
        },
    )
    torch.testing.assert_close(states[0].output_codes[0].cpu(), codes[0].cpu())
    assert states[0].output_codes[0].is_cuda == direct[0]
    assert states[1].output_codes == []
