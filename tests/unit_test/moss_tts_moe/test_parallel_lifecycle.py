# SPDX-License-Identifier: Apache-2.0
"""Leader-controlled shutdown and independent AR/codec replica capacities."""

from pathlib import Path
from queue import Queue

import pytest

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.moss_tts_moe.gpu_codes_runner import MoEScheduler
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler


def make_scheduler(
    tp_size: int, tensor_parallel_rank: int, scheduler_thread_id: int | None
) -> MoEScheduler:
    scheduler = MoEScheduler.__new__(MoEScheduler)
    scheduler.tp_size = tp_size
    scheduler.is_entry_rank = tensor_parallel_rank == 0
    scheduler.scheduler_thread_id = scheduler_thread_id
    scheduler.running = True
    scheduler.inbox = Queue()
    return scheduler


@pytest.mark.parametrize("tensor_parallel_rank", [0, 1, 3])
def test_tp_stop_defers_local_cleanup_until_the_broadcast(
    tensor_parallel_rank: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def premature_cleanup(stopped_scheduler: OmniScheduler) -> None:
        raise AssertionError(
            "Stopped one tensor parallel rank before the control broadcast"
        )

    monkeypatch.setattr(OmniScheduler, "stop", premature_cleanup)
    scheduler = make_scheduler(4, tensor_parallel_rank, 123)
    scheduler.stop()
    assert scheduler.running
    if tensor_parallel_rank == 0:
        message = scheduler.inbox.get_nowait()
        assert isinstance(message, IncomingMessage) and message.type == "stop"
    else:
        assert scheduler.inbox.empty()


@pytest.mark.parametrize("tp_size,scheduler_thread_id", [(1, 123), (2, None)])
def test_single_rank_and_unstarted_workers_use_normal_cleanup(
    tp_size: int, scheduler_thread_id: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleaned_schedulers: list[OmniScheduler] = []

    def cleanup(stopped_scheduler: OmniScheduler) -> None:
        cleaned_schedulers.append(stopped_scheduler)

    monkeypatch.setattr(OmniScheduler, "stop", cleanup)
    scheduler = make_scheduler(tp_size, 0, scheduler_thread_id)
    scheduler.stop()
    assert cleaned_schedulers == [scheduler]


@pytest.mark.parametrize(
    "variant,engine_request_slots,codec_stream_slots",
    [("dp4", 16, 16), ("dp3_split", 43, 128)],
)
def test_replica_examples_keep_shared_codec_capacity(
    variant: str, engine_request_slots: int, codec_stream_slots: int
) -> None:
    example_path = (
        Path(__file__).parents[3] / "examples/configs" / f"moss_tts_moe_{variant}.yaml"
    )
    pipeline_config = ConfigManager.from_file(str(example_path)).config
    assert (
        pipeline_config.stage_named("tts_engine").engine.max_running_requests
        == engine_request_slots
    )
    assert (
        pipeline_config.stage_named("vocoder").factory.stream_slots
        == codec_stream_slots
    )
    assert not pipeline_config.use_gpu_codes_handoff()
    assert pipeline_config.stage_named("tts_engine").tp_size == 1
