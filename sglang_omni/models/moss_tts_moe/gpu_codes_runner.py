# SPDX-License-Identifier: Apache-2.0
"""Publish MOSS-TTS MoE frames without returning generated codes through the host."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_exec

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.moss_tts_moe.decode_bookkeeping import (
    compile_decode_rows_launch,
    prepare_moe_decode,
)
from sglang_omni.models.moss_tts_moe.gpu_codes_buffer import (
    BATCH_VERSION,
    CodesBatch,
    CodesProducer,
    CodeWrite,
)
from sglang_omni.models.moss_tts_moe.model_runner import MossTTSMoEModelRunner
from sglang_omni.models.moss_tts_moe.request_builders import (
    MoERequestData,
    MoEStreamOutputBuilder,
    moe_stream_batch_frames,
)
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import (
    ModelRunnerOutput,
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)

logger = logging.getLogger(__name__)


class GpuCodesRunner(MossTTSMoEModelRunner):
    def __init__(
        self,
        model_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        root: Path,
    ) -> None:
        super().__init__(model_worker, output_processor)
        count = model_worker.model_runner.max_running_requests
        self.producer = CodesProducer(root, count, self.model.n_vq, self.model.device)
        self.host_staging_buffers = [
            torch.empty(count, dtype=torch.long, pin_memory=True) for _ in range(2)
        ]
        self.token_id_host_bufs = [
            torch.empty(count, dtype=torch.long, pin_memory=True) for _ in range(2)
        ]
        logger.info(
            f"MOSS-TTS MoE GPU codes buffer: slots={self.producer.slot_count}, "
            f"channels={self.producer.channels}, root={root}"
        )

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        for request in requests:
            data = request.data
            if data.stream_metadata is not None and not data.gpu_codes_attempted:
                data.gpu_codes_lease = self.producer.acquire(request.request_id)
                data.gpu_codes_attempted = True
            else:
                pass
        super().before_prefill(forward_batch, schedule_batch, requests)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        if not any(request.data.gpu_codes_lease is not None for request in requests):
            super().post_decode(result, forward_batch, schedule_batch, requests)
        else:
            self.stage_frames(result, requests)
            self.stage_token_ids(result, result.next_token_ids)

    post_prefill = post_decode

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        receipt = result.logits_output.customized_info.get("gpu_codes_batch")
        if receipt is None:
            return super().post_process_outputs(result, scheduler_output, outputs)
        else:
            assert isinstance(receipt, CodesBatch)
        cpu_codes = None
        if any(view is None for view in receipt.frames):
            cpu_codes = result.logits_output.customized_info["audio_codes"][
                : len(receipt.frames)
            ].cpu()
        else:
            pass
        for index, (request, view) in enumerate(
            zip(scheduler_output.requests, receipt.frames)
        ):
            data = request.data
            if data.req.finished() or data.req.is_retracted:
                continue
            elif (
                outputs[request.request_id].data == self.model.config.audio_end_token_id
            ):
                continue
            elif view is None:
                assert cpu_codes is not None
                data.output_codes.append(cpu_codes[index])
            else:
                data.output_codes.append(view)
                data.gpu_codes_lease.committed_event = receipt.event_index

    def stage_frames(
        self, result: GenerationBatchResult, requests: list[SchedulerRequest]
    ) -> None:
        result.next_token_ids = self.frame_token_ids(result)
        codes = result.logits_output.customized_info["audio_codes"][: len(requests)]
        receipt = self.producer.write(
            codes,
            [
                CodeWrite(
                    lease=request.data.gpu_codes_lease,
                    position=max(
                        request.data.sampling_steps, len(request.data.output_codes)
                    ),
                )
                for request in requests
            ],
        )
        result.logits_output = replace(
            result.logits_output,
            customized_info={
                **result.logits_output.customized_info,
                "gpu_codes_batch": receipt,
            },
        )
        for request, view in zip(requests, receipt.frames):
            data = request.data
            data.next_codes_device = view
            data.sampling_steps = max(data.sampling_steps, len(data.output_codes)) + 1
        self.previous_frames = (receipt.frames, codes)
        self.model.batch_inputs = None

    def post_decode_launch(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        if not any(request.data.gpu_codes_lease is not None for request in requests):
            return super().post_decode_launch(result, forward_batch, requests)
        else:
            pass
        self.stage_frames(result, requests)
        if all(request.data.gpu_codes_lease is not None for request in requests):
            snapshot = result.next_token_ids
        else:
            # note (Zhang Yiyang): Mixed batches retain the CPU path for non-streaming or capacity-fallback rows.
            codes = result.logits_output.customized_info["audio_codes"][: len(requests)]
            snapshot = torch.cat((result.next_token_ids[:, None], codes), dim=1)
            for request, frame in zip(requests, snapshot[:, 1:].unbind(0)):
                if request.data.gpu_codes_lease is None:
                    request.data.next_codes_device = frame
                else:
                    pass
        host = self.next_host_staging(snapshot.shape, torch.long)[: len(requests)]
        host.copy_(snapshot, non_blocking=True)
        return host

    def post_decode_resolve(
        self,
        launch_buf: torch.Tensor | object,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        if not isinstance(launch_buf, torch.Tensor) or launch_buf.ndim == 2:
            super().post_decode_resolve(
                launch_buf, result, forward_batch, schedule_batch, requests
            )
        else:
            result.next_token_ids = launch_buf
            self.stage_token_ids(result, launch_buf)


class GpuCodesOutputBuilder(MoEStreamOutputBuilder):
    def __init__(self, producer: CodesProducer) -> None:
        self.producer = producer

    def __call__(
        self, request_id: str, data: MoERequestData, output: RequestOutput
    ) -> list[OutgoingMessage]:
        lease = data.gpu_codes_lease
        if lease is None:
            return super().__call__(request_id, data, output)
        elif lease.closed or output.data in data.req.sampling_params.stop_token_ids:
            return []
        else:
            pass
        messages: list[OutgoingMessage] = []
        if not lease.control_sent:
            prefix = data.audio_prefix_codes
            rows = torch.zeros(
                (
                    1 + (len(prefix) if prefix is not None else 0),
                    self.producer.channels + 1,
                ),
                dtype=torch.long,
            )
            rows[0, :2] = torch.tensor([lease.slot, lease.generation])
            if prefix is not None:
                rows[1:, 1:].copy_(prefix)
            else:
                pass
            messages.append(
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    target="vocoder",
                    data=rows,
                    metadata={**data.stream_metadata, "gpu_codes_control": True},
                )
            )
            lease.control_sent = True
            self.producer.control[-1, 7] += 1
        else:
            pass
        frames = moe_stream_batch_frames(
            data.stream_metadata, data.stream_first_batch_sent, lease.published_frames
        )
        if len(data.output_codes) - lease.published_frames >= frames:
            self.flush(request_id, data)
        else:
            pass
        return messages

    def flush(self, request_id: str, data: MoERequestData) -> list[OutgoingMessage]:
        if data.gpu_codes_lease is None:
            return super().flush(request_id, data)
        else:
            self.producer.publish(data.gpu_codes_lease, len(data.output_codes))
            data.stream_first_batch_sent = True
            return []


class MoEScheduler(OmniScheduler[MoERequestData]):
    reuse_decode_snapshot = True
    fused_row_updates = False

    def stop(self) -> None:
        """Let the leader stop every TP loop through the same control broadcast."""
        if self.tp_size > 1 and self.scheduler_thread_id is not None:
            if self.is_entry_rank:
                self.inbox.put(IncomingMessage(request_id="", type="stop"))
            else:
                pass
            return
        else:
            super().stop()

    def emit_stream_output(
        self,
        sched_output: SchedulerOutput,
        mr_output: ModelRunnerOutput,
        skip_rids: Iterable[str] = (),
    ) -> None:
        builder = self.stream_output_builder
        if not isinstance(builder, GpuCodesOutputBuilder):
            super().emit_stream_output(sched_output, mr_output, skip_rids)
        else:
            # note (Zhang Yiyang): The vocoder must observe a whole AR batch, not a partially published prefix.
            builder.producer.control[-1, BATCH_VERSION] += 1
            try:
                super().emit_stream_output(sched_output, mr_output, skip_rids)
            finally:
                builder.producer.control[-1, BATCH_VERSION] += 1

    def setup_decode_row_updates(self) -> None:
        self.fused_row_updates = (
            torch.device(self.device).type == "cuda"
            and self.spec_algorithm.is_none()
            and not self.model_config.is_encoder_decoder
            and self.attn_cp_size == 1
            and self.hisparse_coordinator is None
            and not get_exec().mamba.enable_mamba_extra_buffer
            and self.tree_cache.page_size
            == self.token_to_kv_pool_allocator.page_size
            == 1
            and type(self.req_to_token_pool).write is ReqToTokenPool.write
        )
        if self.fused_row_updates:
            self.decode_rows_launch = compile_decode_rows_launch(
                self.req_to_token_pool.req_to_token
            )
            logger.info(
                "MOSS-TTS MoE fused decode row updates enabled; compiled launch=%s",
                self.decode_rows_launch is not None,
            )
        else:
            pass

    def update_running_batch(self, batch: ScheduleBatch) -> ScheduleBatch | None:
        if not self.fused_row_updates:
            return super().update_running_batch(batch)
        else:
            pass
        batch.prepare_for_decode = partial(
            prepare_moe_decode, batch, self.decode_rows_launch
        )
        try:
            return super().update_running_batch(batch)
        finally:
            del batch.prepare_for_decode
