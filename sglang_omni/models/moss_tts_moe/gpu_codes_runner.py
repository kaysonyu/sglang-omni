# SPDX-License-Identifier: Apache-2.0
"""Publish MOSS-TTS MoE frames without returning generated codes through the host."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.model_worker import ModelWorker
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
from sglang_omni.scheduling.message import OutgoingMessage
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
        super().post_decode(result, forward_batch, schedule_batch, requests)
        if not any(request.data.gpu_codes_lease is not None for request in requests):
            return
        else:
            pass
        codes = result.logits_output.customized_info["audio_codes"][: len(requests)]
        receipt = self.producer.write(
            codes,
            [
                CodeWrite(
                    lease=request.data.gpu_codes_lease,
                    position=len(request.data.output_codes),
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
