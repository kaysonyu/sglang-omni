# SPDX-License-Identifier: Apache-2.0
"""Packed prefill, frame sampling and streaming handoff for MoE."""

from __future__ import annotations

from dataclasses import replace

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from transformers import PretrainedConfig

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.moss_tts.model_runner import MossTTSModelRunner
from sglang_omni.models.moss_tts.sampling_kernels import (
    MAX_FUSED_SAMPLE_VOCAB,
    sample_seeded_fused,
)
from sglang_omni.models.moss_tts_moe.request_builders import MoERequestData
from sglang_omni.models.moss_tts_moe.sglang_model import MoEBatchInputs
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)

PRISM_STOP_THRESHOLD = 0.1


def prism_request_inputs(
    data: MoERequestData, config: PretrainedConfig, *, prefill: bool
) -> dict[str, torch.Tensor]:
    """Rebuild chronological successor edges when a request is re-prefilled."""
    if not data.output_codes:
        return data.prompt
    else:
        pass
    codes = torch.stack(data.output_codes if prefill else data.output_codes[-1:]).cpu()
    count = len(codes)
    generated = {
        "input_ids": torch.cat(
            (torch.full((count, 1), config.text_pad_idx), codes), dim=1
        ),
        "item_kind": torch.ones(count, dtype=torch.long),
        "audio_role": torch.full((count,), 2, dtype=torch.long),
        "target_history_retention_mask": torch.zeros(
            (count, config.n_vq), dtype=torch.bool
        ),
        "successor_audio_mask": torch.ones(count, dtype=torch.bool),
        "successor_audio_codes": torch.zeros_like(codes),
    }
    generated["target_history_retention_mask"][
        :, [c - 1 for c in config.prism_input_rvq_channels]
    ] = True
    generated["successor_audio_mask"][-1] = False
    generated["successor_audio_codes"][:-1] = codes[1:]
    if not prefill:
        return {name: value[-1:] for name, value in generated.items()}
    else:
        pass
    prompt = {name: data.prompt[name].clone() for name in generated}
    prompt["successor_audio_mask"][-1] = True
    prompt["successor_audio_codes"][-1] = codes[0]
    return {name: torch.cat((prompt[name], value)) for name, value in generated.items()}


class MossTTSMoEModelRunner(ModelRunner):
    previous_frames: tuple[list[torch.Tensor | None], torch.Tensor] | None = None

    def prepare(self, requests: list[SchedulerRequest], *, prefill: bool) -> None:
        previous_frames, self.previous_frames = self.previous_frames, None
        request_states = [request.data for request in requests]
        device = self.model.device
        params = [data.state.generation_kwargs for data in request_states]
        decode = self.model.decode_inputs
        batch_size = len(request_states)
        if prefill:
            if decode is not None:
                decode.previous_upload = None
            else:
                pass
            for data in request_states:
                data.sampling_steps = len(data.output_codes)
                data.next_codes_device = None
        else:
            pass
        if not prefill and decode is not None:
            pending = [
                data.sampling_steps > len(data.output_codes) for data in request_states
            ]
            if (
                previous_frames is not None
                and all(pending)
                and len(previous_frames[0]) == batch_size
                and all(
                    data.next_codes_device is view and view is not None
                    for data, view in zip(request_states, previous_frames[0])
                )
            ):
                decode.rows[:batch_size, 1:].copy_(previous_frames[1])
            elif any(pending) or any(
                data.output_codes[-1].is_cuda for data in request_states
            ):
                codes = []
                for data, has_pending_frame in zip(request_states, pending):
                    if has_pending_frame:
                        assert data.next_codes_device is not None
                        codes.append(data.next_codes_device)
                    else:
                        codes.append(data.output_codes[-1].to(device))
                decode.rows[:batch_size, 1:].copy_(torch.stack(codes))
            else:
                decode.rows_cpu[:batch_size, 1:].copy_(
                    torch.stack([data.output_codes[-1] for data in request_states])
                )
                decode.rows.copy_(
                    torch.empty_like(
                        decode.rows_cpu, pin_memory=device.type == "cuda"
                    ).copy_(decode.rows_cpu),
                    non_blocking=True,
                )
            penalties = [p["audio_repetition_penalty"] for p in params]
            values = (
                [p["audio_temperature"] for p in params],
                [p["audio_top_p"] for p in params],
                penalties,
                [p["audio_top_k"] for p in params],
                [data.sampling_seed for data in request_states],
            )
            counts = [
                max(data.sampling_steps, len(data.output_codes))
                for data in request_states
            ]
            previous = decode.previous_upload
            consecutive_upload = (
                previous is not None
                and len(previous[0]) == batch_size
                and all(a is b for a, b in zip(request_states, previous[0]))
                and previous[1] == values
                and all(
                    current == last + 1 for current, last in zip(counts, previous[2])
                )
            )
            if consecutive_upload:
                decode.positions[:batch_size].add_(self.model.n_vq)
                decode.ints_cpu[2, :batch_size].add_(self.model.n_vq)
            else:
                for field, items in zip(
                    (*decode.floats_cpu.unbind(), *decode.ints_cpu.unbind()),
                    (*values, [n * self.model.n_vq for n in counts]),
                ):
                    field[:batch_size] = torch.tensor(items, dtype=field.dtype)
                source = (
                    decode.host_sampling.pin_memory()
                    if decode.sampling_buffer.is_cuda
                    else decode.host_sampling
                )
                decode.sampling_buffer.copy_(source, non_blocking=True)
            decode.previous_upload = (request_states, values, counts)
            if any(p != 1.0 for p in penalties) and not (
                consecutive_upload
                and getattr(self.model, "fused_decode_history", False)
            ):
                history = torch.zeros(
                    (batch_size, self.model.n_vq, self.model.config.speech_vocab_size),
                    dtype=torch.bool,
                    device=device,
                )
                for row, data in enumerate(request_states):
                    if data.output_codes:
                        history[row].scatter_(
                            1, torch.stack(data.output_codes).T.to(device), True
                        )
                    else:
                        pass
                decode.history[:batch_size].copy_(history)
                for row, (data, has_pending_frame) in enumerate(
                    zip(request_states, pending)
                ):
                    if has_pending_frame:
                        decode.history[row].scatter_(
                            1, data.next_codes_device[:, None], True
                        )
                    else:
                        pass
            else:
                pass
            return
        else:
            pass

        pieces = [
            prism_request_inputs(data, self.model.config, prefill=prefill)
            for data in request_states
        ]
        indices = []
        offset = 0
        for piece, data in zip(pieces, request_states):
            length = len(piece["input_ids"])
            if prefill:
                assert data.req.prefix_len == 0
                assert data.req.extend_len == length
            else:
                pass
            offset += length
            indices.append(offset - 1)
        temperatures = torch.tensor(
            [p["audio_temperature"] for p in params], device=device
        )
        top_p = torch.tensor([p["audio_top_p"] for p in params], device=device)
        top_k = torch.tensor([p["audio_top_k"] for p in params], device=device)
        seeds = torch.tensor(
            [data.sampling_seed for data in request_states], device=device
        )
        positions = torch.tensor(
            [len(data.output_codes) * self.model.n_vq for data in request_states],
            device=device,
        )
        sample_tokens = (
            sample_seeded_fused
            if device.type == "cuda"
            and self.model.config.speech_vocab_size <= MAX_FUSED_SAMPLE_VOCAB
            else MossTTSModelRunner.sample_tokens
        )

        def sample(logits: torch.Tensor, channel: int) -> torch.Tensor:
            for row, data in enumerate(request_states):
                penalty = params[row]["audio_repetition_penalty"]
                if penalty != 1.0 and data.output_codes:
                    history = torch.stack(data.output_codes)[:, channel].to(device)
                    scores = logits[row, history]
                    logits[row, history] = torch.where(
                        scores < 0, scores * penalty, scores / penalty
                    )
                else:
                    pass
            return sample_tokens(
                logits,
                temperature=temperatures,
                top_p=top_p,
                top_k=top_k,
                seeds=seeds,
                positions=positions + channel,
            )

        packed = {
            name: torch.cat([piece[name] for piece in pieces]).to(device)
            for name in (
                "input_ids",
                "item_kind",
                "audio_role",
                "target_history_retention_mask",
                "successor_audio_mask",
                "successor_audio_codes",
            )
        }
        self.model.batch_inputs = MoEBatchInputs(
            rows=packed["input_ids"],
            item_kind=packed["item_kind"],
            audio_role=packed["audio_role"],
            retention=packed["target_history_retention_mask"],
            successor_mask=packed["successor_audio_mask"],
            successor_codes=packed["successor_audio_codes"],
            sample_indices=torch.tensor(indices, device=device),
            sample=sample,
        )

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        self.prepare(requests, prefill=True)

    def before_decode(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        self.prepare(requests, prefill=False)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        result.next_token_ids = self.frame_token_ids(result)
        self.stage_token_ids(result, result.next_token_ids)
        for request in requests:
            data = request.data
            data.sampling_steps = max(data.sampling_steps, len(data.output_codes)) + 1
        self.model.batch_inputs = None

    post_prefill = post_decode

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        codes = result.logits_output.customized_info["audio_codes"][
            : len(scheduler_output.requests)
        ].cpu()
        for request, frame_codes in zip(scheduler_output.requests, codes.unbind(0)):
            data = request.data
            if data.req is not None and (data.req.finished() or data.req.is_retracted):
                continue
            elif (
                outputs[request.request_id].data != self.model.config.audio_end_token_id
            ):
                data.output_codes.append(frame_codes)
            else:
                pass

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        return self.model.decode_inputs is not None and super().lookahead_eligible(
            batch
        )

    def frame_token_ids(self, result: GenerationBatchResult) -> torch.Tensor:
        cfg = self.model.config
        return torch.where(
            result.logits_output.next_token_logits.float().softmax(dim=-1)[:, 1]
            > PRISM_STOP_THRESHOLD,
            cfg.audio_end_token_id,
            cfg.audio_assistant_gen_slot_token_id,
        )

    def post_decode_launch(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        result.next_token_ids = self.frame_token_ids(result)
        count = len(requests)
        codes = result.logits_output.customized_info["audio_codes"][:count]
        snapshot = torch.cat((result.next_token_ids[:count, None], codes), dim=1)
        host = self.next_host_staging(snapshot.shape, snapshot.dtype)
        host[:count].copy_(snapshot, non_blocking=True)
        for request, frame_codes in zip(requests, snapshot[:, 1:].unbind(0)):
            data = request.data
            data.next_codes_device = frame_codes
            data.sampling_steps = max(data.sampling_steps, len(data.output_codes)) + 1
        self.model.batch_inputs = None
        return host[:count]

    def post_decode_resolve(
        self,
        launch_buf: torch.Tensor,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        result.next_token_ids = launch_buf[:, 0]
        self.stage_token_ids(result, result.next_token_ids)
        result.logits_output = replace(
            result.logits_output,
            customized_info={
                **result.logits_output.customized_info,
                "audio_codes": launch_buf[:, 1:].clone(),
            },
        )
