# SPDX-License-Identifier: Apache-2.0
"""Packed prefill, frame sampling, RL trace capture and streaming handoff for MoE."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from transformers import PretrainedConfig

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.moss_tts.model_runner import MossTTSModelRunner
from sglang_omni.models.moss_tts.sampling_kernels import (
    MAX_FUSED_SAMPLE_VOCAB,
    sample_seeded_fused,
)
from sglang_omni.models.moss_tts_moe.request_builders import MoERequestData
from sglang_omni.models.moss_tts_moe.rollout_trace import PRISM_STOP_THRESHOLD
from sglang_omni.models.moss_tts_moe.sglang_model import MoEBatchInputs
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)

STOP_SAMPLING_SEED_XOR = 0x45D9F3B


def sample_moe_tokens(
    logits: torch.Tensor,
    *,
    temperature: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    logprob_output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample RVQ or stop actions with optional full-vocabulary logprobs."""
    if logits.is_cuda and logits.shape[-1] <= MAX_FUSED_SAMPLE_VOCAB:
        return sample_seeded_fused(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seeds=seeds,
            positions=positions,
            full_vocab_logprobs=logprob_output,
        )
    actions = MossTTSModelRunner.sample_tokens(
        logits,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seeds=seeds,
        positions=positions,
    )
    if logprob_output is not None:
        safe_temp = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
        lp = F.log_softmax(logits.float() / safe_temp.unsqueeze(-1), dim=-1)
        logprob_output.copy_(lp.gather(1, actions.unsqueeze(-1)).squeeze(-1))
    return actions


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


class PinnedStaging:
    """Two pinned host copies of each forward output, alternating by forward."""

    def __init__(self) -> None:
        self.slots: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] = ({}, {})
        self.slot = 0

    def copy(self, name: str, value: torch.Tensor) -> torch.Tensor:
        if not value.is_cuda:
            return value.clone()
        buffers = self.slots[self.slot]
        buffer = buffers.get(name)
        if (
            buffer is None
            or buffer.numel() < value.numel()
            or buffer.dtype != value.dtype
        ):
            buffer = torch.empty(value.numel(), dtype=value.dtype, pin_memory=True)
            buffers[name] = buffer
        host = buffer[: value.numel()].view(value.shape)
        host.copy_(value, non_blocking=True)
        return host


@dataclass(kw_only=True)
class MoEStepRecord:
    """Host copies of what one forward adds to each request of its batch."""

    codes: torch.Tensor
    code_logprobs: torch.Tensor | None
    stop_probabilities: torch.Tensor | None
    sampled_rows: list[int]
    stop_actions: torch.Tensor | None
    stop_logprobs: torch.Tensor | None
    routes: torch.Tensor | None
    route_rows: list[int]
    is_prefill: bool
    overrun_rows: set[int] = field(default_factory=set)


class MossTTSMoEModelRunner(ModelRunner):
    previous_frames: tuple[list[torch.Tensor | None], torch.Tensor] | None = None

    def __init__(
        self, tp_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.staging = PinnedStaging()

    def model_info(self) -> dict[str, object]:
        return self.model.rollout_model_info()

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
                decode.rows[:batch_size].copy_(
                    decode.rows_cpu[:batch_size],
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
                for field_tensor, items in zip(
                    (*decode.floats_cpu.unbind(), *decode.ints_cpu.unbind()),
                    (*values, [n * self.model.n_vq for n in counts]),
                ):
                    field_tensor[:batch_size] = torch.tensor(
                        items, dtype=field_tensor.dtype
                    )
                decode.sampling_buffer.copy_(decode.host_sampling, non_blocking=True)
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
                prefix_len = getattr(
                    data.req, "prefix_len", len(getattr(data.req, "prefix_indices", ()))
                )
                extend_len = getattr(data.req, "extend_len", None)
                if extend_len is None and hasattr(data.req, "extend_range"):
                    extend_len = data.req.extend_range.length
                assert prefix_len == 0
                if extend_len is not None:
                    assert extend_len == length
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
        code_logprobs = (
            torch.empty(batch_size, self.model.n_vq, device=device, dtype=torch.float32)
            if self.model.enable_rl
            else None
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
            return sample_moe_tokens(
                logits,
                temperature=temperatures,
                top_p=top_p,
                top_k=top_k,
                seeds=seeds,
                positions=positions + channel,
                logprob_output=(
                    code_logprobs[:, channel] if code_logprobs is not None else None
                ),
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
            code_logprobs=code_logprobs,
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

    def collect(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> MoEStepRecord:
        cfg = self.model.config
        device = self.model.device
        batch_size = len(requests)
        is_prefill = forward_batch is not None and forward_batch.forward_mode.is_extend()
        stop_logits = result.logits_output.next_token_logits[:batch_size].float()
        stop_probabilities = stop_logits.softmax(dim=-1)[:, 1]
        enable_rl = self.model.enable_rl
        decode = self.model.decode_inputs

        sampled_rows = [
            index
            for index, request in enumerate(requests)
            if request.data.stop_sampling
        ]
        sampled_actions = None
        sampled_logprobs = None
        if sampled_rows:
            count = len(sampled_rows)
            if not is_prefill and decode is not None and count == batch_size:
                # Zero-sync GPU path: reuse decode graph seed/position/constant buffers
                # so async decode lookahead never stalls on pageable H2D copies.
                seeds = torch.bitwise_xor(
                    decode.seeds[:batch_size],
                    STOP_SAMPLING_SEED_XOR,
                    out=decode.stop_seeds[:batch_size],
                )
                positions = torch.floor_divide(
                    decode.positions[:batch_size],
                    self.model.n_vq,
                    out=decode.stop_positions[:batch_size],
                )
                ones = decode.stop_ones[:batch_size]
                top_k = decode.stop_neg_ones[:batch_size]
                sampled_logprobs = (
                    decode.stop_logprobs[:batch_size]
                    if enable_rl and decode.stop_logprobs is not None
                    else None
                )
                sampled_actions = sample_moe_tokens(
                    stop_logits,
                    temperature=ones,
                    top_p=ones,
                    top_k=top_k,
                    seeds=seeds,
                    positions=positions,
                    logprob_output=sampled_logprobs,
                )
                stop_actions = sampled_actions
            else:
                pin = device.type == "cuda"
                seeds = torch.tensor(
                    [
                        requests[i].data.sampling_seed ^ STOP_SAMPLING_SEED_XOR
                        for i in sampled_rows
                    ],
                    dtype=torch.long,
                    pin_memory=pin,
                ).to(device, non_blocking=True)
                positions = torch.tensor(
                    [
                        max(
                            requests[i].data.sampling_steps,
                            len(requests[i].data.output_codes),
                        )
                        for i in sampled_rows
                    ],
                    dtype=torch.long,
                    pin_memory=pin,
                ).to(device, non_blocking=True)
                if count == batch_size:
                    selected_logits = stop_logits
                else:
                    idx = torch.tensor(
                        sampled_rows, dtype=torch.long, pin_memory=pin
                    ).to(device, non_blocking=True)
                    selected_logits = stop_logits.index_select(0, idx)
                if decode is not None and count <= decode.stop_ones.shape[0]:
                    ones = decode.stop_ones[:count]
                    top_k = decode.stop_neg_ones[:count]
                    sampled_logprobs = (
                        decode.stop_logprobs[:count]
                        if enable_rl and decode.stop_logprobs is not None
                        else None
                    )
                else:
                    ones = torch.ones(count, dtype=torch.float32, device=device)
                    top_k = torch.full((count,), -1, dtype=torch.long, device=device)
                    sampled_logprobs = (
                        torch.empty(count, dtype=torch.float32, device=device)
                        if enable_rl
                        else None
                    )
                sampled_actions = sample_moe_tokens(
                    selected_logits,
                    temperature=ones,
                    top_p=ones,
                    top_k=top_k,
                    seeds=seeds,
                    positions=positions,
                    logprob_output=sampled_logprobs,
                )
                if count == batch_size:
                    stop_actions = sampled_actions
                else:
                    stop_actions = (stop_probabilities > PRISM_STOP_THRESHOLD).to(
                        torch.long
                    )
                    stop_actions.index_copy_(0, idx, sampled_actions)
        else:
            stop_actions = (stop_probabilities > PRISM_STOP_THRESHOLD).to(torch.long)

        info = result.logits_output.customized_info
        codes = info["audio_codes"][:batch_size]
        code_views = list(codes.unbind(0))
        for request, frame_codes in zip(requests, code_views):
            data = request.data
            data.next_codes_device = frame_codes
            data.sampling_steps = max(data.sampling_steps, len(data.output_codes)) + 1
        self.previous_frames = (code_views, codes)

        if is_prefill:
            assert forward_batch is not None
            route_rows = list(forward_batch.extend_seq_lens_cpu)
        else:
            route_rows = [1] * batch_size
        enable_rl = self.model.enable_rl
        record = MoEStepRecord(
            codes=self.staging.copy("codes", codes),
            code_logprobs=(
                self.staging.copy("code_logprobs", info["code_logprobs"][:batch_size])
                if enable_rl
                else None
            ),
            stop_probabilities=(
                self.staging.copy("stop_probabilities", stop_probabilities)
                if enable_rl
                else None
            ),
            sampled_rows=sampled_rows,
            stop_actions=(
                self.staging.copy("stop_actions", sampled_actions)
                if enable_rl and sampled_rows and sampled_actions is not None
                else None
            ),
            stop_logprobs=(
                self.staging.copy("stop_logprobs", sampled_logprobs)
                if enable_rl and sampled_rows and sampled_logprobs is not None
                else None
            ),
            routes=(
                self.staging.copy("routes", self.model.route_ids[: sum(route_rows)])
                if self.model.route_ids is not None
                else None
            ),
            route_rows=route_rows,
            is_prefill=is_prefill,
        )
        self.staging.slot ^= 1
        result.next_token_ids = torch.where(
            stop_actions.bool(),
            cfg.audio_end_token_id,
            cfg.audio_assistant_gen_slot_token_id,
        )
        # Staged last so the token-id event that finalize waits on covers every copy above.
        self.stage_token_ids(result, result.next_token_ids)
        result.moe_step = record
        self.model.batch_inputs = None
        return record

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        self.collect(result, forward_batch, requests)

    post_prefill = post_decode

    def post_decode_launch(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> MoEStepRecord:
        return self.collect(result, forward_batch, requests)

    def post_decode_resolve(
        self,
        launch_buf: MoEStepRecord | torch.Tensor,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        if isinstance(launch_buf, MoEStepRecord):
            launch_buf.overrun_rows = {
                index
                for index, request in enumerate(requests)
                if request.data.req.finished() or self.req_is_retracted(request.data.req)
            }
            return
        result.next_token_ids = launch_buf[:, 0]
        self.stage_token_ids(result, result.next_token_ids)
        result.logits_output = replace(
            result.logits_output,
            customized_info={
                **result.logits_output.customized_info,
                "audio_codes": launch_buf[:, 1:].clone(),
            },
        )

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        record: MoEStepRecord | None = getattr(result, "moe_step", None)
        if record is None:
            codes = result.logits_output.customized_info["audio_codes"][
                : len(scheduler_output.requests)
            ].cpu()
            for request, frame_codes in zip(scheduler_output.requests, codes.unbind(0)):
                data = request.data
                if data.req is not None and (
                    data.req.finished() or data.req.is_retracted
                ):
                    continue
                elif (
                    outputs[request.request_id].data
                    != self.model.config.audio_end_token_id
                ):
                    data.output_codes.append(frame_codes)
                else:
                    pass
            return

        enable_rl = self.model.enable_rl
        codes = record.codes.clone().unbind(0)
        code_logprobs = record.code_logprobs.clone().unbind(0) if enable_rl else None
        stop_probabilities = (
            record.stop_probabilities.clone().unbind(0) if enable_rl else None
        )
        stop_actions = (
            record.stop_actions.clone().unbind(0)
            if record.stop_actions is not None
            else None
        )
        stop_logprobs = (
            record.stop_logprobs.clone().unbind(0)
            if record.stop_logprobs is not None
            else None
        )
        all_sampled = len(record.sampled_rows) == len(scheduler_output.requests)
        sampled_positions = (
            None
            if all_sampled
            else {row: position for position, row in enumerate(record.sampled_rows)}
        )
        if record.routes is not None:
            routes_cloned = record.routes.clone()
            routes = (
                routes_cloned.split(record.route_rows)
                if record.is_prefill
                else routes_cloned.unsqueeze(1).unbind(0)
            )
        else:
            routes = None
        end_token_id = self.model.config.audio_end_token_id
        for index, request in enumerate(scheduler_output.requests):
            if index in record.overrun_rows:
                continue
            data = request.data
            if routes is not None:
                if record.is_prefill:
                    data.routed_experts = [routes[index]]
                else:
                    data.routed_experts.append(routes[index])
            if enable_rl:
                assert stop_probabilities is not None
                data.stop_probabilities.append(stop_probabilities[index])
                if stop_actions is not None:
                    assert stop_logprobs is not None
                    if all_sampled:
                        data.stop_actions.append(stop_actions[index])
                        data.stop_logprobs.append(stop_logprobs[index])
                    elif sampled_positions is not None and index in sampled_positions:
                        pos = sampled_positions[index]
                        data.stop_actions.append(stop_actions[pos])
                        data.stop_logprobs.append(stop_logprobs[pos])
            if outputs[request.request_id].data != end_token_id:
                data.output_codes.append(codes[index])
                if enable_rl:
                    assert code_logprobs is not None
                    data.code_logprobs.append(code_logprobs[index])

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
