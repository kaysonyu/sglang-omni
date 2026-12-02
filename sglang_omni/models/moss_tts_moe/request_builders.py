# SPDX-License-Identifier: Apache-2.0
"""Typed prompt and scheduler request adapters for MOSS-TTS MoE."""

from __future__ import annotations

import base64
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.runtime_context import get_serving
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import ProcessorMixin

from sglang_omni.models.moss_tts.reference_encoder import MossReferenceEncoder
from sglang_omni.models.moss_tts.request_builders import (
    derive_moss_tts_sampling_seed,
    new_moss_tts_sampling_seed,
    resolve_moss_reference,
)
from sglang_omni.models.moss_tts_local.payload_types import MossTTSLocalState
from sglang_omni.models.moss_tts_local.request_builders import (
    build_generation_kwargs,
    build_moss_tts_local_stream_metadata,
)
from sglang_omni.models.moss_tts_moe.gpu_codes_buffer import (
    MOSS_TTS_MOE_MAX_STREAMING_FRAMES,
    BufferLease,
)
from sglang_omni.models.moss_tts_moe.prompt import build_moss_tts_moe_prompt
from sglang_omni.models.moss_tts_moe.rollout_trace import build_prism_rollout_trace
from sglang_omni.models.moss_tts_moe.sglang_model import MossTTSMoESGLangModel
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.streaming_vocoder import INITIAL_CODEC_CHUNK_FRAMES_PARAM
from sglang_omni.scheduling.types import ARRequestData, RequestOutput


@dataclass
class MoERequestData(ARRequestData):
    enforce_request_limits: bool = True
    req: Req | None = None
    synced: bool = False
    generation_steps: int = 0
    sampling_steps: int = 0
    next_codes_device: torch.Tensor | None = None
    stage_payload: StagePayload | None = None
    state: MossTTSLocalState = field(default_factory=MossTTSLocalState)
    prompt: dict[str, torch.Tensor] = field(default_factory=dict)
    output_codes: list[torch.Tensor] = field(default_factory=list)
    audio_prefix_codes: torch.Tensor | None = None
    sampling_seed: int = field(default_factory=new_moss_tts_sampling_seed)
    stop_sampling: bool = False
    engine_start_s: float = 0.0
    stream_metadata: dict[str, int | float | str | bool] | None = None
    stream_pending_codes: list[torch.Tensor] = field(default_factory=list)
    stream_first_batch_sent: bool = False
    gpu_codes_lease: BufferLease | None = None
    gpu_codes_attempted: bool = False
    code_logprobs: list[torch.Tensor] = field(default_factory=list)
    stop_probabilities: list[torch.Tensor] = field(default_factory=list)
    stop_actions: list[torch.Tensor] = field(default_factory=list)
    stop_logprobs: list[torch.Tensor] = field(default_factory=list)
    routed_experts: list[torch.Tensor] = field(default_factory=list)
    moe_layers: tuple[int, ...] = ()
    admission_weight_version: str | None = None
    model_identity: dict[str, str | int | bool] | None = None


def moe_stream_batch_frames(
    stream_metadata: Mapping[str, int | float | str | bool],
    stream_first_batch_sent: bool,
    published_frames: int,
) -> int:
    initial_frames = int(stream_metadata.get(INITIAL_CODEC_CHUNK_FRAMES_PARAM, 4))
    steady_frames = int(stream_metadata.get("stream_chunk_frames", 25))
    if initial_frames <= 0:
        return steady_frames
    elif not stream_first_batch_sent:
        return initial_frames
    elif published_frames == initial_frames:
        return int(stream_metadata.get("refill_chunk_frames", 10))
    elif "refill_chunk_count" in stream_metadata:
        refill_frames = int(stream_metadata.get("refill_chunk_frames", 10))
        refill_count = int(stream_metadata["refill_chunk_count"])
        return (
            refill_frames
            if refill_count > 1
            and published_frames < initial_frames + refill_count * refill_frames
            else steady_frames
        )
    else:
        return steady_frames


class MoEStreamOutputBuilder:
    def __call__(
        self, request_id: str, data: MoERequestData, output: RequestOutput
    ) -> list[OutgoingMessage]:
        if (
            data.stream_metadata is None
            or output.data in data.req.sampling_params.stop_token_ids
        ):
            return []
        else:
            pass
        data.stream_pending_codes.append(data.output_codes[-1])
        batch_frames = moe_stream_batch_frames(
            data.stream_metadata,
            data.stream_first_batch_sent,
            len(data.output_codes) - len(data.stream_pending_codes),
        )
        if len(data.stream_pending_codes) < batch_frames:
            return []
        else:
            pass
        return self.flush(request_id, data)

    def flush(self, request_id: str, data: MoERequestData) -> list[OutgoingMessage]:
        if not data.stream_pending_codes:
            return []
        else:
            pass
        codes = torch.stack(data.stream_pending_codes)
        if not data.stream_first_batch_sent and data.audio_prefix_codes is not None:
            codes = torch.cat((data.audio_prefix_codes, codes))
        else:
            pass
        rows = torch.cat(
            (data.prompt["input_ids"].new_zeros((len(codes), 1)), codes), dim=1
        )
        data.stream_pending_codes.clear()
        data.stream_first_batch_sent = True
        return [
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                target="vocoder",
                data=rows,
                metadata=data.stream_metadata,
            )
        ]


def resolve_prism_audio(
    reference: str | Mapping[str, object], processor: ProcessorMixin
) -> str | torch.Tensor:
    if isinstance(reference, str) and reference.strip():
        return reference
    elif not isinstance(reference, Mapping):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio must be a path or reference descriptor"
        )
    else:
        pass
    codes_b64 = reference.get("vq_codes_b64")
    if isinstance(codes_b64, str) and codes_b64:
        shape = reference.get("vq_codes_shape")
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or any(type(dim) is not int or dim < 1 for dim in shape)
        ):
            raise ValueError("Invalid MOSS-TTS MoE input: vq_codes_b64 requires [frames, n_vq] vq_codes_shape")
        raw = base64.b64decode(codes_b64, validate=True)
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.int16).to(torch.long).reshape(int(shape[0]), int(shape[1]))
        try:
            return processor._validate_input_audio_codes(tensor)  # noqa: leading-underscore - checkpoint processor API
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid MOSS-TTS MoE input: {exc}") from exc
    codes = reference.get("vq_codes")
    if codes is not None:
        try:
            return processor._validate_input_audio_codes(
                torch.as_tensor(codes)
            )  # noqa: leading-underscore - checkpoint processor API
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid MOSS-TTS MoE input: {exc}") from exc
    else:
        pass
    audio, _ = resolve_moss_reference([dict(reference)], {})
    if not isinstance(audio, str) or not audio.strip():
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio reference must contain audio or vq_codes"
        )
    else:
        return audio


class PrefillNoticeCallback(Protocol):
    def __call__(self, request_id: str) -> None: ...


def preprocess_prism_payload(
    payload: StagePayload,
    *,
    processor: ProcessorMixin,
    reference_encoder: MossReferenceEncoder | None,
    notify_prefill_intent: PrefillNoticeCallback | None = None,
) -> StagePayload:
    params = payload.request.params or {}
    tts_params = (payload.request.metadata or {}).get("tts_params") or {}
    generation = build_generation_kwargs(params, tts_params=tts_params)
    stop_sampling = params.get("stop_sampling", tts_params.get("stop_sampling", False))
    if type(stop_sampling) is not bool:
        raise ValueError("Invalid MOSS-TTS MoE input: stop_sampling must be a boolean")
    generation["stop_sampling"] = stop_sampling
    if generation.get("seed") is None:
        generation["seed"] = new_moss_tts_sampling_seed()
    else:
        pass
    for name in ("audio_temperature", "audio_top_p", "audio_repetition_penalty"):
        if not math.isfinite(generation[name]):
            raise ValueError(f"Invalid MOSS-TTS MoE input: {name} must be finite")
        else:
            pass
    for name in ("text_temperature", "text_top_p", "text_top_k"):
        generation.pop(name)
    for source in (params, tts_params):
        if any(
            source.get(name) is not None
            for name in (
                "text_temperature",
                "text_top_p",
                "text_top_k",
                "execution_rvq_channels",
                "returned_rvq_channels",
                "loop_block_prefix_counts",
            )
        ):
            raise ValueError(
                "Invalid MOSS-TTS MoE input: only audio sampling and full RVQ execution are supported"
            )
        else:
            pass
        if any(
            source.get(name) is not None
            for name in (
                "task_type",
                "language",
                "instructions",
                "instruct",
                "token_count",
                "duration_tokens",
                "tokens",
            )
        ):
            raise ValueError(
                "Invalid MOSS-TTS MoE input: use modality, reference_attributes, global_instruction and global_tokens"
            )
        else:
            pass
    inputs = payload.request.inputs
    if isinstance(inputs, dict):
        script = inputs.get("script", inputs.get("text", inputs.get("input")))
        references = inputs.get("references", {})
    else:
        script, references = inputs, {}
    options = {
        name: (
            inputs.get(name, tts_params.get(name, params.get(name)))
            if isinstance(inputs, dict)
            else tts_params.get(name, params.get(name))
        )
        for name in (
            "modality",
            "reference_attributes",
            "global_instruction",
            "global_tokens",
        )
    }
    if isinstance(references, list):
        references = {
            f"audio{index}": value for index, value in enumerate(references, 1)
        }
        if references and options["reference_attributes"] is None:
            options["reference_attributes"] = {
                name: "audio1" for name in ("timbre", "accent", "prosody", "emotion")
            }
        else:
            pass
    elif not isinstance(references, dict):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: references must be named audio slots"
        )
    else:
        pass
    if not references and tts_params.get("ref_audio") is not None:
        references = {"audio1": {"audio": tts_params["ref_audio"]}}
        if options["reference_attributes"] is None:
            options["reference_attributes"] = {
                name: "audio1" for name in ("timbre", "accent", "prosody", "emotion")
            }
        else:
            pass
    else:
        pass
    request = {
        "script": script,
        "references": {
            name: resolve_prism_audio(reference, processor)
            for name, reference in references.items()
        },
        **{name: value for name, value in options.items() if value is not None},
    }
    try:
        message = processor.build_user_message(request=request)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Invalid MOSS-TTS MoE input: {exc}") from exc
    message["audio_codes_list"] = [
        reference_encoder.encode(audio) if isinstance(audio, str) else audio
        for audio in message["audio_codes_list"]
    ]
    prefix_descriptor = tts_params.get("audio_prefix", params.get("audio_prefix"))
    if prefix_descriptor is not None:
        audio_prefix_codes = resolve_prism_audio(prefix_descriptor, processor)
        if isinstance(audio_prefix_codes, str):
            audio_prefix_codes = reference_encoder.encode(audio_prefix_codes)
        else:
            pass
    else:
        audio_prefix_codes = None
    prefix_frames = len(audio_prefix_codes) if audio_prefix_codes is not None else 0
    if (
        params.get("stream")
        and prefix_frames + generation["max_new_tokens"]
        > MOSS_TTS_MOE_MAX_STREAMING_FRAMES
    ):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio prefix and max_new_tokens exceed "
            f"the streaming budget of {MOSS_TTS_MOE_MAX_STREAMING_FRAMES} audio frames"
        )
    else:
        pass
    if notify_prefill_intent is not None:
        notify_prefill_intent(payload.request_id)
    else:
        pass
    prompt = build_moss_tts_moe_prompt(processor, message, audio_prefix_codes)
    state = MossTTSLocalState(
        text=(
            script
            if isinstance(script, str)
            else "".join(segment["text"] for segment in script)
        ),
        generation_kwargs=generation,
        audio_prefix_frames=prefix_frames,
        return_logprob=bool(params.get("return_logprob", False)),
        return_omni_rollout=bool(params.get("return_omni_rollout", False)),
    )
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data={
            **state.to_dict(),
            "prism_inputs": prompt,
            "audio_prefix_codes": audio_prefix_codes,
        },
    )


def build_prism_request(
    payload: StagePayload,
    *,
    model: MossTTSMoESGLangModel,
    initial_chunk_frames: int = 4,
    refill_chunk_frames: int | None = 10,
    refill_chunk_count: int | None = None,
    stream_chunk_frames: int = 25,
) -> MoERequestData:
    state = MossTTSLocalState.from_dict(payload.data)
    prompt = payload.data["prism_inputs"]
    model_config = model.config
    admission_weight_version = None
    if state.return_omni_rollout and not model.enable_rl:
        raise ValueError(
            "MOSS-TTS MoE RL trace requires enable_rl=true"
        )
    if model.enable_rl:
        if state.return_omni_rollout and not state.return_logprob:
            raise ValueError("MOSS-TTS MoE RL request requires return_logprob=true")
        for name, expected in (
            ("audio_top_p", 1.0),
            ("audio_top_k", -1),
            ("audio_repetition_penalty", 1.0),
        ):
            if state.generation_kwargs[name] != expected:
                raise ValueError(
                    f"MOSS-TTS MoE RL request requires {name}={expected}"
                )
        if (
            not math.isfinite(state.generation_kwargs["audio_temperature"])
            or state.generation_kwargs["audio_temperature"] <= 0
        ):
            raise ValueError(
                "MOSS-TTS MoE RL request requires a finite positive audio temperature"
            )
        version = get_serving().weight_version
        if version is None:
            raise RuntimeError("MOSS-TTS MoE rollout requires a weight version")
        admission_weight_version = str(version)
    max_new_tokens = state.generation_kwargs["max_new_tokens"]
    sampling = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        stop_token_ids=[model_config.audio_end_token_id],
    )
    sampling.normalize(None)
    sampling.verify(model_config.language_config.vocab_size)
    token_ids = prompt["input_ids"][:, 0].tolist()
    req = Req(
        rid=payload.request_id,
        origin_input_text="",
        origin_input_ids=token_ids,
        sampling_params=sampling,
        eos_token_ids={model_config.audio_end_token_id},
        vocab_size=model_config.language_config.vocab_size,
    )
    seed = state.generation_kwargs.get("seed")
    stream_metadata = build_moss_tts_local_stream_metadata(
        payload, n_vq=model_config.n_vq
    )
    if stream_metadata is not None:
        stream_metadata.setdefault(
            INITIAL_CODEC_CHUNK_FRAMES_PARAM, initial_chunk_frames
        )
        stream_metadata["stream_chunk_frames"] = stream_chunk_frames
        if refill_chunk_count is not None:
            stream_metadata["refill_chunk_count"] = refill_chunk_count
        else:
            pass
        if refill_chunk_frames is not None:
            stream_metadata["refill_chunk_frames"] = refill_chunk_frames
        else:
            pass
    else:
        pass
    if stream_metadata is not None and state.audio_prefix_frames:
        stream_metadata["audio_prefix_frames"] = state.audio_prefix_frames
    else:
        pass
    return MoERequestData(
        input_ids=torch.tensor(token_ids, dtype=torch.long),
        max_new_tokens=max_new_tokens,
        output_ids=req.output_ids,
        req=req,
        stage_payload=payload,
        state=state,
        prompt=prompt,
        audio_prefix_codes=payload.data.get("audio_prefix_codes"),
        sampling_seed=(
            derive_moss_tts_sampling_seed(seed)
            if seed is not None
            else new_moss_tts_sampling_seed()
        ),
        stop_sampling=bool(state.generation_kwargs.get("stop_sampling", False)),
        engine_start_s=time.perf_counter(),
        stream_metadata=stream_metadata,
        model_identity=model.model_identity,
        moe_layers=model.moe_layers if model.route_ids is not None else (),
        admission_weight_version=admission_weight_version,
    )


def apply_prism_result(data: MoERequestData) -> StagePayload:
    state = data.state
    if not data.output_codes and not state.return_omni_rollout:
        raise RuntimeError(
            "MOSS-TTS MoE generated no audio frames. Please retry the request."
        )
    else:
        pass
    payload = data.stage_payload
    assert payload is not None
    channels = data.prompt["input_ids"].shape[1] - 1
    codes = (
        torch.stack(data.output_codes).cpu()
        if data.output_codes
        else torch.empty((0, channels), dtype=torch.long)
    )
    if data.finish_reason:
        state.finish_reason = data.finish_reason
    if data.weight_version is not None:
        state.weight_version = str(data.weight_version)
    if state.return_omni_rollout:
        if data.admission_weight_version is None or data.weight_version is None:
            raise RuntimeError("MOSS-TTS MoE rollout is missing its weight version")
        if data.admission_weight_version != str(data.weight_version):
            raise RuntimeError("MOSS-TTS MoE rollout crossed a weight update")
        assert data.model_identity is not None
        state.omni_rollout = build_prism_rollout_trace(
            prompt=data.prompt,
            codes=codes,
            code_logprobs=(
                torch.stack(data.code_logprobs)
                if data.code_logprobs
                else torch.empty((0, channels), dtype=torch.float32)
            ),
            stop_probabilities=torch.stack(data.stop_probabilities),
            stop_actions=(
                torch.stack(data.stop_actions) if data.stop_sampling else None
            ),
            stop_logprobs=(
                torch.stack(data.stop_logprobs) if data.stop_sampling else None
            ),
            routed_experts=(
                torch.cat(data.routed_experts) if data.moe_layers else None
            ),
            moe_layers=data.moe_layers,
            finish_reason=data.finish_reason or "stop",
            request_id=payload.request_id,
            admission_weight_version=data.admission_weight_version,
            model_identity=data.model_identity,
            sampling={
                **state.generation_kwargs,
                "stop_sampling": data.stop_sampling,
                "sampling_seed": data.sampling_seed,
            },
        )
    return_audio = (payload.request.params or {}).get("return_audio", True)
    if data.gpu_codes_lease is not None or not return_audio or not len(codes):
        state.audio_codes = None
    else:
        state.audio_codes = codes
        if data.audio_prefix_codes is not None:
            state.audio_codes = torch.cat((data.audio_prefix_codes, state.audio_codes))
        else:
            pass
    state.prompt_tokens = len(data.req.origin_input_ids)
    state.completion_tokens = len(codes)
    state.engine_time_s = time.perf_counter() - data.engine_start_s
    return StagePayload(
        request_id=payload.request_id, request=payload.request, data=state.to_dict()
    )
