# SPDX-License-Identifier: Apache-2.0
"""Streaming vocoder scheduler for MOSS-TTS Local.

Streaming requests share the native codec state, with SDPA attention and
compact CUDA-graph replay. Non-streaming traffic uses
the batched full-sequence decode (decode_codes_batch) without session slots.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Mapping

import torch

from sglang_omni.models.moss_tts.attention import AUTO_ATTENTION_BACKEND
from sglang_omni.models.moss_tts.audio_tokenizer import (
    MossAudioTokenizerVocoder,
    MossAudioTokenizerVocoderDecoder,
)
from sglang_omni.models.moss_tts.codec_session import (
    CoalescedStepPlan,
    CodecStreamSession,
)
from sglang_omni.models.moss_tts.vocoder import decode_codes_batch
from sglang_omni.models.moss_tts_local.payload_types import MossTTSLocalState
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.pipeline_state import build_usage
from sglang_omni.scheduling.streaming_vocoder import (
    StreamingVocoderBase,
    resolve_initial_codec_chunk_frames,
)
from sglang_omni.utils.audio_payload import audio_waveform_payload

logger = logging.getLogger(__name__)

_SOURCE_HINT = "MOSS-TTS Local"


@dataclass
class LocalStreamState:
    slot: int | None = None
    pending: list[torch.Tensor] = field(default_factory=list)
    n_vq: int | None = None
    initial_chunk_frames: int = 0
    threshold: int = 0
    remaining_prefix_frames: int = 0
    generated_frames_decoded: int = 0


class MossTTSLocalStreamingVocoderScheduler(
    StreamingVocoderBase[LocalStreamState, CoalescedStepPlan]
):
    """Decode MOSS-TTS Local codec rows incrementally on the v2 codec."""

    can_batch_stream_chunks = True
    stream_chunk_batch_distinct_requests = True
    pump_on_chunk_batch = False
    refill_chunk_count: int | None = None

    def __init__(
        self,
        codec: MossAudioTokenizerVocoder,
        *,
        n_vq: int,
        sample_rate: int,
        stream_slots: int = 16,
        stream_chunk_frames: int = 25,
        attention_backend: str = AUTO_ATTENTION_BACKEND,
        initial_chunk_frames: int = 5,
        refill_chunk_frames: int | None = None,
        refill_chunk_count: int | None = None,
        coalesce_floor_frames: int = 5,
        max_step_frames: int = 100,
        max_batch_size: int = 8,
        max_batch_wait_ms: int = 2,
        vocoder_cuda_graph: bool = True,
        vocoder_cuda_graph_frames: list[int] | None = None,
        vocoder_cuda_graph_min_free_gb: float = 3.0,
        stream_output_pcm16: bool = True,
    ) -> None:
        if stream_slots < 1:
            raise ValueError(f"stream_slots must be >= 1, got {stream_slots}")
        else:
            pass
        if not 0 < stream_chunk_frames <= max_step_frames:
            raise ValueError(
                "stream_chunk_frames must be in (0, max_step_frames], got "
                f"{stream_chunk_frames} (max_step_frames={max_step_frames})"
            )
        else:
            pass
        # Always build a separate execution view: from_module returns a native
        # decoder unchanged, which would expose live streaming offsets and KV
        # to offline requests. The new wrappers still share all model weights.
        nonstream_decoder = MossAudioTokenizerVocoderDecoder(
            source_decoder=codec.decoder,
            attention_backend=attention_backend,
        )
        logger.info(
            "MOSS-TTS Local non-streaming vocoder uses configured attention "
            "backend=%s stages=%d",
            attention_backend,
            len(nonstream_decoder),
        )
        self.codec = codec
        self.nonstream_decoder = nonstream_decoder
        quantizer = getattr(codec, "quantizer", None)
        if quantizer is None or not callable(getattr(quantizer, "decode_codes", None)):
            raise RuntimeError(
                "MOSS-TTS Local audio tokenizer has no quantizer.decode_codes; "
                "the batched non-streaming decode path is unavailable"
            )
        else:
            pass
        self.quantizer_decode = quantizer.decode_codes
        self.compute_dtype = getattr(codec, "compute_dtype", None)
        # note (Zhang Yiyang): matches the codec's _restore_channels_from_codec:
        # stereo v2 decoders interleave channels into the sample axis, so the
        # interleaved layout must be restored before slicing.
        number_channels = int(getattr(codec, "number_channels", 1) or 1)
        self.interleaved_channels = (
            number_channels
            if number_channels > 1
            and bool(getattr(codec, "enable_channel_interleave", False))
            else 1
        )
        self.attention_backend = attention_backend
        self.stream_slots = int(stream_slots)
        # Coalesce up to one full set of streaming lanes per pump, not the offline batch width.
        self.stream_chunk_batch_max = self.stream_slots
        self.stream_chunk_frames = int(stream_chunk_frames)
        self.refill_chunk_frames = refill_chunk_frames
        if refill_chunk_count is not None and (
            not isinstance(refill_chunk_count, int) or refill_chunk_count < 1
        ):
            raise ValueError("refill_chunk_count must be a positive integer")
        else:
            self.refill_chunk_count = refill_chunk_count
        if (
            refill_chunk_frames is not None
            and not 0 < refill_chunk_frames <= stream_chunk_frames
        ):
            raise ValueError("refill_chunk_frames must be in (0, stream_chunk_frames]")
        else:
            pass
        self.default_initial_chunk_frames = max(
            0, min(int(initial_chunk_frames), int(stream_chunk_frames))
        )
        self.coalesce_floor_frames = max(
            0, min(int(coalesce_floor_frames), int(stream_chunk_frames))
        )
        self.max_step_frames = int(max_step_frames)
        self.n_vq = int(n_vq)
        self.session: CodecStreamSession | None = None
        self.stream_output_pcm16 = stream_output_pcm16
        self.vocoder_cuda_graph = bool(vocoder_cuda_graph)
        self.vocoder_cuda_graph_frames = (
            [int(t) for t in vocoder_cuda_graph_frames]
            if vocoder_cuda_graph_frames
            else None
        )
        self.vocoder_cuda_graph_min_free_gb = float(vocoder_cuda_graph_min_free_gb)
        if self.vocoder_cuda_graph_frames is not None:
            too_large = [
                t for t in self.vocoder_cuda_graph_frames if t > self.max_step_frames
            ]
            if too_large:
                raise ValueError(
                    f"vocoder_cuda_graph_frames exceed max_step_frames={self.max_step_frames}: "
                    f"{too_large}"
                )
            else:
                pass
        else:
            pass
        super().__init__(
            self.vocode,
            batch_compute_fn=self.vocode_batch,
            sample_rate=sample_rate,
            stream_source_hint=_SOURCE_HINT,
            max_batch_size=max_batch_size,
            max_batch_wait_ms=max_batch_wait_ms,
        )

    def on_serving_stop(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None
        else:
            pass

    def create_stream_state(self, request_id: str) -> LocalStreamState:
        del request_id
        return LocalStreamState()

    def latch_stream_contract(
        self,
        request_id: str,
        state: LocalStreamState,
        source: StagePayload | Mapping[str, object],
        *,
        origin: str,
    ) -> None:
        if origin == "payload":
            if state.threshold > 0:
                return
            else:
                pass
            params = (
                source.request.params
                if isinstance(source.request.params, dict)
                else None
            )
            self.latch_thresholds(request_id, state, params)
            state.remaining_prefix_frames = int(
                source.data.get("audio_prefix_frames", 0)
            )
            return
        else:
            pass
        metadata: Mapping[str, object] = source
        n_vq = metadata.get("n_vq")
        if n_vq is not None:
            n_vq = int(n_vq)
            if state.n_vq is not None and state.n_vq != n_vq:
                raise ValueError(
                    f"MOSS-TTS Local stream n_vq changed for {request_id!r}: "
                    f"{state.n_vq} -> {n_vq}"
                )
            else:
                pass
            state.n_vq = n_vq
        else:
            pass
        if state.threshold == 0:
            self.latch_thresholds(request_id, state, metadata)
            state.remaining_prefix_frames = int(metadata.get("audio_prefix_frames", 0))
        else:
            pass

    def validate_chunk(
        self, request_id: str, state: LocalStreamState, codes: torch.Tensor
    ) -> torch.Tensor:
        del request_id
        codes = codes.to(dtype=torch.long)
        n_vq = state.n_vq if state.n_vq is not None else self.n_vq
        if codes.ndim == 1 and int(codes.shape[0]) >= n_vq + 1:
            return codes[1 : 1 + n_vq]
        else:
            pass
        if codes.ndim == 2 and int(codes.shape[1]) >= n_vq + 1:
            return codes[:, 1 : 1 + n_vq]
        else:
            pass
        if codes.ndim not in (1, 2):
            shape_contract = "[channels] or [frames, channels]"
        else:
            shape_contract = f"at least {n_vq + 1} channels"
        raise ValueError(
            f"MOSS-TTS Local stream chunk must be {shape_contract}, "
            f"got {tuple(codes.shape)}"
        )

    def ingest(
        self, request_id: str, state: LocalStreamState, codes: torch.Tensor
    ) -> None:
        del request_id
        if codes.ndim == 1:
            state.pending.append(codes)
        elif codes.ndim == 2:
            state.pending.extend(codes.unbind(0))
        else:
            raise ValueError(
                f"MOSS-TTS Local validated stream codes must be 1-D or 2-D, "
                f"got {tuple(codes.shape)}"
            )
        self.ensure_slot(state)

    def decode_delta(
        self, request_id: str, state: LocalStreamState, *, is_final: bool
    ) -> torch.Tensor | None:
        """Stream-done drain: pending frames go through the request's session
        slot (released afterwards) or the batched non-streaming path when
        slot-starved; steady-state chunks decode through the coalesced step
        hooks instead."""
        del request_id, is_final
        audio_parts: list[torch.Tensor] = []
        decoded_frames = len(state.pending)
        if state.slot is None and state.pending:
            # note (Zhang Yiyang): slot-starved — every frame is still
            # buffered; decode batched in one full-sequence call
            # (non-streaming route).
            codes = torch.stack(state.pending, dim=1).transpose(0, 1).contiguous()
            state.pending = []
            audio_parts.append(self.decode_codes_rows([codes])[0])
        elif state.slot is not None:
            session = self.ensure_session_graphed()
            while state.pending:
                step_t = min(len(state.pending), self.max_step_frames)
                codes = torch.stack(state.pending[:step_t], dim=1)
                del state.pending[:step_t]
                audio_parts.append(session.step({state.slot: codes})[state.slot])
            session.release(state.slot)
            state.slot = None
        else:
            pass
        if not audio_parts:
            return None
        else:
            pass
        waveform = torch.cat(audio_parts, dim=-1)
        return self.trim_stream_prefix(state, waveform, decoded_frames)

    def stream_payload(
        self, request_id: str, waveform: torch.Tensor
    ) -> dict[str, bytes | list[int] | str | int]:
        del request_id
        return audio_waveform_payload(
            waveform,
            sample_rate=self.sample_rate,
            modality="audio",
            source_hint=f"{_SOURCE_HINT} streaming",
            keep_channels=True,
        )

    def fallback_full_decode(
        self, request_id: str, payload: StagePayload, state: LocalStreamState
    ) -> torch.Tensor | None:
        del request_id, state
        return self.decode_payload_codes(payload)

    def final_result_data(
        self, request_id: str, payload: StagePayload, state: LocalStreamState
    ) -> dict[str, str | int | dict[str, int | float]]:
        del request_id, state
        final_data: dict[str, str | int | dict[str, int | float]] = {
            "modality": "audio",
            "sample_rate": self.sample_rate,
        }
        usage = build_usage(MossTTSLocalState.from_dict(payload.data))
        if usage is not None:
            final_data["usage"] = usage
        else:
            pass
        return final_data

    def release_stream_resources(
        self, request_id: str, state: LocalStreamState
    ) -> None:
        del request_id
        if state.slot is not None and self.session is not None:
            self.session.release(state.slot)
        else:
            pass

    def run_non_streaming_batch(
        self, batch: list[IncomingMessage], loop: asyncio.AbstractEventLoop
    ) -> None:
        """A whole-utterance batch is followed by one ready step when a stream is due or a final is ready."""
        super().run_non_streaming_batch(batch, loop)
        # note (zhaochenyang20): The serving loop drains its inbox before a ready step, so streams waited behind every queued non-streaming request: with 16 queued, each stream's first audio followed all 16 results.
        self.ingest_queued_stream_chunks()
        if self.has_ready_work():
            self.run_ready_step()
        else:
            pass

    def has_ready_work(self) -> bool:
        return any(
            state.slot is not None
            and state.threshold > 0
            and (
                len(state.pending) >= state.threshold
                or (request_id in self.pending_done and state.pending)
            )
            for request_id, state in self.stream_state_items()
        ) or bool(self.pending_done.intersection(self.stream_payloads))

    def on_stream_done(self, request_id: str) -> None:
        # note (Zhang Yiyang): Queue final frames so completed requests can share a decode batch.
        self.pending_done.add(request_id)

    def run_ready_step(self) -> None:
        with self.state_lock:
            failed = self.pump_one_step() or []
            for request_id in self.pending_done.intersection(self.stream_payloads):
                state = self.stream_states.get(request_id)
                if state is not None and state.pending and state.slot is not None:
                    continue
                else:
                    pass
                try:
                    self.complete_stream_request(
                        request_id, self.finish_stream(request_id)
                    )
                except Exception as exc:
                    self.emit_error(request_id, exc)
                    self.abort_state(request_id)
                    failed.append(request_id)
        for request_id in failed:
            self.cleanup_aborted_request(request_id)

    def select_step_participants(self) -> list[tuple[str, LocalStreamState]]:
        """Every stream whose buffer crossed its threshold is due; due streams
        coalesce with peers above the join floor into one forward."""
        join_floor = max(
            1, min(self.coalesce_floor_frames or 5, self.stream_chunk_frames)
        )
        slotted = [
            (request_id, state)
            for request_id, state in self.stream_state_items()
            if state.slot is not None and state.threshold > 0
        ]
        due = [
            entry
            for entry in slotted
            if len(entry[1].pending) >= entry[1].threshold
            or (entry[0] in self.pending_done and entry[1].pending)
        ]
        if not due:
            return []
        else:
            pass
        regular_due = [
            entry
            for entry in due
            if entry[0] not in self.pending_done or len(entry[1].pending) >= join_floor
        ]
        floor = (
            min(min(len(state.pending) for _, state in regular_due), join_floor)
            if regular_due
            else join_floor
        )
        return [
            entry
            for entry in slotted
            if self.can_join_coalesced_step(entry[0], entry[1], floor)
        ]

    def refill_frames(self, state: LocalStreamState) -> int:
        if not state.initial_chunk_frames:
            return self.stream_chunk_frames
        else:
            pass
        return min(
            self.refill_chunk_frames
            or 2 * (state.initial_chunk_frames or self.stream_chunk_frames),
            self.stream_chunk_frames,
        )

    def build_step_plan(
        self, participants: list[tuple[str, LocalStreamState]]
    ) -> CoalescedStepPlan:
        """Bound first-packet work while batching different ready lengths."""
        frame_limit = self.stream_chunk_frames
        if any(
            not self.stream_has_emitted(request_id) for request_id, _ in participants
        ):
            frame_limit = min(
                frame_limit,
                max(
                    max(
                        state.initial_chunk_frames or self.stream_chunk_frames,
                        self.refill_frames(state),
                    )
                    for request_id, state in participants
                    if not self.stream_has_emitted(request_id)
                ),
            )
        else:
            pass
        frame_counts = [
            min(len(state.pending), state.threshold, frame_limit)
            for _, state in participants
        ]
        packed_codes = torch.stack(
            [
                frame
                for (_, state), frames in zip(participants, frame_counts)
                for frame in state.pending[:frames]
            ],
            dim=1,
        )
        slot_codes = {
            state.slot: codes
            for (_, state), codes in zip(
                participants, packed_codes.split(frame_counts, dim=1)
            )
        }
        return CoalescedStepPlan(step_t=max(frame_counts), slot_codes=slot_codes)

    def run_step(
        self,
        participants: list[tuple[str, LocalStreamState]],
        plan: CoalescedStepPlan,
    ) -> dict[str, torch.Tensor]:
        decoded = self.ensure_session().step(plan.slot_codes)
        out: dict[str, torch.Tensor] = {}
        for request_id, state in participants:
            consumed_frames = plan.slot_codes[state.slot].shape[1]
            generated_frames = max(consumed_frames - state.remaining_prefix_frames, 0)
            del state.pending[:consumed_frames]
            waveform = self.trim_stream_prefix(
                state, decoded[state.slot], consumed_frames
            )
            if waveform is None:
                continue
            else:
                pass
            self.update_stream_threshold(request_id, state, generated_frames)
            out[request_id] = waveform
        return out

    def update_stream_threshold(
        self, request_id: str, state: LocalStreamState, generated_frames: int
    ) -> None:
        """Accumulate initial playback headroom before switching to steady packets."""
        if (
            self.refill_chunk_count is not None
            and self.refill_chunk_count > 1
            and state.initial_chunk_frames
        ):
            state.generated_frames_decoded += generated_frames
            refill_frames = self.refill_frames(state)
            refill_end = (
                state.initial_chunk_frames + self.refill_chunk_count * refill_frames
            )
            state.threshold = (
                refill_frames
                if state.generated_frames_decoded < refill_end
                else self.stream_chunk_frames
            )
        else:
            state.threshold = (
                self.refill_frames(state)
                if state.initial_chunk_frames
                and not self.stream_has_emitted(request_id)
                else self.stream_chunk_frames
            )

    def trim_stream_prefix(
        self, state: LocalStreamState, waveform: torch.Tensor, decoded_frames: int
    ) -> torch.Tensor | None:
        prefix_frames = min(state.remaining_prefix_frames, decoded_frames)
        state.remaining_prefix_frames -= prefix_frames
        waveform = trim_audio_prefix(waveform, prefix_frames, decoded_frames)
        return waveform if waveform.shape[-1] else None

    def can_join_coalesced_step(
        self, request_id: str, state: LocalStreamState, floor: int
    ) -> bool:
        if request_id in self.pending_done:
            return bool(state.pending)
        else:
            pass
        if len(state.pending) >= state.threshold:
            return True
        else:
            pass
        if not self.stream_has_emitted(request_id):
            return False
        else:
            pass
        # note (Zhang Yiyang): Early coalescing must not fragment every refill into first-packet-sized chunks.
        refill_frames = min(
            state.threshold,
            self.refill_frames(state),
        )
        return len(state.pending) >= max(floor, refill_frames)

    def ensure_session(self) -> CodecStreamSession:
        if self.session is None:
            self.session = CodecStreamSession(
                self.codec,
                stream_slots=self.stream_slots,
                n_vq=self.n_vq,
                stream_output_pcm16=self.stream_output_pcm16,
                frame_sizes=self.vocoder_cuda_graph_capture_frames(),
                batch_sizes=sorted(
                    {
                        size
                        for size in [
                            1,
                            2,
                            4,
                            *range(8, self.stream_slots, 4),
                            self.stream_slots,
                        ]
                        if size <= self.stream_slots
                    }
                ),
            )
        else:
            pass
        return self.session

    def vocoder_cuda_graph_capture_frames(self) -> list[int]:
        """Step lengths T to capture. Config ``vocoder_cuda_graph_frames`` overrides the default."""
        if self.vocoder_cuda_graph_frames:
            # Validated at config (>= 1) and __init__ (<= max_step_frames); use as configured.
            return sorted(set(self.vocoder_cuda_graph_frames))
        else:
            pass
        max_frame = min(self.stream_chunk_frames, self.max_step_frames)
        initial = self.default_initial_chunk_frames or max_frame
        return sorted(
            {
                initial,
                min(self.refill_chunk_frames or 2 * initial, max_frame),
                max_frame,
            }
        )

    def codec_on_cuda(self) -> bool:
        try:
            return next(self.codec.parameters()).device.type == "cuda"
        except StopIteration:
            return False

    def ensure_session_graphed(self) -> CodecStreamSession:
        """Live session with CUDA graphs captured (at most once per session). Streaming paths
        call this instead of _ensure_session so a lazily created session (factory warmup
        skipped, e.g. non-CUDA codec) still gets its one capture attempt here, synchronously,
        fail-safe to eager on low VRAM; a low-VRAM skip is remembered (no per-step re-probe).
        """
        with self.state_lock:
            session = self.ensure_session()
            if (
                self.vocoder_cuda_graph
                and not session.warmup_attempted
                and self.codec_on_cuda()
            ):
                try:
                    session.warmup_cuda_graph(
                        self.vocoder_cuda_graph_capture_frames(),
                        min_free_gb=self.vocoder_cuda_graph_min_free_gb,
                    )
                except Exception:
                    logger.exception(
                        "MOSS-Audio-Tokenizer vocoder CUDA-graph capture failed; "
                        "serving eager from this session"
                    )
            else:
                pass
            return session

    def warmup_now(self) -> None:
        """Capture the codec-decode graphs at factory-build time: codec loaded, GPU quiescent, and
        before the stage process is marked ready, so the serving loop never races a half-captured
        graph. No-op without a CUDA codec; best-effort, degrades to eager."""
        if not self.vocoder_cuda_graph or not self.codec_on_cuda():
            return
        else:
            pass
        session = self.ensure_session_graphed()
        if session.has_cuda_graph_runner():
            logger.info(
                "MOSS-Audio-Tokenizer vocoder CUDA graphs captured at startup: T=%s",
                session.captured_frames(),
            )
        else:
            logger.warning(
                "MOSS-Audio-Tokenizer vocoder CUDA graphs did not seal at startup "
                "(low VRAM); eager vocoder"
            )

    def ensure_slot(self, state: LocalStreamState) -> None:
        if state.slot is None:
            state.slot = self.ensure_session_graphed().acquire()
        else:
            pass

    def latch_thresholds(
        self,
        request_id: str,
        state: LocalStreamState,
        params: Mapping[str, object] | None,
    ) -> None:
        state.initial_chunk_frames = resolve_initial_codec_chunk_frames(
            params,
            steady_chunk_frames=self.stream_chunk_frames,
            default_frames=self.default_initial_chunk_frames,
        )
        if state.initial_chunk_frames > 0 and not self.stream_has_emitted(request_id):
            state.threshold = state.initial_chunk_frames
        else:
            state.threshold = self.stream_chunk_frames

    def decode_payload_codes(self, payload: StagePayload) -> torch.Tensor | None:
        state = MossTTSLocalState.from_dict(payload.data)
        if state.audio_codes is None:
            return None
        else:
            pass
        rows = torch.as_tensor(state.audio_codes, dtype=torch.long)
        if rows.numel() == 0:
            return None
        else:
            pass
        waveform = self.decode_codes_rows([rows])[0]
        return trim_audio_prefix(waveform, state.audio_prefix_frames, len(rows))

    def prepare_codes(
        self, payload: StagePayload
    ) -> tuple[MossTTSLocalState, torch.Tensor | None]:
        state = MossTTSLocalState.from_dict(payload.data)
        if (payload.request.params or {}).get("return_audio") is False:
            return state, None
        if state.audio_codes is None:
            if state.omni_rollout is not None:
                return state, None
            raise RuntimeError("MOSS-TTS Local vocoder requires audio_codes")
        else:
            pass
        codes = torch.as_tensor(state.audio_codes, dtype=torch.long)
        if codes.numel() == 0:
            # Emit no audio: only this request fails downstream, not the batch.
            return state, None
        else:
            pass
        return state, codes

    def store_vocoder_result(
        self,
        payload: StagePayload,
        state: MossTTSLocalState,
        wav: torch.Tensor,
    ) -> StagePayload:
        # The v2 codec is natively stereo: keep [channels, samples] end to end.
        wav = trim_audio_prefix(wav, state.audio_prefix_frames, len(state.audio_codes))
        audio_payload = audio_waveform_payload(
            wav, source_hint=_SOURCE_HINT, keep_channels=True
        )
        state.audio_codes = None
        state.sample_rate = self.sample_rate
        payload.data = state.to_dict()
        payload.data.update(audio_payload)
        payload.data["sample_rate"] = state.sample_rate
        payload.data["modality"] = "audio"
        usage = build_usage(state)
        if usage is not None:
            payload.data["usage"] = usage
        else:
            pass
        return payload

    def decode_codes_rows(self, codes_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """Decode ``[T, >=n_vq]`` row tensors to fp32 CPU waveforms via the
        batched full-sequence path shared with MOSS-TTS Delay (decode_codes_batch);
        non-streaming work never enters the streaming session and touches no
        session-owned state."""
        rows = [codes[:, : self.n_vq] for codes in codes_list]
        return decode_codes_batch(
            rows,
            quantizer_decode=self.quantizer_decode,
            decoder=self.nonstream_decoder,
            device=next(self.codec.parameters()).device,
            compute_dtype=self.compute_dtype,
            max_batch_size=self.max_batch_size,
            interleaved_channels=self.interleaved_channels,
        )

    def vocode_batch(self, payloads: list[StagePayload]) -> list[StagePayload]:
        prepared = [self.prepare_codes(payload) for payload in payloads]
        codes_list = [codes for _, codes in prepared if codes is not None]
        decoded = iter(self.decode_codes_rows(codes_list)) if codes_list else iter(())
        results = []
        for payload, (state, codes) in zip(payloads, prepared):
            if codes is None:
                state.audio_codes = None
                payload.data = state.to_dict()
                if (
                    state.omni_rollout is not None
                    or (payload.request.params or {}).get("return_audio") is False
                ):
                    payload.data.update(modality="text", text="")
                usage = build_usage(state)
                if usage is not None:
                    payload.data["usage"] = usage
                results.append(payload)
                continue
            else:
                pass
            results.append(self.store_vocoder_result(payload, state, next(decoded)))
        return results

    def vocode(self, payload: StagePayload) -> StagePayload:
        return self.vocode_batch([payload])[0]

    def _get_gpu_resampler(self, target_sr: int, device: torch.device):
        cache = getattr(self, "_gpu_resamplers", None)
        if cache is None:
            cache = self._gpu_resamplers = {}
        key = (int(self.sample_rate), int(target_sr), str(device))
        resampler = cache.get(key)
        if resampler is None:
            import torchaudio

            resampler = torchaudio.transforms.Resample(
                orig_freq=int(self.sample_rate),
                new_freq=int(target_sr),
                dtype=torch.float32,
            ).to(device)
            cache[key] = resampler
        return resampler

    def admin(
        self, action: str, payload: dict[str, object] | None = None
    ) -> dict[str, object]:
        payload = payload or {}
        if action == "model_info":
            return {"success": True, "message": "ok", "data": {"sample_rate": self.sample_rate, "n_vq": self.n_vq}}
        if action != "vocode_batch":
            return {
                "success": True,
                "message": f"unsupported admin action: {action}",
                "data": {"skipped": True, "unsupported": True},
            }
        import base64
        import io
        import os
        import wave
        from pathlib import Path

        import numpy as np

        items = list(payload.get("items") or [])
        if not items:
            return {"success": True, "message": "empty vocode_batch", "data": {"results": []}}
        target_sr = int(payload.get("target_sample_rate") or self.sample_rate)
        mono = bool(payload.get("mono", False))
        batch_size = max(int(payload.get("max_batch_size") or self.max_batch_size or 16), 1)

        indexed: list[tuple[int, int, dict[str, object], torch.Tensor]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError("vocode_batch item must be an object")
            frames = int(item["frames"])
            channels = int(item["channels"])
            raw = base64.b64decode(str(item["codes_b64"]), validate=True)
            codes = torch.frombuffer(bytearray(raw), dtype=torch.int16).to(torch.long).reshape(frames, channels)
            indexed.append((frames, idx, item, codes[:, : self.n_vq]))

        # Length-sort across the entire batch to minimize right-padding inside decode_codes_batch
        indexed.sort(key=lambda entry: entry[0])
        device = next(self.codec.parameters()).device
        decoded_sorted = decode_codes_batch(
            [entry[3] for entry in indexed],
            quantizer_decode=self.quantizer_decode,
            decoder=self.nonstream_decoder,
            device=device,
            compute_dtype=self.compute_dtype,
            max_batch_size=batch_size,
            interleaved_channels=self.interleaved_channels,
        )

        resampler = (
            self._get_gpu_resampler(target_sr, device)
            if target_sr != self.sample_rate
            else None
        )
        out_records: list[dict[str, object] | None] = [None] * len(items)
        for (_frames, orig_idx, item, _codes), wav in zip(indexed, decoded_sorted, strict=True):
            t = wav.detach()
            if resampler is not None:
                t = t.to(device=device, dtype=torch.float32, non_blocking=True)
                if mono and t.ndim == 2 and t.shape[0] > 1:
                    t = t.mean(dim=0, keepdim=True)
                t = resampler(t)
                if mono and t.ndim == 2:
                    t = t.squeeze(0)
            else:
                t = t.to(dtype=torch.float32)
                if mono and t.ndim == 2 and t.shape[0] > 1:
                    t = t.mean(dim=0)

            if t.ndim == 2:
                n_channels, n_samples = int(t.shape[0]), int(t.shape[1])
                pcm_t = torch.clamp(t.transpose(0, 1).contiguous() * 32767.0, -32768.0, 32767.0).round().to(torch.int16)
            else:
                n_channels, n_samples = 1, int(t.shape[0])
                pcm_t = torch.clamp(t.contiguous() * 32767.0, -32768.0, 32767.0).round().to(torch.int16)

            pcm_bytes = np.ascontiguousarray(pcm_t.cpu().numpy()).tobytes()
            out_path_str = item.get("out_path")
            written = False
            wav_b64 = None
            if isinstance(out_path_str, str) and out_path_str:
                out_p = Path(out_path_str)
                if out_p.parent.is_dir():
                    tmp_p = out_p.with_suffix(f".{os.getpid()}.tmp")
                    with wave.open(str(tmp_p), "wb") as wf:
                        wf.setnchannels(n_channels)
                        wf.setsampwidth(2)
                        wf.setframerate(target_sr)
                        wf.writeframes(pcm_bytes)
                    tmp_p.replace(out_p)
                    written = True
            if not written:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(n_channels)
                    wf.setsampwidth(2)
                    wf.setframerate(target_sr)
                    wf.writeframes(pcm_bytes)
                wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            out_records[orig_idx] = {
                "written": written,
                "sample_rate": target_sr,
                "channels": n_channels,
                "nframes": n_samples,
                "duration": n_samples / float(target_sr),
                "wav_b64": wav_b64,
            }
        del decoded_sorted
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"success": True, "message": "vocoded", "data": {"results": out_records}}


__all__ = ["MossTTSLocalStreamingVocoderScheduler"]


def trim_audio_prefix(
    waveform: torch.Tensor, prefix_frames: int, decoded_frames: int
) -> torch.Tensor:
    if prefix_frames:
        # note (Zhang Yiyang): Keep prefix context in the codec while returning only continuation samples.
        prefix_samples = waveform.shape[-1] * prefix_frames // decoded_frames
        return waveform[..., prefix_samples:]
    else:
        return waveform
