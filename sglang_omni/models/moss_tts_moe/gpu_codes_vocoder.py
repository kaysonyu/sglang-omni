# SPDX-License-Identifier: Apache-2.0
"""Consume persistent MOSS-TTS MoE codes with the existing vocoder chunk policy."""

from __future__ import annotations

import logging
import queue
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sglang_omni.models.moss_tts.codec_session import CoalescedStepPlan
from sglang_omni.models.moss_tts_local.streaming_vocoder import (
    LocalStreamState,
    MossTTSLocalStreamingVocoderScheduler,
)
from sglang_omni.models.moss_tts_moe.gpu_codes_buffer import (
    ABORTED,
    ACK,
    BATCH_VERSION,
    EVENT,
    GENERATION,
    PUBLISHED,
    REGISTERED,
    STATUS,
    UNSENT,
    CodesConsumer,
    GraphCodesPacker,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.scheduling.message import IncomingMessage

logger = logging.getLogger(__name__)
PROGRESS_POLL_SECONDS = 0.0002


@dataclass(kw_only=True)
class CodesRead:
    slot: int
    generation: int
    consumed_frames: int = 0


@dataclass(kw_only=True)
class DirectStepPlan:
    step_t: int
    slot_frames: dict[int, list[torch.Tensor]]


class GpuCodesVocoder(MossTTSLocalStreamingVocoderScheduler):
    def setup_gpu_handoff(
        self,
        root: Path,
    ) -> None:
        self.codes_root = root
        self.consumer: CodesConsumer | None = None
        self.direct_reads: dict[str, CodesRead] = {}
        self.direct_prefixes: dict[str, torch.Tensor] = {}
        self.direct_done: set[str] = set()
        session = self.ensure_session()
        self.direct_packer = GraphCodesPacker(
            max(session.batch_sizes),
            max(self.stream_chunk_frames, *session.frame_sizes),
            self.n_vq,
            session.device,
        )
        if session.cg_runner is not None and session.cg_runner.graphs:
            zero = torch.zeros(self.n_vq, dtype=torch.long, device=session.device)
            for entry in session.cg_runner.graphs.values():
                self.direct_packer.prepare(entry, {0: [zero]}, self.stream_slots)
            torch.cuda.synchronize(session.device)
        else:
            pass

    def connect_gpu_handoff(self) -> bool:
        if self.consumer is not None:
            return True
        elif not (self.codes_root / "manifest.pkl").exists():
            return False
        else:
            self.consumer = CodesConsumer(self.codes_root, self.ensure_session().device)
            logger.info(
                f"MOSS-TTS MoE vocoder attached GPU codes buffer: slots={self.consumer.slot_count}"
            )
            return True

    def ingest_stream_item(
        self, request_id: str, item: StreamItem
    ) -> LocalStreamState | None:
        if not item.metadata or not item.metadata.get("gpu_codes_control"):
            return super().ingest_stream_item(request_id, item)
        else:
            pass
        assert self.connect_gpu_handoff() and self.consumer is not None
        assert isinstance(item.data, torch.Tensor) and item.data.device.type == "cpu"
        slot, generation = int(item.data[0, 0]), int(item.data[0, 1])
        if int(self.consumer.control[slot, GENERATION]) != generation:
            return None
        else:
            pass
        state = self.get_or_create_stream_state(request_id)
        if state is None:
            self.consumer.control[slot, ACK] = generation
            return None
        else:
            pass
        self.latch_stream_contract(
            request_id, state, item.metadata, origin="stream metadata"
        )
        self.direct_reads[request_id] = CodesRead(slot=slot, generation=generation)
        self.consumer.control[slot, REGISTERED] = generation
        if item.data.shape[0] > 1:
            # note (Zhang Yiyang): Prefix frames become ready with the first published generated chunk, as before.
            self.direct_prefixes[request_id] = (
                item.data[1:, 1:].contiguous().to(self.ensure_session().device)
            )
        else:
            pass
        self.ensure_slot(state)
        return state

    def poll_codes(self) -> None:
        if not self.connect_gpu_handoff():
            return
        else:
            assert self.consumer is not None
        control = self.consumer.control
        version = int(control[-1, BATCH_VERSION])
        if version % 2:
            return
        else:
            pass
        progress = control[:-1, : STATUS + 1].copy()
        if int(control[-1, BATCH_VERSION]) != version:
            return
        else:
            pass
        for slot in np.flatnonzero(
            (progress[:, STATUS] == ABORTED) | (progress[:, STATUS] == UNSENT)
        ):
            generation = int(progress[slot, GENERATION])
            if int(control[slot, REGISTERED]) != generation:
                control[slot, ACK] = generation
            else:
                pass
        for request_id, read in tuple(self.direct_reads.items()):
            slot = read.slot
            assert int(control[slot, GENERATION]) == read.generation
            if int(progress[slot, STATUS]) == ABORTED:
                self.abort(request_id)
                continue
            else:
                pass
            produced = int(progress[slot, PUBLISHED])
            if produced <= read.consumed_frames:
                continue
            else:
                pass
            event = int(progress[slot, EVENT])
            torch.cuda.current_stream(self.ensure_session().device).wait_event(
                self.consumer.events[event]
            )
            state = self.stream_states[request_id]
            prefix = self.direct_prefixes.pop(request_id, None)
            if prefix is not None:
                state.pending.extend(prefix.unbind(0))
            else:
                pass
            state.pending.extend(
                self.consumer.buffer[slot, read.consumed_frames : produced].unbind(0)
            )
            read.consumed_frames = produced
        # note (Zhang Yiyang): EOS must not finish a request while a batch publication prevented its final poll.
        self.pending_done.update(self.direct_done)
        self.direct_done.clear()

    def has_ready_work(self) -> bool:
        with self.state_lock:
            self.poll_codes()
        return super().has_ready_work()

    def next_message(self) -> IncomingMessage | None:
        try:
            return self.get_batch_message(timeout=PROGRESS_POLL_SECONDS)
        except queue.Empty:
            return None

    def on_stream_done(self, request_id: str) -> None:
        if request_id in self.direct_reads:
            self.direct_done.add(request_id)
            self.poll_codes()
        else:
            super().on_stream_done(request_id)

    def release_stream_resources(
        self, request_id: str, state: LocalStreamState
    ) -> None:
        super().release_stream_resources(request_id, state)
        self.direct_prefixes.pop(request_id, None)
        self.direct_done.discard(request_id)
        read = self.direct_reads.pop(request_id, None)
        if read is not None:
            assert self.consumer is not None
            assert int(self.consumer.control[read.slot, GENERATION]) == read.generation
            self.consumer.control[read.slot, ACK] = read.generation
        else:
            pass

    def build_step_plan(
        self, participants: list[tuple[str, LocalStreamState]]
    ) -> DirectStepPlan:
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
        slot_frames = {
            state.slot: state.pending[
                : min(len(state.pending), state.threshold, frame_limit)
            ]
            for _, state in participants
        }
        return DirectStepPlan(
            step_t=max(map(len, slot_frames.values())), slot_frames=slot_frames
        )

    def run_step(
        self, participants: list[tuple[str, LocalStreamState]], plan: DirectStepPlan
    ) -> dict[str, torch.Tensor]:
        session = self.ensure_session()
        frames = next(
            (size for size in session.frame_sizes if size >= plan.step_t), plan.step_t
        )
        rows = next(
            size for size in session.batch_sizes if size >= len(plan.slot_frames)
        )
        entry = (
            session.cg_runner.graphs.get((rows, frames))
            if session.cg_runner is not None
            else None
        )
        if entry is None or any(
            request_id not in self.direct_reads for request_id, _ in participants
        ):
            slot_codes = {
                slot: torch.stack([frame.to(session.device) for frame in values], dim=1)
                for slot, values in plan.slot_frames.items()
            }
            return super().run_step(
                participants,
                CoalescedStepPlan(step_t=plan.step_t, slot_codes=slot_codes),
            )
        else:
            pass
        try:
            self.direct_packer.prepare(entry, plan.slot_frames, self.stream_slots)
            entry.graph.replay()
            audio = session.read_audio(entry.static_audio[: len(participants)])
            lengths = entry.static_audio_lengths.detach().to("cpu")
        except Exception:
            logger.exception(
                "MOSS-TTS MoE GPU codes graph replay failed; disabling vocoder graphs"
            )
            session.cg_runner = None
            raise
        session.compact_batch_sizes[rows] += 1
        session.cg_graph_t[frames] += 1
        session.cg_total_steps += 1
        if self.consumer is not None:
            self.consumer.control[-1, 5] += sum(map(len, plan.slot_frames.values()))
            self.consumer.control[-1, 6] += 1
        else:
            pass
        output: dict[str, torch.Tensor] = {}
        for row, (request_id, state) in enumerate(participants):
            count = len(plan.slot_frames[state.slot])
            del state.pending[:count]
            waveform = audio[row, :, : int(lengths[row])]
            if state.remaining_prefix_frames:
                waveform = self.trim_stream_prefix(state, waveform, count)
            else:
                pass
            if waveform is None:
                continue
            else:
                pass
            state.threshold = (
                self.refill_frames(state)
                if state.initial_chunk_frames
                and not self.stream_has_emitted(request_id)
                else self.stream_chunk_frames
            )
            output[request_id] = waveform
        return output

    def on_serving_stop(self) -> None:
        super().on_serving_stop()
        self.consumer = None
