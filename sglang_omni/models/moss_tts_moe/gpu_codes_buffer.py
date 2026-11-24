# SPDX-License-Identifier: Apache-2.0
"""Persistent CUDA IPC codes and host progress for MOSS-TTS MoE AR/vocoder handoff."""

from __future__ import annotations

import pickle
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from torch.multiprocessing.reductions import reduce_tensor

from sglang_omni.models.moss_tts.audio_tokenizer import (  # noqa: leading-underscore - shared codec context limit
    _STREAMING_ROPE_CACHE_DURATION_SECONDS,
)
from sglang_omni.models.moss_tts.vocoder_cuda_graph import CapturedVocoderGraph

MOSS_TTS_MOE_MAX_STREAMING_FRAMES = int(_STREAMING_ROPE_CACHE_DURATION_SECONDS * 12.5)
CONTROL_WORDS = 8
LOOKAHEAD_FRAMES = 2
# note (Zhang Yiyang): Aligned int64 progress is shared between local Linux workers.
# Columns: generation, published frames, event, terminal status, ack, registered generation.
GENERATION, PUBLISHED, EVENT, STATUS, ACK, REGISTERED = range(6)
FINISHED, ABORTED, UNSENT = range(1, 4)
BATCH_VERSION = 4
PACK_BLOCK_SIZE = 256


@triton.jit
def store_frames_kernel(
    codes,
    metadata,
    buffer,
    generations,
    code_stride: tl.constexpr,
    capacity_frames: tl.constexpr,
    channels: tl.constexpr,
    block_channels: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(metadata + row * 3)
    position = tl.load(metadata + row * 3 + 1)
    generation = tl.load(metadata + row * 3 + 2)
    previous = tl.atomic_max(
        generations + slot, generation, mask=slot >= 0, sem="relaxed"
    )
    channel = tl.arange(0, block_channels)
    valid = (slot >= 0) & (previous <= generation) & (channel < channels)
    values = tl.load(codes + row * code_stride + channel, mask=valid, other=0)
    tl.store(
        buffer + (slot * capacity_frames + position) * channels + channel,
        values,
        mask=valid,
    )


@triton.jit
def pack_frames_kernel(
    pointers,
    packed,
    frames,
    rows,
    channels,
    pointer_stride: tl.constexpr,
    block: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    frame = offset % frames
    row = (offset // frames) % rows
    channel = offset // (rows * frames)
    in_bounds = channel < channels
    address = tl.load(pointers + row * pointer_stride + frame, mask=in_bounds, other=0)
    values = tl.load(
        address.to(tl.pointer_type(tl.int64)) + channel,
        mask=in_bounds & (address != 0),
        other=0,
    )
    tl.store(packed + offset, values, mask=in_bounds)


@dataclass
class BufferLease:
    slot: int
    generation: int
    request_id: str
    published_frames: int = 0
    committed_event: int = 0
    control_sent: bool = False
    closed: bool = False


@dataclass(kw_only=True)
class CodeWrite:
    lease: BufferLease | None
    position: int


@dataclass(kw_only=True)
class CodesBatch:
    frames: list[torch.Tensor | None]
    event_index: int


class CodesProducer:
    def __init__(
        self, root: Path, max_batch_size: int, channels: int, device: torch.device
    ) -> None:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        assert not (root / "manifest.pkl").exists()
        self.root = root
        self.slot_count = max_batch_size * 2
        self.capacity_frames = MOSS_TTS_MOE_MAX_STREAMING_FRAMES + LOOKAHEAD_FRAMES
        self.channels = channels
        self.buffer = torch.empty(
            (self.slot_count, self.capacity_frames, channels),
            dtype=torch.long,
            device=device,
        )
        self.generations = torch.zeros(self.slot_count, dtype=torch.long, device=device)
        self.control = np.memmap(
            root / "control.bin",
            mode="w+",
            dtype=np.int64,
            shape=(self.slot_count + 1, CONTROL_WORDS),
        )
        self.control[:] = 0
        self.metadata_cpu = [
            torch.empty((max_batch_size, 3), dtype=torch.long, pin_memory=True)
            for _ in range(2)
        ]
        self.metadata_gpu = torch.empty_like(self.metadata_cpu[0], device=device)
        # note (Zhang Yiyang): Compile before serving with no active slot, leaving progress and generations untouched.
        store_frames_kernel[(1,)](
            torch.zeros((1, channels), dtype=torch.long, device=device),
            self.metadata_gpu.fill_(-1),
            self.buffer,
            self.generations,
            channels,
            self.capacity_frames,
            channels,
            triton.next_power_of_2(channels),
            num_warps=1,
        )
        self.metadata_index = 0
        self.events = [
            torch.cuda.Event(interprocess=True) for _ in range(self.slot_count)
        ]
        for event in self.events:
            event.record()
        self.event_index = 0
        self.lease_lock = threading.Lock()
        self.leases: dict[str, BufferLease] = {}
        self.retired: list[BufferLease] = []
        self.free_slots = list(range(self.slot_count))
        self.next_generation = 1
        reducer, arguments = reduce_tensor(self.buffer)
        manifest = (
            reducer,
            arguments,
            [event.ipc_handle() for event in self.events],
            self.slot_count,
        )
        (root / "manifest.tmp").write_bytes(pickle.dumps(manifest))
        (root / "manifest.tmp").replace(root / "manifest.pkl")

    def acquire(self, request_id: str) -> BufferLease | None:
        with self.lease_lock:
            retained = []
            for lease in self.retired:
                if int(self.control[lease.slot, ACK]) == lease.generation:
                    self.free_slots.append(lease.slot)
                else:
                    retained.append(lease)
            self.retired = retained
            if not self.free_slots:
                # note (Zhang Yiyang): Slow vocoder consumers must not block AR admission or reuse live codes.
                return None
            else:
                pass
            slot = self.free_slots.pop()
            lease = BufferLease(slot, self.next_generation, request_id)
            self.next_generation += 1
            self.control[slot, PUBLISHED : STATUS + 1] = 0
            self.control[slot, GENERATION] = lease.generation
            self.leases[request_id] = lease
            return lease

    def write(self, codes: torch.Tensor, writes: list[CodeWrite]) -> CodesBatch:
        records: list[tuple[int, int, int]] = []
        views: list[torch.Tensor | None] = []
        for write in writes:
            lease = write.lease
            if lease is None:
                records.append((-1, 0, 0))
                views.append(None)
            else:
                assert write.position < self.capacity_frames
                records.append((lease.slot, write.position, lease.generation))
                views.append(self.buffer[lease.slot, write.position])
        count = len(records)
        host = self.metadata_cpu[self.metadata_index]
        self.metadata_index ^= 1
        host[:count].copy_(torch.tensor(records, dtype=torch.long))
        self.metadata_gpu[:count].copy_(host[:count], non_blocking=True)
        store_frames_kernel[(count,)](
            codes,
            self.metadata_gpu,
            self.buffer,
            self.generations,
            codes.stride(0),
            self.capacity_frames,
            self.channels,
            triton.next_power_of_2(self.channels),
            num_warps=1,
        )
        event_index = self.event_index
        self.event_index = (event_index + 1) % len(self.events)
        self.events[event_index].record()
        self.control[-1, 0] += sum(view is not None for view in views)
        self.control[-1, 1] += 1
        return CodesBatch(frames=views, event_index=event_index)

    def publish(self, lease: BufferLease, count: int) -> None:
        assert count >= lease.published_frames
        if lease.closed or count == lease.published_frames:
            return
        else:
            pass
        # note (Zhang Yiyang): Publish the dependency before exposing new frames to the consumer.
        self.control[lease.slot, EVENT] = lease.committed_event
        self.control[lease.slot, PUBLISHED] = count
        self.control[-1, 2] += 1
        lease.published_frames = count

    def finish(self, request_id: str, *, aborted: bool = False) -> None:
        with self.lease_lock:
            lease = self.leases.pop(request_id, None)
            if lease is None:
                return
            else:
                pass
            lease.closed = True
            self.control[lease.slot, STATUS] = (
                ABORTED if aborted else (FINISHED if lease.control_sent else UNSENT)
            )
            self.control[-1, 3] += 1
            self.retired.append(lease)


class CodesConsumer:
    def __init__(self, root: Path, device: torch.device) -> None:
        # note (Zhang Yiyang): This manifest is created by our AR worker inside the private runtime directory.
        reducer, arguments, handles, slot_count = pickle.loads(
            (root / "manifest.pkl").read_bytes()
        )
        self.buffer: torch.Tensor = reducer(*arguments)
        self.events = [
            torch.cuda.Event.from_ipc_handle(device, handle) for handle in handles
        ]
        self.control = np.memmap(
            root / "control.bin",
            mode="r+",
            dtype=np.int64,
            shape=(slot_count + 1, CONTROL_WORDS),
        )
        self.slot_count: int = slot_count


class GraphCodesPacker:
    def __init__(
        self, max_rows: int, max_frames: int, channels: int, device: torch.device
    ) -> None:
        self.max_frames = max_frames
        self.channels = channels
        self.pointers_cpu = torch.zeros(
            (max_rows, max_frames), dtype=torch.long, pin_memory=True
        )
        self.pointers_gpu = torch.empty_like(self.pointers_cpu, device=device)
        self.lengths_cpu = torch.empty(max_rows, dtype=torch.long, pin_memory=True)
        self.slots_cpu = torch.empty(max_rows, dtype=torch.long, pin_memory=True)
        self.valid_cpu = torch.empty(max_rows, dtype=torch.bool, pin_memory=True)

    def prepare(
        self,
        entry: CapturedVocoderGraph,
        slot_frames: dict[int, list[torch.Tensor]],
        stream_slots: int,
    ) -> None:
        rows = entry.static_codes.shape[1]
        frames = entry.static_codes.shape[2]
        assert frames <= self.max_frames
        self.pointers_cpu[:rows, :frames].zero_()
        self.lengths_cpu[:rows].zero_()
        self.valid_cpu[:rows].zero_()
        count = len(slot_frames)
        addresses = self.pointers_cpu.numpy()
        for row, (slot, values) in enumerate(slot_frames.items()):
            assert len(values) <= frames
            addresses[row, : len(values)] = [value.data_ptr() for value in values]
            self.lengths_cpu[row] = len(values)
            self.slots_cpu[row] = slot
            self.valid_cpu[row] = True
        for row in range(count, rows):
            self.slots_cpu[row] = stream_slots + row - count
        self.pointers_gpu[:rows].copy_(self.pointers_cpu[:rows], non_blocking=True)
        entry.static_lengths.copy_(self.lengths_cpu[:rows], non_blocking=True)
        entry.static_state_slot_ids.copy_(self.slots_cpu[:rows], non_blocking=True)
        entry.static_valid_rows.copy_(self.valid_cpu[:rows], non_blocking=True)
        pack_frames_kernel[
            (triton.cdiv(self.channels * rows * frames, PACK_BLOCK_SIZE),)
        ](
            self.pointers_gpu,
            entry.static_codes,
            frames,
            rows,
            self.channels,
            self.max_frames,
            PACK_BLOCK_SIZE,
            num_warps=4,
        )
