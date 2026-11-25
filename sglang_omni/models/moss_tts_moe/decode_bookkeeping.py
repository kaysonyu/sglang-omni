# SPDX-License-Identifier: Apache-2.0
"""MOSS-TTS MoE decode batch preparation with the per-step KV slot bookkeeping in one kernel."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from sglang.srt.beam_search.batch_tail import append_beam_tail, strip_beam_tail
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocation import alloc_token_slots
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from triton import knobs
from triton.compiler import CompiledKernel
from triton.knobs import HookChain
from triton.runtime.driver import driver

logger = logging.getLogger(__name__)

DECODE_ROW_BLOCK = 128
# note (zhaochenyang20): 131 rows run two programs, the second one partly masked.
DECODE_ROWS_PROBE_ROW_COUNTS = (5, 131)


# note (zhaochenyang20): the allocator hands out free-list slices at any element offset, so one compiled variant must accept every pointer alignment and row count.
@triton.jit(
    do_not_specialize=["row_count"],
    do_not_specialize_on_alignment=[
        "request_to_token",
        "request_pool_indices",
        "sequence_lengths",
        "original_sequence_lengths",
        "cache_locations",
        "next_sequence_lengths",
        "next_original_sequence_lengths",
    ],
)
def advance_decode_rows_kernel(
    request_to_token,
    request_pool_indices,
    sequence_lengths,
    original_sequence_lengths,
    cache_locations,
    next_sequence_lengths,
    next_original_sequence_lengths,
    row_count,
    request_to_token_stride,
    row_block: tl.constexpr,
):
    row = tl.program_id(0) * row_block + tl.arange(0, row_block)
    is_row = row < row_count
    sequence_length = tl.load(sequence_lengths + row, mask=is_row)
    pool_index = tl.load(request_pool_indices + row, mask=is_row)
    tl.store(
        request_to_token + pool_index * request_to_token_stride + sequence_length,
        tl.load(cache_locations + row, mask=is_row).to(tl.int32),
        mask=is_row,
    )
    tl.store(next_sequence_lengths + row, sequence_length + 1, mask=is_row)
    tl.store(
        next_original_sequence_lengths + row,
        tl.load(original_sequence_lengths + row, mask=is_row) + 1,
        mask=is_row,
    )


@dataclass(kw_only=True)
class CompiledDecodeRowsLaunch:
    """The one compiled variant of advance_decode_rows_kernel, launched with the arguments JITFunction.run passes without its per-call binding, specialization and cache lookup."""

    kernel: CompiledKernel
    device_index: int
    tensor_dtypes: list[torch.dtype]
    request_to_token_stride: int

    def launch(
        self, tensors: list[torch.Tensor], row_count: int, request_to_token_stride: int
    ) -> bool:
        """Launch on the current stream and return True, or return False when the JIT launch could pick another variant or run a hook."""
        if (
            request_to_token_stride != self.request_to_token_stride
            or [tensor.dtype for tensor in tensors] != self.tensor_dtypes
            or any(
                hook is not None
                and not (isinstance(hook, HookChain) and not hook.calls)
                for hook in (
                    knobs.runtime.launch_enter_hook,
                    knobs.runtime.launch_exit_hook,
                )
            )
            or knobs.runtime.add_stages_inspection_hook is not None
            or advance_decode_rows_kernel.pre_run_hooks
        ):
            return False
        else:
            device_index = driver.active.get_current_device()
        if device_index != self.device_index:
            return False
        else:
            # note (zhaochenyang20): with no launch hook registered, None skips the calls JITFunction.run makes into the empty hook chains, and the launch metadata only feeds those hooks.
            self.kernel.run(
                triton.cdiv(row_count, DECODE_ROW_BLOCK),
                1,
                1,
                driver.active.get_current_stream(device_index),
                self.kernel.function,
                self.kernel.packed_metadata,
                None,
                None,
                None,
                *tensors,
                row_count,
                request_to_token_stride,
                DECODE_ROW_BLOCK,
            )
            return True


def compile_decode_rows_launch(
    request_to_token: torch.Tensor,
) -> CompiledDecodeRowsLaunch | None:
    """Keep the compiled kernel handle for this req_to_token stride only if launching it writes what the JIT launch writes, bit for bit, on probes whose every pointer is off the 16-byte grid; otherwise warn once and return None."""
    device = request_to_token.device
    stride = request_to_token.stride(0)
    # note (zhaochenyang20): rows spread over at least two pool rows, so the req_to_token stride term reaches the compared bytes.
    pool_rows = max(2, triton.cdiv(max(DECODE_ROWS_PROBE_ROW_COUNTS), stride))

    def probe_tensors(row_count: int) -> list[torch.Tensor]:
        rows = torch.arange(row_count, device=device)
        values = [
            torch.full(
                (pool_rows * stride,), -1, dtype=request_to_token.dtype, device=device
            ),
            rows % pool_rows,
            rows // pool_rows,
            (rows + 100).to(torch.int32),
            rows * 7 + 1000,
            torch.full((row_count,), -7, dtype=torch.int64, device=device),
            torch.full((row_count,), -7, dtype=torch.int32, device=device),
        ]
        tensors = [
            torch.empty(value.numel() + 1, dtype=value.dtype, device=device)[1:].copy_(
                value
            )
            for value in values
        ]
        tensors[0] = tensors[0].view(pool_rows, stride)
        return tensors

    compiled_launch: CompiledDecodeRowsLaunch | None = None
    for row_count in DECODE_ROWS_PROBE_ROW_COUNTS:
        jit_tensors = probe_tensors(row_count)
        compiled_tensors = probe_tensors(row_count)
        kernel = advance_decode_rows_kernel[
            (triton.cdiv(row_count, DECODE_ROW_BLOCK),)
        ](*jit_tensors, row_count, stride, row_block=DECODE_ROW_BLOCK)
        if compiled_launch is None:
            compiled_launch = CompiledDecodeRowsLaunch(
                kernel=kernel,
                device_index=driver.active.get_current_device(),
                tensor_dtypes=[tensor.dtype for tensor in jit_tensors],
                request_to_token_stride=stride,
            )
        else:
            pass
        try:
            is_launched = compiled_launch.launch(compiled_tensors, row_count, stride)
        except (AttributeError, TypeError, ValueError) as error:
            logger.warning(
                f"MOSS-TTS MoE decode batch preparation launches advance_decode_rows through Triton's JIT every step: this Triton {triton.__version__} does not take the compiled kernel launch ({type(error).__name__}: {error})"
            )
            return None
        if kernel is not compiled_launch.kernel or not is_launched:
            logger.warning(
                f"MOSS-TTS MoE decode batch preparation launches advance_decode_rows through Triton's JIT every step: the {row_count}-row probe compiled another variant or refused the compiled launch (same_variant={kernel is compiled_launch.kernel}, launched={is_launched})"
            )
            return None
        elif not all(
            torch.equal(jit_tensor, compiled_tensor)
            for jit_tensor, compiled_tensor in zip(jit_tensors, compiled_tensors)
        ):
            logger.warning(
                f"MOSS-TTS MoE decode batch preparation launches advance_decode_rows through Triton's JIT every step: the compiled kernel launch wrote other bytes than the JIT launch on the {row_count}-row probe"
            )
            return None
        else:
            pass
    return compiled_launch


def advance_decode_rows(
    request_to_token: torch.Tensor,
    request_pool_indices: torch.Tensor,
    sequence_lengths: torch.Tensor,
    original_sequence_lengths: torch.Tensor,
    cache_locations: torch.Tensor,
    compiled_launch: CompiledDecodeRowsLaunch | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write each row's new KV slot at its current length and return both lengths plus one as new tensors."""
    if sequence_lengths.is_cuda:
        row_count = sequence_lengths.numel()
        next_sequence_lengths = torch.empty_like(sequence_lengths)
        next_original_sequence_lengths = torch.empty_like(original_sequence_lengths)
        tensors = [
            request_to_token,
            request_pool_indices,
            sequence_lengths,
            original_sequence_lengths,
            cache_locations,
            next_sequence_lengths,
            next_original_sequence_lengths,
        ]
        if compiled_launch is not None and compiled_launch.launch(
            tensors, row_count, request_to_token.stride(0)
        ):
            pass
        else:
            advance_decode_rows_kernel[(triton.cdiv(row_count, DECODE_ROW_BLOCK),)](
                *tensors,
                row_count,
                request_to_token.stride(0),
                row_block=DECODE_ROW_BLOCK,
            )
        return next_sequence_lengths, next_original_sequence_lengths
    else:
        request_to_token[request_pool_indices, sequence_lengths] = cache_locations.to(
            torch.int32
        )
        return sequence_lengths + 1, original_sequence_lengths + 1


def prepare_moe_decode(
    batch: ScheduleBatch, compiled_launch: CompiledDecodeRowsLaunch | None
) -> None:
    """ScheduleBatch.prepare_for_decode for a non-speculative decoder-only batch on page-size-1 KV without hierarchical sparse, mamba or context-parallel state."""
    batch.forward_mode = ForwardMode.DECODE
    batch.mamba_track_seqlens_cpu = None
    batch.mamba_prefill_track_mask_cpu = None
    batch.input_embeds = None
    batch.attn_cp_metadata = None
    batch.mamba_cow_src_indices = None
    batch.mamba_cow_dst_indices = None
    batch.mamba_clear_indices = None
    strip_beam_tail(batch)
    append_beam_tail(batch)
    if batch.sampling_info.penalizer_orchestrator.is_required:
        batch.cumulate_penalty_output_tokens()
    else:
        pass
    batch.maybe_evict_swa()
    cache_locations = alloc_token_slots(batch.tree_cache, batch.seq_lens.shape[0])
    # note (zhaochenyang20): new length tensors keep the previous step's ForwardBatch, still queued behind the lookahead, on its own lengths.
    next_sequence_lengths, next_original_sequence_lengths = advance_decode_rows(
        batch.req_to_token_pool.req_to_token,
        batch.req_pool_indices,
        batch.seq_lens,
        batch.orig_seq_lens,
        cache_locations,
        compiled_launch,
    )
    next_sequence_lengths_cpu = batch.seq_lens_cpu + 1
    try:
        batch.req_to_token_pool.alloc_aux_to_lengths(
            req_pool_indices_cpu=batch.req_pool_indices_cpu,
            target_seq_lens_cpu=next_sequence_lengths_cpu,
        )
    except Exception:
        batch.tree_cache.token_to_kv_pool_allocator.free(cache_locations)
        raise
    for request in batch.reqs:
        request.kv.kv_allocated_len += 1
        request.kv.kv_committed_len += 1
        request.decode_batch_idx += 1
    batch.out_cache_loc = cache_locations
    batch.seq_lens = next_sequence_lengths
    batch.seq_lens_cpu = next_sequence_lengths_cpu
    batch.orig_seq_lens = next_original_sequence_lengths
    batch.seq_lens_sum = None
