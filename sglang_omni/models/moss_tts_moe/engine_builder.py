# SPDX-License-Identifier: Apache-2.0
"""Build the SGLang AR engine for MOSS-TTS MoE."""

from __future__ import annotations

import gc
import logging
import math
from functools import partial
from pathlib import Path
from typing import Protocol

import torch
from sglang.kernels.ops.attention.position import compute_position_triton
from sglang.kernels.ops.memory.common import write_req_to_token_pool_triton
try:
    from sglang.kernels.ops.memory.small_copy import try_small_copy
except ImportError:  # sglang < 0.5.23
    try_small_copy = None
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.cuda_graph_buffer_registry import CudaGraphBufferRegistry
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.moss_tts.engine_builder import MossTtsEngineBuilder
from sglang_omni.models.moss_tts_moe.attention_prologue import MossTTSMoEAttention
from sglang_omni.models.moss_tts_moe.decode_graph_inputs import PaddedTailCopyRegistry
from sglang_omni.models.moss_tts_moe.gpu_codes_runner import (
    GpuCodesOutputBuilder,
    GpuCodesRunner,
    MoEScheduler,
)
from sglang_omni.models.moss_tts_moe.model_runner import MossTTSMoEModelRunner
from sglang_omni.models.moss_tts_moe.request_builders import (
    MoERequestData,
    MoEStreamOutputBuilder,
    apply_prism_result,
    build_prism_request,
)
from sglang_omni.models.moss_tts_moe.rollout_trace import prism_model_identity
from sglang_omni.models.moss_tts_moe.sglang_model import (
    MoEDecodeInputs,
    MoEPrefillBody,
    MossTTSMoESGLangModel,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import SchedulerExtras, TtsEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import get_decode_cuda_graph_bs
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor

logger = logging.getLogger(__name__)
INPUT_WARMUP_SIZES = (1, 2, 16)


def warmup_ar_input_kernels(
    request_to_token: torch.Tensor, registries: list[CudaGraphBufferRegistry]
) -> None:
    """Compile graph-external input kernels without touching live request buffers."""
    device = request_to_token.device
    request_indices = torch.zeros(1, dtype=torch.long, device=device)
    prefix_pointers = torch.zeros(1, dtype=torch.uint64, device=device)
    prefix_lengths = torch.zeros(1, dtype=torch.long, device=device)
    sequence_lengths = torch.ones(1, dtype=torch.long, device=device)
    cache_locations = torch.zeros(2, dtype=torch.long, device=device)
    temporary_pool = torch.empty_like(request_to_token[:1])
    for offset in (0, 1):
        write_req_to_token_pool_triton[(1,)](
            temporary_pool,
            request_indices,
            prefix_pointers,
            prefix_lengths,
            sequence_lengths,
            sequence_lengths,
            cache_locations[offset : offset + 1],
            request_to_token.shape[1],
        )
    compute_position_triton(
        prefix_lengths.to(torch.int32), sequence_lengths.to(torch.int32), 1
    )
    if try_small_copy is not None:
        for registry in registries:
            fields = [
                registry.get_slot(name)
                for name in (
                    "input_ids",
                    "positions",
                    "out_cache_loc",
                    "req_pool_indices",
                    "seq_lens",
                )
                if registry.has_slot(name)
            ]
            for size in INPUT_WARMUP_SIZES:
                if size > min(slot.buffer.numel() for slot in fields):
                    continue
                else:
                    pass
                # note (Zhang Yiyang): Allocator slices can shift out_cache_loc by one element and trigger another JIT variant.
                for offset in (0, 1):
                    sources = []
                    for slot in fields:
                        tensor = torch.zeros(size + offset, dtype=slot.dtype, device=device)
                        start = offset if slot.name == "out_cache_loc" else 0
                        sources.append(tensor[start : start + size])
                    destinations = [torch.empty_like(tensor) for tensor in sources]
                    copied = try_small_copy(destinations, sources)
                    assert copied
    torch.cuda.synchronize(device)


class MoEResultAdapter(Protocol):
    def __call__(self, data: MoERequestData) -> StagePayload: ...


class MossTTSMoEEngineBuilder(MossTtsEngineBuilder):
    model_name = "MOSS-TTS MoE"
    model_arch_override = "MossTTSMoESGLangModel"
    supports_breakable_prefill_cuda_graph = True

    def __init__(
        self,
        *,
        total_gpu_memory_fraction: float | None = None,
        gpu_codes_root: Path | None = None,
        initial_chunk_frames: int = 4,
        refill_chunk_frames: int | None = 10,
        refill_chunk_count: int | None = None,
        stream_chunk_frames: int = 25,
        enable_rl: bool = False,
        capture_routes: bool = False,
        enable_async_decode: bool = True,
        async_decode_min_batch_size: int = 1,
        enable_decode_attention_prologue: bool = False,
        prefill_coalesce_requests: int = 8,
        prefill_coalesce_wait_ms: float | None = None,
        prefill_coalesce_notice_anchor: bool = True,
        prefill_coalesce_notice_wait_ms: float | None = None,
        prefill_coalesce_when_idle: bool | None = None,
        tp_rank: int = 0,
        tp_size: int = 1,
        nccl_port: int | None = None,
        ep_size: int | None = None,
    ) -> None:
        if capture_routes and not enable_rl:
            raise ValueError("capture_routes requires enable_rl=True")
        if prefill_coalesce_wait_ms is not None and (
            not math.isfinite(prefill_coalesce_wait_ms) or prefill_coalesce_wait_ms < 0
        ):
            raise ValueError("prefill_coalesce_wait_ms must be finite and nonnegative")
        else:
            pass
        if prefill_coalesce_notice_wait_ms is not None and (
            not math.isfinite(prefill_coalesce_notice_wait_ms)
            or prefill_coalesce_notice_wait_ms < 0
        ):
            raise ValueError(
                "prefill_coalesce_notice_wait_ms must be finite and nonnegative"
            )
        else:
            pass
        if (
            isinstance(async_decode_min_batch_size, bool)
            or not isinstance(async_decode_min_batch_size, int)
            or async_decode_min_batch_size < 1
        ):
            raise ValueError("async_decode_min_batch_size must be a positive integer")
        if prefill_coalesce_when_idle is not None and not isinstance(
            prefill_coalesce_when_idle, bool
        ):
            raise ValueError("prefill_coalesce_when_idle must be a boolean")
        if refill_chunk_count is not None and (
            not isinstance(refill_chunk_count, int) or refill_chunk_count < 1
        ):
            raise ValueError("refill_chunk_count must be a positive integer")
        else:
            pass
        super().__init__(total_gpu_memory_fraction=total_gpu_memory_fraction)
        self.gpu_codes_root = gpu_codes_root
        self.enable_rl = enable_rl
        self.capture_routes = capture_routes
        self.enable_async_decode = enable_async_decode
        self.async_decode_min_batch_size = async_decode_min_batch_size
        self.enable_decode_attention_prologue = enable_decode_attention_prologue
        self.prefill_coalesce_requests = prefill_coalesce_requests
        self.prefill_coalesce_wait_ms = prefill_coalesce_wait_ms
        self.prefill_coalesce_notice_anchor = prefill_coalesce_notice_anchor
        self.prefill_coalesce_notice_wait_ms = prefill_coalesce_notice_wait_ms
        self.prefill_coalesce_when_idle = (
            bool(enable_rl)
            if prefill_coalesce_when_idle is None
            else prefill_coalesce_when_idle
        )
        self.initial_chunk_frames = initial_chunk_frames
        self.refill_chunk_frames = refill_chunk_frames
        self.refill_chunk_count = refill_chunk_count
        self.stream_chunk_frames = stream_chunk_frames
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.nccl_port = nccl_port
        self.ep_size = ep_size

    def infra_kwargs(self) -> InfrastructureOptions:
        return {
            **super().infra_kwargs(),
            "tp_rank": self.tp_rank,
            "nccl_port": self.nccl_port,
        }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        super().adjust_overrides(overrides)
        overrides.setdefault("tp_size", self.tp_size)
        overrides.setdefault("ep_size", self.ep_size or 1)

    def generation_defaults(self, *, dtype: str) -> dict[str, str | int | bool]:
        return {
            **super().generation_defaults(dtype=dtype),
            "disable_radix_cache": True,
            "chunked_prefill_size": -1,
        }

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        TtsEngineBuilder.validate_before_infrastructure(self, server_args)
        engine_config = resolved_view(server_args)
        if (
            engine_config.tp_size not in (1, 2, 4)
            or engine_config.tp_size != self.tp_size
            or engine_config.pp_size != 1
            or engine_config.dp_size != 1
            or engine_config.ep_size not in (1, self.tp_size)
            or engine_config.enable_dp_attention
            or not 0 <= self.tp_rank < self.tp_size
        ):
            raise ValueError(
                "MOSS-TTS MoE requires stage TP=1,2,4, EP=1 or TP, PP=DP=1 and tensor-parallel attention"
            )
        else:
            pass
        if (
            engine_config.cuda_graph_config.decode.backend not in ("disabled", "full")
            or engine_config.cuda_graph_config.prefill.backend
            not in ("disabled", "breakable")
            or engine_config.enable_torch_compile
        ):
            raise ValueError(
                "MOSS-TTS MoE supports full decode graphs and eager or breakable prefill, without torch.compile"
            )
        else:
            pass
        if (
            not engine_config.disable_radix_cache
            or engine_config.chunked_prefill_size > 0
        ):
            raise ValueError(
                "MOSS-TTS MoE currently requires radix cache and chunked prefill disabled"
            )
        else:
            pass
        if not engine_config.disable_overlap_schedule:
            raise ValueError("MOSS-TTS MoE currently requires synchronous scheduling")
        else:
            pass

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> MossTTSMoEModelRunner:
        if (
            self.gpu_codes_root is not None
            and self.tp_rank == 0
            and model_worker.model_runner.model.device.type == "cuda"
        ):
            return GpuCodesRunner(model_worker, output_proc, self.gpu_codes_root)
        else:
            return MossTTSMoEModelRunner(model_worker, output_proc)

    def make_scheduler(
        self,
        *,
        model_worker: ModelWorker,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
        model_runner: MossTTSMoEModelRunner,
        request_builder: partial[MoERequestData],
        result_adapter: MoEResultAdapter,
    ) -> MoEScheduler:
        extras = self.extra_scheduler_kwargs()
        producer = (
            model_runner.producer if isinstance(model_runner, GpuCodesRunner) else None
        )
        if producer is not None:
            extras["stream_output_builder"] = GpuCodesOutputBuilder(producer)
        else:
            pass
        return MoEScheduler(
            tp_worker=model_worker,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
            model_runner=model_runner,
            request_builder=request_builder,
            result_adapter=result_adapter,
            abort_callback=(
                partial(producer.finish, aborted=True) if producer is not None else None
            ),
            request_finished_callback=producer.finish if producer is not None else None,
            **extras,
        )

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        engine_config = resolved_view(server_args)
        model = model_worker.model_runner.model
        model.enable_rl = self.enable_rl
        if self.enable_rl:
            model.model_identity = prism_model_identity(checkpoint_dir)
        if self.capture_routes:
            max_route_rows = model_worker.model_runner.max_total_num_tokens
            if engine_config.cuda_graph_config.prefill.backend == "breakable":
                max_route_rows = max(
                    max_route_rows, max(engine_config.cuda_graph_config.prefill.bs)
                )
            model.enable_route_capture(max_route_rows)
        attention = model_worker.model_runner.attn_backend
        if isinstance(attention, FlashAttentionBackend):
            # note (Zhang Yiyang): Fixed split counts keep eager and captured attention reductions identical.
            attention.num_splits = 1
            attention.decode_num_splits = 1
        else:
            pass
        if engine_config.cuda_graph_config.prefill.backend == "breakable":
            model.model = MoEPrefillBody(
                model, max(engine_config.cuda_graph_config.prefill.bs)
            )
        else:
            pass
        if engine_config.cuda_graph_config.decode.backend != "disabled":
            if (
                self.enable_decode_attention_prologue
                and self.tp_size == 1
                and model.device.type == "cuda"
                and model.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(model.device) == (12, 0)
                and isinstance(attention, FlashInferAttnBackend)
            ):
                for layer in model.transformer.layers:
                    if not layer.mlp_only:
                        layer.self_attn = MossTTSMoEAttention.from_attention(
                            layer.self_attn
                        )
                    else:
                        pass
                logger.info("MOSS-TTS MoE exact decode attention prologue enabled")
            else:
                pass
            if (
                model.device.type == "cuda"
                and model.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(model.device)[0] == 9
                and all(
                    not unit.rvq_heads
                    or (
                        len(unit.rvq_heads) <= 3
                        and tuple(unit.rvq_heads)
                        == tuple(range(unit.rvq_heads[0], unit.rvq_heads[-1] + 1))
                    )
                    for unit in model.topology.execution_units
                )
            ):
                model.stop_head_stream = torch.cuda.Stream(device=model.device)
                model.fused_decode_history = True
                logger.info(
                    "MOSS-TTS MoE fused decode sampling, RVQ feedback and residual normalization enabled"
                )
            else:
                pass
            model.decode_inputs = MoEDecodeInputs(
                model.config,
                max(get_decode_cuda_graph_bs(server_args)),
                model.device,
                enable_rl=self.enable_rl,
            )
        else:
            pass

    def post_cuda_graph_setup(
        self, model: MossTTSMoESGLangModel, server_args: ServerArgs
    ) -> None:
        # note (Zhang Yiyang): Keep persistent model objects out of request-time GC scans.
        gc.collect()
        gc.freeze()

    def post_scheduler_setup(
        self, scheduler: MoEScheduler, model_runner: MossTTSMoEModelRunner
    ) -> None:
        if model_runner.model.device.type != "cuda":
            return
        else:
            pass
        runner = model_runner.tp_worker.model_runner
        graphs = runner.decode_cuda_graph_runner
        scheduler.setup_decode_row_updates()
        if isinstance(graphs, DecodeCudaGraphRunner):
            graphs.buffer_registry = PaddedTailCopyRegistry.adopt(
                graphs.buffer_registry
            )
            logger.info("MOSS-TTS MoE decode padded tail copy registry enabled")
        else:
            pass
        registries = [
            graph.buffer_registry
            for graph in (
                runner.prefill_cuda_graph_runner,
                runner.decode_cuda_graph_runner,
            )
            if isinstance(graph, DecodeCudaGraphRunner)
        ]
        warmup_ar_input_kernels(scheduler.req_to_token_pool.req_to_token, registries)
        logger.info("MOSS-TTS MoE graph-external AR input kernels warmed up")

    def make_adapters(
        self, model: MossTTSMoESGLangModel
    ) -> tuple[partial[MoERequestData], MoEResultAdapter]:
        return (
            partial(
                build_prism_request,
                model=model,
                initial_chunk_frames=self.initial_chunk_frames,
                refill_chunk_frames=self.refill_chunk_frames,
                refill_chunk_count=self.refill_chunk_count,
                stream_chunk_frames=self.stream_chunk_frames,
            ),
            apply_prism_result,
        )

    def extra_scheduler_kwargs(self) -> SchedulerExtras[MoERequestData]:
        return {
            "enable_async_decode": self.enable_async_decode,
            "async_decode_min_batch_size": self.async_decode_min_batch_size,
            "async_decode_resolve_before_prefill": True,
            "prefill_coalesce_requests": self.prefill_coalesce_requests,
            "prefill_coalesce_wait_ms": (
                32.0
                if self.prefill_coalesce_wait_ms is None
                else self.prefill_coalesce_wait_ms
            ),
            "prefill_coalesce_notice_anchor": self.prefill_coalesce_notice_anchor,
            "prefill_coalesce_notice_wait_ms": (
                12.0
                if self.prefill_coalesce_notice_wait_ms is None
                else self.prefill_coalesce_notice_wait_ms
            ),
            "prefill_coalesce_when_idle": self.prefill_coalesce_when_idle,
            "synchronize_prefill_coalescing": self.tp_size > 1,
            "stream_output_builder": MoEStreamOutputBuilder(),
        }

    def make_abort_callback(self) -> None:
        return None
