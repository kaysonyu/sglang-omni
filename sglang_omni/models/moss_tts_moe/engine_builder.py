# SPDX-License-Identifier: Apache-2.0
"""Build the SGLang AR engine for MOSS-TTS MoE."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Protocol

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.moss_tts.engine_builder import MossTtsEngineBuilder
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
from sglang_omni.models.moss_tts_moe.sglang_model import (
    MoEDecodeInputs,
    MoEPrefillBody,
    MossTTSMoESGLangModel,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.engine_factory import SchedulerExtras, TtsEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import get_decode_cuda_graph_bs
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor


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
        stream_chunk_frames: int = 25,
    ) -> None:
        super().__init__(total_gpu_memory_fraction=total_gpu_memory_fraction)
        self.gpu_codes_root = gpu_codes_root
        self.initial_chunk_frames = initial_chunk_frames
        self.refill_chunk_frames = refill_chunk_frames
        self.stream_chunk_frames = stream_chunk_frames

    def generation_defaults(self, *, dtype: str) -> dict[str, str | int | bool]:
        return {
            **super().generation_defaults(dtype=dtype),
            "disable_radix_cache": True,
            "chunked_prefill_size": -1,
        }

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        TtsEngineBuilder.validate_before_infrastructure(self, server_args)
        engine_config = resolved_view(server_args)
        if engine_config.tp_size != 1 or engine_config.pp_size != 1:
            raise ValueError("MOSS-TTS MoE currently requires TP=1 and PP=1")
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
            model.decode_inputs = MoEDecodeInputs(
                model.config, max(get_decode_cuda_graph_bs(server_args)), model.device
            )
        else:
            pass

    def post_cuda_graph_setup(
        self, model: MossTTSMoESGLangModel, server_args: ServerArgs
    ) -> None:
        # note (Zhang Yiyang): MoE samples inside the AR graph itself.
        pass

    def make_adapters(
        self, model: MossTTSMoESGLangModel
    ) -> tuple[partial[MoERequestData], MoEResultAdapter]:
        return (
            partial(
                build_prism_request,
                model=model,
                initial_chunk_frames=self.initial_chunk_frames,
                refill_chunk_frames=self.refill_chunk_frames,
                stream_chunk_frames=self.stream_chunk_frames,
            ),
            apply_prism_result,
        )

    def extra_scheduler_kwargs(self) -> SchedulerExtras[MoERequestData]:
        return {
            "enable_async_decode": False,
            "stream_output_builder": MoEStreamOutputBuilder(),
        }

    def make_abort_callback(self) -> None:
        return None
