# SPDX-License-Identifier: Apache-2.0
"""Build the SGLang AR engine for MOSS-TTS MoE."""

from __future__ import annotations

from functools import partial
from typing import Protocol

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.moss_tts.engine_builder import MossTtsEngineBuilder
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
from sglang_omni.scheduling.engine_factory import TtsEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import get_decode_cuda_graph_bs
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor


class MoEResultAdapter(Protocol):
    def __call__(self, data: MoERequestData) -> StagePayload: ...


class MossTTSMoEEngineBuilder(MossTtsEngineBuilder):
    model_name = "MOSS-TTS MoE"
    model_arch_override = "MossTTSMoESGLangModel"
    supports_breakable_prefill_cuda_graph = True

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
        return MossTTSMoEModelRunner(model_worker, output_proc)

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
        return partial(build_prism_request, model=model), apply_prism_result

    def extra_scheduler_kwargs(self) -> dict[str, bool | MoEStreamOutputBuilder]:
        return {
            "enable_async_decode": False,
            "stream_output_builder": MoEStreamOutputBuilder(),
        }

    def make_abort_callback(self) -> None:
        return None
