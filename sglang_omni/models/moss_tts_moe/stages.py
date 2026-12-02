# SPDX-License-Identifier: Apache-2.0
"""MoE AR factories reusing MOSS-Audio-Tokenizer v2."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

from sglang_omni.models.moss_tts.audio_tokenizer import (
    load_moss_audio_encoder,
    load_moss_audio_vocoder,
)
from sglang_omni.models.moss_tts.config import resolve_vocoder_cuda_graph
from sglang_omni.models.moss_tts.hf_loading import (
    load_moss_processor_class,
    moss_transformers_processor_compat,
)
from sglang_omni.models.moss_tts.reference_encoder import MossReferenceEncoder
from sglang_omni.models.moss_tts_local.streaming_vocoder import (
    MossTTSLocalStreamingVocoderScheduler,
)
from sglang_omni.models.moss_tts_moe.engine_builder import MossTTSMoEEngineBuilder
from sglang_omni.models.moss_tts_moe.gpu_codes_vocoder import GpuCodesVocoder
from sglang_omni.models.moss_tts_moe.reference_warmup import warm_reference_encoder
from sglang_omni.models.moss_tts_moe.request_builders import preprocess_prism_payload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.device import resolve_concrete_device

PRISM_PROMPT_RENDERER_REVISION = 7


def create_preprocessing_executor(
    model_path: str,
    *,
    codec_model_path: str,
    device: str | None = None,
    gpu_id: int | None = None,
    max_concurrency: int = 16,
    ref_audio_cache_max_items: int = 8192,
    ref_audio_cache_max_bytes: int = 64 * 1024 * 1024,
    skip_reference_encoder: bool = False,
) -> SimpleScheduler:
    device = str(resolve_concrete_device(device, gpu_id))
    with moss_transformers_processor_compat():
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        if config.prompt_renderer_revision != PRISM_PROMPT_RENDERER_REVISION:
            raise ValueError(
                f"MOSS-TTS MoE requires prompt renderer revision {PRISM_PROMPT_RENDERER_REVISION}"
            )
        else:
            pass
        processor = load_moss_processor_class(model_path)(
            tokenizer=AutoTokenizer.from_pretrained(model_path, trust_remote_code=True),
            audio_tokenizer=None,
            model_config=config,
        )
    reference: MossReferenceEncoder | None = None
    if not skip_reference_encoder:
        encoder = load_moss_audio_encoder(
            codec_model_path,
            device=device,
            compute_dtype=torch.bfloat16,
            attention_backend="auto",
            should_normalize_loudness=False,
        )
        encoder.enable_fused_encoder_norms()
        reference = MossReferenceEncoder(
            encoder,
            codec_model_path=codec_model_path,
            n_vq=config.n_vq,
            max_items=int(ref_audio_cache_max_items),
            max_batch_size=8,
            max_batch_wait_ms=4,
            cache_enabled=True,
            max_bytes=int(ref_audio_cache_max_bytes),
        )
        try:
            warm_reference_encoder(reference)
        except BaseException:
            reference.close()
            raise

    def notify_prefill_intent(request_id: str) -> None:
        scheduler.outbox.put(
            OutgoingMessage(
                request_id=request_id, type="prefill_notice", target="tts_engine"
            )
        )

    scheduler = SimpleScheduler(
        partial(
            preprocess_prism_payload,
            processor=processor,
            reference_encoder=reference,
            notify_prefill_intent=notify_prefill_intent,
        ),
        max_concurrency=max_concurrency,
        shutdown_callback=reference.close if reference is not None else None,
    )

    def _preprocessing_admin(action: str, payload: dict[str, object] | None = None) -> dict[str, object]:
        payload = payload or {}
        if action == "prefetch_references":
            if reference is None:
                return {"success": True, "message": "reference_encoder skipped", "data": {"encoded": 0}}
            paths = [p for p in (payload.get("paths") or []) if isinstance(p, str) and p.strip()]
            if not paths:
                return {"success": True, "message": "empty paths", "data": {"encoded": 0}}
            from concurrent.futures import ThreadPoolExecutor

            workers = min(max(int(payload.get("workers", 8) or 8), 1), 16)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ref-prefetch") as pool:
                list(pool.map(reference.encode, dict.fromkeys(paths)))
            return {"success": True, "message": "prefetched", "data": {"encoded": len(set(paths))}}
        return {"success": True, "message": f"unsupported action: {action}", "data": {"skipped": True, "unsupported": True}}

    scheduler.admin = _preprocessing_admin  # type: ignore[attr-defined]
    return scheduler


def create_sglang_tts_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: (
        dict[str, str | int | float | bool | list[int]] | None
    ) = None,
    total_gpu_memory_fraction: float | None = None,
    gpu_codes_handoff: bool = False,
    ipc_directory: str | None = None,
    initial_chunk_frames: int = 4,
    refill_chunk_frames: int | None = 10,
    refill_chunk_count: int | None = None,
    stream_chunk_frames: int = 25,
    enable_rl: bool = False,
    capture_routes: bool = False,
    enable_async_decode: bool = True,
    async_decode_min_batch_size: int = 2,
    enable_decode_attention_prologue: bool = False,
    prefill_coalesce_requests: int = 8,
    prefill_coalesce_wait_ms: float | None = None,
    prefill_coalesce_notice_anchor: bool = True,
    prefill_coalesce_notice_wait_ms: float | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    ep_size: int | None = None,
) -> OmniScheduler:
    return MossTTSMoEEngineBuilder(
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        gpu_codes_root=(
            Path(ipc_directory) / "moss-tts-moe-codes"
            if gpu_codes_handoff and ipc_directory is not None
            else None
        ),
        initial_chunk_frames=initial_chunk_frames,
        refill_chunk_frames=refill_chunk_frames,
        refill_chunk_count=refill_chunk_count,
        stream_chunk_frames=stream_chunk_frames,
        enable_rl=enable_rl,
        capture_routes=capture_routes,
        enable_async_decode=enable_async_decode,
        async_decode_min_batch_size=async_decode_min_batch_size,
        enable_decode_attention_prologue=enable_decode_attention_prologue,
        prefill_coalesce_requests=prefill_coalesce_requests,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
        prefill_coalesce_notice_anchor=prefill_coalesce_notice_anchor,
        prefill_coalesce_notice_wait_ms=prefill_coalesce_notice_wait_ms,
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=nccl_port,
        ep_size=ep_size,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )


def create_vocoder_executor(
    model_path: str,
    *,
    codec_model_path: str,
    device: str | None = None,
    gpu_id: int | None = None,
    stream_slots: int = 16,
    stream_chunk_frames: int = 25,
    initial_chunk_frames: int = 4,
    refill_chunk_frames: int | None = 10,
    refill_chunk_count: int | None = None,
    max_batch_size: int = 8,
    vocoder_cuda_graph: bool | None = None,
    vocoder_cuda_graph_frames: list[int] | None = None,
    vocoder_cuda_graph_min_free_gb: float = 3.0,
    gpu_codes_handoff: bool = False,
    ipc_directory: str | None = None,
    skip_vocoder: bool = False,
) -> MossTTSLocalStreamingVocoderScheduler | SimpleScheduler:
    if skip_vocoder:
        from sglang_omni.models.moss_tts_local.payload_types import MossTTSLocalState
        from sglang_omni.scheduling.pipeline_state import build_usage

        def _passthrough_vocode(payload):
            state = MossTTSLocalState.from_dict(payload.data)
            state.audio_codes = None
            payload.data = state.to_dict()
            payload.data.update(modality="text", text="")
            usage = build_usage(state)
            if usage is not None:
                payload.data["usage"] = usage
            return payload

        sched = SimpleScheduler(_passthrough_vocode, max_concurrency=8)
        sched.admin = lambda action, payload=None: {  # type: ignore[attr-defined]
            "success": True,
            "message": "vocoder skipped",
            "data": {"skipped": True, "unsupported": action != "model_info"},
        }
        return sched
    vocoder_cuda_graph = resolve_vocoder_cuda_graph(vocoder_cuda_graph)
    device = str(resolve_concrete_device(device, gpu_id))
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    vocoder = load_moss_audio_vocoder(
        codec_model_path,
        device=device,
        decoder_dtype=torch.float32,
        compute_dtype=torch.bfloat16,
        attention_backend="auto",
    )
    codes_root = (
        Path(ipc_directory) / "moss-tts-moe-codes"
        if gpu_codes_handoff
        and ipc_directory is not None
        and torch.device(device).type == "cuda"
        else None
    )
    scheduler_class = (
        GpuCodesVocoder
        if codes_root is not None
        else MossTTSLocalStreamingVocoderScheduler
    )
    scheduler = scheduler_class(
        vocoder.model,
        n_vq=config.n_vq,
        sample_rate=vocoder.sample_rate,
        attention_backend="auto",
        stream_slots=stream_slots,
        stream_chunk_frames=stream_chunk_frames,
        initial_chunk_frames=initial_chunk_frames,
        refill_chunk_frames=refill_chunk_frames,
        refill_chunk_count=refill_chunk_count,
        stream_output_pcm16=True,
        max_batch_size=max_batch_size,
        vocoder_cuda_graph=vocoder_cuda_graph,
        vocoder_cuda_graph_frames=(
            [4, 10, 25]
            if vocoder_cuda_graph_frames is None
            else vocoder_cuda_graph_frames
        ),
        vocoder_cuda_graph_min_free_gb=vocoder_cuda_graph_min_free_gb,
    )
    scheduler.warmup_now()
    if isinstance(scheduler, GpuCodesVocoder):
        assert codes_root is not None
        scheduler.setup_gpu_handoff(codes_root)
    else:
        pass
    return scheduler
