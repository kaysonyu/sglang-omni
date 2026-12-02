# SPDX-License-Identifier: Apache-2.0
"""MOSS-TTS MoE pipeline placement and transport configuration."""

from __future__ import annotations

import platform
import sys
from typing import ClassVar, Literal

from pydantic import Field
from transformers import PretrainedConfig

from sglang_omni.config import (
    EndpointsConfig,
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)

MODEL_PACKAGE = "sglang_omni.models.moss_tts_moe"


def prism_cache_layout(config: PretrainedConfig) -> tuple[tuple[int, int], ...]:
    return tuple(
        (unit_index, layer_index)
        for unit_index, unit in enumerate(config.prism_topology.execution_units)
        for layer_index in range(unit.layer_start, unit.layer_stop)
        if layer_index not in config.prism_mlp_only_layers
    )


def stages() -> list[StageConfig]:
    return [
        StageConfig(
            name="preprocessing",
            process="preprocessing",
            gpu=0,
            factory_path=f"{MODEL_PACKAGE}.stages.create_preprocessing_executor",
            gpu_memory_fraction=0.15,
            next="tts_engine",
        ),
        EngineStageConfig(
            name="tts_engine",
            process="pipeline",
            gpu=0,
            factory_path=f"{MODEL_PACKAGE}.stages.create_sglang_tts_engine_executor",
            engine=EngineArgs(
                disable_cuda_graph=False,
                cuda_graph_backend_prefill="disabled",
            ),
            gpu_memory_fraction=0.67,
            next="vocoder",
            stream_to=["vocoder"],
        ),
        StageConfig(
            name="vocoder",
            process="vocoder",
            gpu=0,
            factory_path=f"{MODEL_PACKAGE}.stages.create_vocoder_executor",
            factory=FactoryArgs(
                initial_chunk_frames=4, refill_chunk_frames=10, stream_chunk_frames=25
            ),
            gpu_memory_fraction=0.18,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]


class MossTTSMoEPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "MossTTSMoEModel"
    requires_model_capabilities: ClassVar[bool] = True
    max_speech_input_chars: ClassVar[int | None] = None
    speech_request_validator_factory: ClassVar[str | None] = (
        f"{MODEL_PACKAGE}.protocol.MoESpeechRequestAdapter"
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig
    }
    stages: list[StageConfig] = Field(default_factory=stages)
    enable_rl: bool = False
    capture_routes: bool = False
    mps: Literal["off", "on", "auto"] = "auto"
    vocoder_cuda_graph: bool | None = True
    codec_model_path: str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
    gpu_codes_handoff: bool = True
    skip_vocoder: bool = False
    skip_reference_encoder: bool = False
    ref_audio_cache_max_items: int = 8192
    ref_audio_cache_max_bytes: int = 64 * 1024 * 1024
    vocoder_max_batch_size: int = 8
    endpoints: EndpointsConfig = Field(
        default_factory=lambda: (
            EndpointsConfig(base_path="/dev/shm/sglang_omni")
            if sys.platform == "linux"
            else EndpointsConfig()
        )
    )
    env_defaults: dict[str, str] = Field(
        default_factory=lambda: {"OMP_NUM_THREADS": "4"}
    )

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        defaults = super().resolved_stage_env_defaults(stage_name)
        if stage_name == "tts_engine" and self.stage_named(stage_name).tp_size > 1:
            # note (Zhang Yiyang): Symmetric all-reduce needs consistent device ordinals across ranks.
            defaults.setdefault("SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS", "false")
        else:
            pass
        return defaults

    def stage_factory_kwargs(
        self, stage_name: str
    ) -> dict[str, str | int | bool | None]:
        if stage_name == "vocoder":
            return {
                "codec_model_path": self.codec_model_path,
                "vocoder_cuda_graph": self.vocoder_cuda_graph,
                "gpu_codes_handoff": self.use_gpu_codes_handoff(),
                "skip_vocoder": self.skip_vocoder,
                "max_batch_size": self.vocoder_max_batch_size,
            }
        elif stage_name == "tts_engine":
            vocoder_factory = self.stage_named("vocoder").factory
            kwargs: dict[str, str | int | bool | None] = {
                "gpu_codes_handoff": self.use_gpu_codes_handoff(),
                "initial_chunk_frames": vocoder_factory.initial_chunk_frames,
                "refill_chunk_frames": vocoder_factory.refill_chunk_frames,
                "refill_chunk_count": vocoder_factory.refill_chunk_count,
                "stream_chunk_frames": vocoder_factory.stream_chunk_frames,
            }
            if self.enable_rl:
                kwargs["enable_rl"] = True
                if self.capture_routes:
                    kwargs["capture_routes"] = True
            return kwargs
        else:
            pass
        if stage_name == "preprocessing":
            return {
                "codec_model_path": self.codec_model_path,
                "skip_reference_encoder": self.skip_reference_encoder,
                "ref_audio_cache_max_items": self.ref_audio_cache_max_items,
                "ref_audio_cache_max_bytes": self.ref_audio_cache_max_bytes,
            }
        else:
            pass
        return {}

    def use_gpu_codes_handoff(self) -> bool:
        if self.skip_vocoder:
            return False
        placement = self.gpu_placement
        engine_devices = placement.get("tts_engine")
        leader_device = (
            engine_devices[0] if isinstance(engine_devices, list) else engine_devices
        )
        return (
            self.gpu_codes_handoff
            and sys.platform == "linux"
            and platform.machine() == "x86_64"
            and isinstance(leader_device, int)
            and leader_device == placement.get("vocoder")
            and all(
                process.num_replicas == 1 and process.replica_devices is None
                for process in self.processes.values()
            )
        )

    def supports_uploaded_voice_references(self) -> bool:
        return True


EntryClass = MossTTSMoEPipelineConfig


def split_stages() -> list[StageConfig]:
    placement = stages()
    preprocessing, engine, vocoder = placement
    preprocessing.gpu = 1
    preprocessing.gpu_memory_fraction = 0.22
    engine.gpu_memory_fraction = 0.88
    vocoder.gpu = 1
    vocoder.gpu_memory_fraction = 0.70
    return placement


class MossTTSMoESplitPipelineConfig(MossTTSMoEPipelineConfig):
    stages: list[StageConfig] = Field(default_factory=split_stages)


Variants = {
    "default": MossTTSMoEPipelineConfig,
    "colocated": MossTTSMoEPipelineConfig,
    "split": MossTTSMoESplitPipelineConfig,
}
