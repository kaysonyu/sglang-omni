# SPDX-License-Identifier: Apache-2.0
"""Single-GPU MOSS-TTS MoE pipeline configuration."""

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
    mps: Literal["off", "on", "auto"] = "auto"
    vocoder_cuda_graph: bool | None = True
    codec_model_path: str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
    gpu_codes_handoff: bool = True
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

    def stage_factory_kwargs(
        self, stage_name: str
    ) -> dict[str, str | int | bool | None]:
        if stage_name == "vocoder":
            return {
                "codec_model_path": self.codec_model_path,
                "vocoder_cuda_graph": self.vocoder_cuda_graph,
                "gpu_codes_handoff": self.use_gpu_codes_handoff(),
            }
        elif stage_name == "tts_engine":
            vocoder_factory = self.stage_named("vocoder").factory
            return {
                "gpu_codes_handoff": self.use_gpu_codes_handoff(),
                "initial_chunk_frames": vocoder_factory.initial_chunk_frames,
                "refill_chunk_frames": vocoder_factory.refill_chunk_frames,
                "stream_chunk_frames": vocoder_factory.stream_chunk_frames,
            }
        else:
            pass
        if stage_name == "preprocessing":
            return {"codec_model_path": self.codec_model_path}
        else:
            pass
        return {}

    def use_gpu_codes_handoff(self) -> bool:
        placement = self.gpu_placement
        return (
            self.gpu_codes_handoff
            and sys.platform == "linux"
            and platform.machine() == "x86_64"
            and isinstance(placement.get("tts_engine"), int)
            and placement.get("tts_engine") == placement.get("vocoder")
            and all(
                process.num_replicas == 1 and process.replica_devices is None
                for process in self.processes.values()
            )
        )

    def supports_uploaded_voice_references(self) -> bool:
        return True


EntryClass = MossTTSMoEPipelineConfig

Variants = {"default": MossTTSMoEPipelineConfig, "colocated": MossTTSMoEPipelineConfig}
