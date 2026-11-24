# SPDX-License-Identifier: Apache-2.0
"""Revision 7 speech requests and serving adaptation for MOSS-TTS MoE."""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from sglang_omni.serve.protocol import (
    CreateSpeechBatchRequest,
    CreateSpeechRequest,
    SpeechReference,
    SpeechStreamSessionConfig,
)
from sglang_omni.serve.speech_errors import bad_request
from sglang_omni.serve.speech_service import (
    PreparedSpeechReferences,
    ReferenceCacheKey,
    SpeechReferenceDescriptor,
    SpeechRequestUpdates,
    SpeechRequestValidator,
    TTSParams,
    freeze_reference_value,
    reference_descriptors_from_request,
    validate_positive_int,
)
from sglang_omni.serve.speech_voices import UploadedVoiceReference
from sglang_omni.utils.json import JsonValue


class MoESpeechScriptSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    local_instruction: dict[str, str | None] = Field(default_factory=dict)


class MoESpeechControls(BaseModel):
    references: list[SpeechReference] | dict[str, SpeechReference | str] | None = None
    modality: Literal["speech", "sing"] | None = None
    reference_attributes: (
        dict[Literal["timbre", "accent", "prosody", "emotion"], str] | None
    ) = None
    global_instruction: dict[str, str | None] | None = None
    global_tokens: int | None = None


class MoESpeechPromptFields(MoESpeechControls):
    script: str | list[MoESpeechScriptSegment] | None = None
    audio_prefix: SpeechReference | str | None = None


class MoESpeechRequest(MoESpeechPromptFields, CreateSpeechRequest):
    input: str | None = None


class MoESpeechBatchRequest(MoESpeechPromptFields, CreateSpeechBatchRequest):
    pass


class MoESpeechStreamSessionConfig(MoESpeechControls, SpeechStreamSessionConfig):
    pass


class MoETTSParams(TTSParams, total=False):
    audio_prefix: SpeechReferenceDescriptor | str
    modality: str
    reference_attributes: dict[str, str]
    global_instruction: dict[str, str | None]
    global_tokens: int | None


class MoESpeechRequestUpdates(SpeechRequestUpdates, total=False):
    audio_prefix: SpeechReference


class MoESpeechRequestAdapter(SpeechRequestValidator):
    request_schema = MoESpeechRequest
    batch_request_schema = MoESpeechBatchRequest
    stream_session_schema = MoESpeechStreamSessionConfig

    def validate_raw_payload(self, payload: Mapping[str, object]) -> None:
        super().validate_raw_payload(payload)
        global_tokens = payload.get("global_tokens")
        if global_tokens is not None and (
            isinstance(global_tokens, bool) or not isinstance(global_tokens, int)
        ):
            raise bad_request("global_tokens must be an integer", param="global_tokens")
        else:
            pass

    def validate_prompt_fields(
        self, request: MoESpeechRequest | MoESpeechBatchRequest
    ) -> None:
        for old, value, new in (
            ("task_type", request.task_type, "modality and reference_attributes"),
            ("language", request.language, "global_instruction.Language"),
            ("instructions", request.instructions, "global_instruction"),
            ("token_count", request.token_count, "global_tokens"),
            ("duration_tokens", request.duration_tokens, "global_tokens"),
        ):
            if value is not None:
                raise bad_request(
                    f"Use {new} instead of {old} for this model", param=old
                )
            else:
                pass
        if isinstance(request.references, dict) and request.ref_audio is not None:
            raise bad_request(
                "Use either named references or ref_audio", param="references"
            )
        else:
            pass
        validate_positive_int(request.global_tokens, param="global_tokens")

    def validate_prompt(self, request: MoESpeechRequest) -> None:
        self.validate_prompt_fields(request)
        if request.script is not None:
            if request.input is not None:
                raise bad_request("Use either script or input", param="script")
            else:
                pass
            text = (
                "".join(segment.text for segment in request.script)
                if isinstance(request.script, list)
                else request.script
            )
            self.validate_input_text(text, param="script")
        else:
            self.validate_input_text(request.input)

    def validate_batch_defaults(self, batch: MoESpeechBatchRequest) -> None:
        self.validate_prompt_fields(batch)
        super().validate_batch_defaults(batch)

    def validate_speaker_embedding(
        self,
        request: MoESpeechRequest | MoESpeechBatchRequest,
        *,
        task_type: str | None,
    ) -> None:
        if isinstance(request.references, dict):
            for name, reference in request.references.items():
                if (
                    isinstance(reference, SpeechReference)
                    and reference.speaker_embedding is not None
                ):
                    raise bad_request(
                        "speaker_embedding is not supported by this model",
                        param=f"references.{name}.speaker_embedding",
                    )
                else:
                    pass
        else:
            super().validate_speaker_embedding(request, task_type=task_type)

    def prepare_reference_fields(
        self, request: MoESpeechRequest
    ) -> PreparedSpeechReferences:
        if isinstance(request.references, dict) and request.references:
            references = {
                name: self.normalize_speech_reference(
                    reference, param=f"references.{name}"
                )
                for name, reference in request.references.items()
            }
            prepared = PreparedSpeechReferences(
                request_updates={"references": references},
                reference_descriptors={
                    name: reference.model_dump(exclude_none=True)
                    for name, reference in references.items()
                },
            )
        else:
            prepared = super().prepare_reference_fields(request)

        updates: MoESpeechRequestUpdates = {**prepared.request_updates}
        updates.pop("task_type", None)
        descriptors = prepared.reference_descriptors
        if isinstance(request.references, dict) and not request.references:
            updates["references"] = {}
            descriptors = {"audio1": descriptors[0]} if descriptors else {}
        else:
            pass
        if request.audio_prefix is not None:
            updates["audio_prefix"] = self.normalize_speech_reference(
                request.audio_prefix, param="audio_prefix"
            )
        else:
            pass
        return PreparedSpeechReferences(
            request_updates=updates,
            reference_descriptors=descriptors,
            uploaded_voice=prepared.uploaded_voice,
        )

    def build_tts_params(
        self,
        request: MoESpeechRequest,
        *,
        uploaded_voice: UploadedVoiceReference | None = None,
    ) -> MoETTSParams:
        tts_params: MoETTSParams = {
            **super().build_tts_params(request, uploaded_voice=uploaded_voice),
            "modality": request.modality or "speech",
            "global_instruction": request.global_instruction or {},
            "global_tokens": request.global_tokens,
        }
        tts_params.pop("task_type", None)
        if request.reference_attributes is not None:
            tts_params["reference_attributes"] = request.reference_attributes
        elif (
            (isinstance(request.references, list) and request.references)
            or request.ref_audio is not None
            or uploaded_voice is not None
        ):
            tts_params["reference_attributes"] = {
                name: "audio1" for name in ("timbre", "accent", "prosody", "emotion")
            }
        else:
            tts_params["reference_attributes"] = {}
        if request.audio_prefix is not None:
            tts_params["audio_prefix"] = (
                request.audio_prefix.model_dump(exclude_none=True)
                if isinstance(request.audio_prefix, SpeechReference)
                else request.audio_prefix
            )
        else:
            pass
        return tts_params

    def build_speech_prompt(
        self,
        request: MoESpeechRequest,
        reference_descriptors: (
            list[SpeechReferenceDescriptor]
            | dict[str, SpeechReferenceDescriptor]
            | None
        ),
    ) -> str | dict[str, JsonValue]:
        if reference_descriptors is None:
            if isinstance(request.references, dict):
                reference_descriptors = {
                    name: (
                        SpeechReference(audio_path=reference)
                        if isinstance(reference, str)
                        else reference
                    ).model_dump(exclude_none=True)
                    for name, reference in request.references.items()
                }
            else:
                reference_descriptors = reference_descriptors_from_request(request)
        else:
            pass
        script = request.script if request.script is not None else request.input
        if isinstance(script, list):
            return {
                "text": [segment.model_dump(exclude_none=True) for segment in script],
                "references": reference_descriptors,
            }
        elif reference_descriptors:
            return {"text": script, "references": reference_descriptors}
        else:
            return script

    def batch_reference_cache_key(self, request: MoESpeechRequest) -> ReferenceCacheKey:
        return (
            *super().batch_reference_cache_key(request),
            freeze_reference_value(
                request.model_dump(mode="json", include={"audio_prefix"})[
                    "audio_prefix"
                ]
            ),
        )
