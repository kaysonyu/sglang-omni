# SPDX-License-Identifier: Apache-2.0
"""Revision 7 prompt and continuation contracts."""

import os
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoConfig, AutoTokenizer, ProcessorMixin

from sglang_omni.models.moss_tts.hf_loading import (
    load_moss_processor_class,
    moss_transformers_processor_compat,
)
from sglang_omni.models.moss_tts_moe.protocol import MoESpeechRequestAdapter
from sglang_omni.models.moss_tts_moe.request_builders import (
    MoERequestData,
    MoEStreamOutputBuilder,
    apply_prism_result,
    build_prism_request,
    preprocess_prism_payload,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.types import RequestOutput
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.serve.speech_service import SpeechRequestValidator


@pytest.fixture
def prism_service() -> MoESpeechRequestAdapter:
    return MoESpeechRequestAdapter(default_model="prism")


def test_native_speech_fields_reach_backend(
    prism_service: MoESpeechRequestAdapter,
) -> None:
    fields = {
        "script": [
            {"text": "hello", "local_instruction": {"Emotion": "calm"}},
            {"text": " "},
            {"text": "world"},
        ],
        "modality": "sing",
        "global_instruction": {"Language": "Czech", "Genre": "pop"},
        "global_tokens": 50,
        "references": {
            "audio10": {"vq_codes": [[1, 2]]},
            "audio2": {"vq_codes": [[3, 4]]},
        },
        "reference_attributes": {"timbre": "audio10", "prosody": "audio2"},
        "audio_prefix": {"vq_codes": [[5, 6]]},
    }
    lowered = prism_service.build_generate_request(prism_service.parse_request(fields))
    assert lowered.prompt == {
        "text": [
            {**segment, "local_instruction": segment.get("local_instruction", {})}
            for segment in fields["script"]
        ],
        "references": fields["references"],
    }
    for name in fields.keys() - {"script", "references"}:
        assert lowered.metadata["tts_params"][name] == fields[name]
    with pytest.raises(SpeechAPIError):
        SpeechRequestValidator(default_model="other").parse_request(fields)


@pytest.mark.parametrize(
    "field,value",
    [
        ("task_type", "Full VoiceClone"),
        ("language", "Chinese"),
        ("instructions", "{}"),
        ("token_count", 50),
    ],
)
def test_prism_rejects_obsolete_prompt_controls(
    prism_service: MoESpeechRequestAdapter, field: str, value: str | int
) -> None:
    with pytest.raises(SpeechAPIError, match="Use") as error:
        prism_service.parse_request({"input": "hello", field: value})
    assert error.value.param == field


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("attributes", [None, {}])
def test_reference_shortcuts_preserve_explicit_attributes(
    prism_service: MoESpeechRequestAdapter,
    named: bool,
    attributes: dict[str, str] | None,
) -> None:
    reference = {"vq_codes": [[1, 2]]}
    fields = {
        "input": "hello",
        "references": {"audio1": reference} if named else [reference],
    }
    if attributes is not None:
        fields["reference_attributes"] = attributes
    lowered = prism_service.build_generate_request(prism_service.parse_request(fields))
    expected = (
        {}
        if named or attributes is not None
        else {name: "audio1" for name in ("timbre", "accent", "prosody", "emotion")}
    )
    assert lowered.metadata["tts_params"]["reference_attributes"] == expected


@pytest.mark.parametrize("named", [True, False])
def test_prism_rejects_speaker_embeddings(
    prism_service: MoESpeechRequestAdapter, named: bool
) -> None:
    reference = {"speaker_embedding": [0.1, 0.2]}
    with pytest.raises(SpeechAPIError, match="not supported") as error:
        prism_service.parse_request(
            {
                "input": "hello",
                "references": {"audio1": reference} if named else [reference],
            }
        )
    assert error.value.status_code == 400
    assert error.value.param == (
        f"references.{'audio1' if named else '0'}.speaker_embedding"
    )


@pytest.mark.parametrize("references", [None, {}])
def test_prism_uploaded_voice_assigns_reference_attributes(
    prism_service: MoESpeechRequestAdapter,
    references: dict[str, str] | None,
) -> None:
    store = Mock()
    store.resolve_reference.return_value = SimpleNamespace(
        ref_audio="data:audio/wav;base64,UklGRg==",
        voice=SimpleNamespace(normalized_name="speaker", created_at=1, ref_text=None),
    )
    prism_service.voice_store = store
    lowered = prism_service.build_generate_request(
        prism_service.parse_request(
            {"input": "hello", "voice": "speaker", "references": references}
        )
    )
    assert "task_type" not in lowered.metadata["tts_params"]
    assert lowered.metadata["tts_params"]["reference_attributes"] == {
        name: "audio1" for name in ("timbre", "accent", "prosody", "emotion")
    }
    assert len(lowered.prompt["references"]) == 1


@pytest.mark.parametrize("field", ["references", "audio_prefix"])
def test_prism_references_enforce_media_policy(
    prism_service: MoESpeechRequestAdapter, field: str
) -> None:
    path = "/unavailable/reference.wav"
    with pytest.raises(SpeechAPIError) as error:
        prism_service.parse_request(
            {
                "script": "hello",
                field: {"audio1": path} if field == "references" else path,
            }
        )
    assert error.value.status_code == 400
    assert error.value.param == (
        "references.audio1.audio_path"
        if field == "references"
        else "audio_prefix.audio_path"
    )


@pytest.mark.parametrize(
    "fields,param",
    [
        ({"input": "hello", "script": "hello"}, "script"),
        ({"script": []}, "script"),
        ({"input": "hello", "global_tokens": True}, "global_tokens"),
        ({"input": "hello", "global_tokens": 0}, "global_tokens"),
    ],
)
def test_prism_rejects_invalid_prompt_fields(
    prism_service: MoESpeechRequestAdapter, fields: dict[str, object], param: str
) -> None:
    with pytest.raises(SpeechAPIError) as error:
        prism_service.parse_request(fields)
    assert error.value.status_code == 400
    assert error.value.param == param


@pytest.fixture(scope="module")
def native_prism_processor() -> ProcessorMixin:
    model_path = os.environ.get("MOSS_TTS_MOE_TEST_MODEL")
    if not model_path:
        pytest.skip("MOSS_TTS_MOE_TEST_MODEL is required for native prompt parity")
    with moss_transformers_processor_compat():
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        return load_moss_processor_class(model_path)(
            tokenizer=AutoTokenizer.from_pretrained(model_path, trust_remote_code=True),
            audio_tokenizer=None,
            model_config=config,
        )


def test_unseeded_request_is_seeded_before_rank_fanout(
    native_prism_processor: ProcessorMixin,
) -> None:
    """Independent rank builders must consume the same preprocessing-owned seed."""
    payload = preprocess_prism_payload(
        StagePayload(
            request_id="unseeded",
            data={},
            request=OmniRequest(
                inputs="Hello from every rank.", params={"max_new_tokens": 8}
            ),
        ),
        processor=native_prism_processor,
        reference_encoder=None,
    )
    seed = payload.data["generation_kwargs"]["seed"]
    assert isinstance(seed, int)
    model = SimpleNamespace(config=native_prism_processor.model_config)
    with mock.patch(
        "sglang_omni.models.moss_tts_moe.request_builders.new_moss_tts_sampling_seed",
        side_effect=AssertionError("Rank generated a new seed"),
    ):
        leader = build_prism_request(payload, model=model)
        follower = build_prism_request(payload, model=model)
    assert leader.sampling_seed == follower.sampling_seed


@pytest.mark.parametrize("kind", ["plain", "attributes", "local", "sing", "asmr"])
@pytest.mark.parametrize("prefix_frames", [0, 3])
def test_native_processor_request_parity(
    native_prism_processor: ProcessorMixin, kind: str, prefix_frames: int
) -> None:
    processor = native_prism_processor
    config = processor.model_config
    request = {"script": "Hello, welcome to the demonstration.", "global_tokens": 50}
    codes = torch.arange(4 * config.n_vq).reshape(4, config.n_vq)
    if kind == "attributes":
        request.update(
            references={"audio10": codes, "audio2": codes[:2]},
            reference_attributes={
                "timbre": "audio10",
                "accent": "audio10",
                "prosody": "audio2",
                "emotion": "none",
            },
            global_instruction={"Language": "Czech", "Speed": "slow"},
        )
    elif kind == "local":
        request["script"] = [
            {
                "text": "Hello.",
                "local_instruction": {"Emotion": "calm", "Speed": "slow"},
            },
            {"text": " "},
            {"text": "Welcome to the demonstration."},
        ]
    elif kind == "sing":
        request.update(
            modality="sing",
            global_instruction={"Genre": "pop", "Tempo": "slow", "Language": "English"},
        )
    elif kind == "asmr":
        request.update(
            global_instruction={"Applicable scenario": "ASMR", "Speed": "slow"},
            script=[
                {"text": "Hello.", "local_instruction": {"Loudness": "soft"}},
            ],
        )
    prefix = (
        torch.zeros(prefix_frames, config.n_vq, dtype=torch.long)
        if prefix_frames
        else None
    )
    service = MoESpeechRequestAdapter(default_model="prism")
    raw = {
        **request,
        "references": {
            name: {"vq_codes": value.tolist()}
            for name, value in request.get("references", {}).items()
        },
        "audio_prefix": {"vq_codes": prefix.tolist()} if prefix is not None else None,
    }
    generated = service.build_generate_request(service.parse_request(raw))
    prepared = preprocess_prism_payload(
        StagePayload(
            request_id="native",
            request=OmniRequest(
                inputs=generated.prompt,
                metadata=generated.metadata,
                params={"max_new_tokens": 16},
            ),
            data={},
        ),
        processor=processor,
        reference_encoder=None,
    )
    message = processor.build_user_message(request=request)
    conversations = (
        [[message]]
        if prefix is None
        else [[message, processor.build_assistant_message([prefix])]]
    )
    expected = processor(
        conversations, mode="generation" if prefix is None else "continuation"
    )
    for name, tensor in prepared.data["prism_inputs"].items():
        torch.testing.assert_close(tensor, expected[name][0], rtol=0, atol=0)


@pytest.mark.parametrize(
    "fields",
    [
        {"global_instruction": {"unknown": "value"}},
        {"reference_attributes": {"timbre": "audio2"}},
        {"script": [{"text": "hello", "local_instruction": {"Mood": "happy"}}]},
    ],
)
def test_native_processor_rejects_invalid_controls(
    native_prism_processor: ProcessorMixin, fields: dict[str, object]
) -> None:
    payload = StagePayload(
        request_id="invalid",
        request=OmniRequest(
            inputs={"script": "hello", **fields}, params={"max_new_tokens": 16}
        ),
        data={},
    )
    with pytest.raises(ValueError, match="Invalid MOSS-TTS MoE input"):
        preprocess_prism_payload(
            payload, processor=native_prism_processor, reference_encoder=None
        )


def test_continuation_stream_and_usage_exclude_prefix() -> None:
    prefix = torch.tensor([[1, 2], [3, 4]])
    frames = torch.tensor([[5, 6], [7, 8]])
    data = MoERequestData(
        prompt={"input_ids": torch.zeros(9, 3, dtype=torch.long)},
        req=SimpleNamespace(
            sampling_params=SimpleNamespace(stop_token_ids={9}),
            origin_input_ids=list(range(9)),
        ),
        audio_prefix_codes=prefix,
        output_codes=list(frames[:1]),
        stream_metadata={
            "stream": True,
            "n_vq": 2,
            "audio_prefix_frames": 2,
            "initial_codec_chunk_frames": 1,
        },
        stage_payload=StagePayload(
            request_id="prefix", request=OmniRequest(inputs="hello"), data={}
        ),
    )
    data.state.audio_prefix_frames = 2
    builder = MoEStreamOutputBuilder()
    first = builder("prefix", data, RequestOutput(request_id="prefix", data=1))[0]
    torch.testing.assert_close(first.data[:, 1:], torch.cat((prefix, frames[:1])))
    data.output_codes.append(frames[1])
    assert builder("prefix", data, RequestOutput(request_id="prefix", data=1)) == []
    last = builder.flush("prefix", data)[0]
    torch.testing.assert_close(last.data[:, 1:], frames[1:])
    result = apply_prism_result(data)
    assert result.data["completion_tokens"] == 2
    assert result.data["audio_prefix_frames"] == 2
    torch.testing.assert_close(result.data["audio_codes"], torch.cat((prefix, frames)))


@pytest.mark.parametrize(
    "reference_paths", [[], ["reference.wav"], ["one.wav", "two.wav"]]
)
def test_preprocess_preserves_benchmark_references_and_sampling(
    reference_paths: list[str],
    native_prism_processor: ProcessorMixin,
) -> None:
    codes = torch.zeros(1, native_prism_processor.model_config.n_vq, dtype=torch.long)
    processor = native_prism_processor
    original = processor.build_user_message
    processor.build_user_message = Mock(wraps=original)

    prepared = preprocess_prism_payload(
        StagePayload(
            request_id="test",
            request=OmniRequest(
                inputs={
                    "text": "hello",
                    "references": [{"audio": path} for path in reference_paths],
                },
                params={
                    "global_instruction": {"Speed": "slow"},
                    "max_new_tokens": 12,
                    "seed": 42,
                },
            ),
            data={},
        ),
        processor=processor,
        reference_encoder=SimpleNamespace(encode=lambda path: codes),
    )
    observed = processor.build_user_message.call_args.kwargs["request"]
    processor.build_user_message = original
    encoded = prepared.data["prism_inputs"]["input_ids"][
        prepared.data["prism_inputs"]["audio_role"].eq(1), 1:
    ]
    assert len(encoded) == len(reference_paths)
    for reference in encoded:
        torch.testing.assert_close(reference, codes[0])
    assert observed["script"] == "hello"
    assert observed["references"] == {
        f"audio{index}": path for index, path in enumerate(reference_paths, 1)
    }
    assert observed["global_instruction"] == {"Speed": "slow"}
    if reference_paths:
        assert observed["reference_attributes"] == {
            name: "audio1" for name in ("timbre", "accent", "prosody", "emotion")
        }
    generation = prepared.data["generation_kwargs"]
    assert (
        generation["audio_temperature"],
        generation["audio_top_p"],
        generation["audio_top_k"],
        generation["audio_repetition_penalty"],
    ) == (1.7, 0.8, 25, 1.0)
    assert generation["seed"] == 42
    config = SimpleNamespace(
        n_vq=2, audio_end_token_id=8, language_config=SimpleNamespace(vocab_size=16)
    )
    request = build_prism_request(prepared, model=SimpleNamespace(config=config))
    assert (
        list(request.req.origin_input_ids)
        == prepared.data["prism_inputs"]["input_ids"][:, 0].tolist()
    )
    assert request.max_new_tokens == 12
