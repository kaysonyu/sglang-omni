# SPDX-License-Identifier: Apache-2.0
"""Revision 7 prompt and continuation contracts."""

import base64
import json
import os
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from transformers import AutoConfig, AutoTokenizer, ProcessorMixin

from sglang_omni.models.moss_tts.hf_loading import (
    load_moss_processor_class,
    moss_transformers_processor_compat,
)
from sglang_omni.models.moss_tts_local.payload_types import MossTTSLocalState
from sglang_omni.models.moss_tts_moe.prompt import build_moss_tts_moe_prompt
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


def make_stub_prism_processor() -> SimpleNamespace:
    model_config = SimpleNamespace(
        n_vq=2,
        text_pad_idx=0,
        audio_start_token_id=10,
        audio_end_token_id=11,
        audio_user_slot_token_id=12,
        audio_assistant_gen_slot_token_id=13,
        speech_vocab_size=64,
        prism_input_rvq_channels=(1,),
        language_config=SimpleNamespace(vocab_size=32),
    )

    def validate_codes(codes: torch.Tensor) -> torch.Tensor:
        if (
            not isinstance(codes, torch.Tensor)
            or codes.dtype not in (torch.int32, torch.int64)
            or codes.ndim != 2
            or codes.shape[0] == 0
            or codes.shape[1] != model_config.n_vq
        ):
            raise ValueError("audio codes must have shape [T, n_vq] with integer dtype")
        if bool(((codes < 0) | (codes >= model_config.speech_vocab_size)).any()):
            raise ValueError("audio codes outside speech_vocab_size")
        return codes.to(dtype=torch.long)

    def build_user_message(*, request: dict[str, object]) -> dict[str, object]:
        script = request.get("script")
        if not isinstance(script, str) or not script.strip():
            raise ValueError("script is required")
        references = request.get("references") or {}
        assert isinstance(references, dict)
        audio_list = list(references.values())
        placeholders = "".join("<|audio|>" for _ in audio_list)
        return {
            "role": "user",
            "content": f"{placeholders}{script}",
            "audio_codes_list": audio_list,
        }

    def replace_placeholders(
        content: str, references: list[torch.Tensor], *, role: str
    ) -> str:
        assert role == "user"
        pieces = iter(references)
        while "<|audio|>" in content:
            codes = next(pieces)
            slots = " ".join(["U"] * len(codes))
            content = content.replace("<|audio|>", f"S {slots} E ", 1)
        return content

    token_table = {"S": 10, "E": 11, "U": 12}

    def encode_text(content: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [token_table.get(piece, 4) for piece in content.split()]

    return SimpleNamespace(
        model_config=model_config,
        chat_template="stub",
        tokenizer=SimpleNamespace(
            apply_chat_template=lambda messages, **kwargs: messages[0]["content"],
            encode=encode_text,
        ),
        build_user_message=build_user_message,
        _normalize_user=lambda message: message,
        _replace_placeholders=replace_placeholders,
        _validate_input_audio_codes=validate_codes,
    )


def serialize_tensor(tensor: torch.Tensor, dtype_name: str) -> dict[str, object]:
    numpy_dtype = getattr(np, dtype_name)
    raw = tensor.detach().cpu().numpy().astype(numpy_dtype, copy=False).tobytes()
    return {
        "dtype": dtype_name,
        "shape": list(tensor.shape),
        "data": base64.b64encode(raw).decode("ascii"),
    }


@pytest.mark.parametrize(
    "prefix_input",
    [
        [[5, 6], [7, 8]],
        {"vq_codes": [[5, 6], [7, 8]]},
    ],
)
def test_rollout_prompt_audio_prefix_and_raw_token_matrix(
    prism_service: MoESpeechRequestAdapter,
    prefix_input: object,
) -> None:
    """POST /generate prompt dicts and /v1/audio/speech accept direct audio token prefixes."""
    parsed = prism_service.parse_request(
        {"script": "hello world", "audio_prefix": prefix_input}
    )
    lowered = prism_service.build_generate_request(parsed)
    assert lowered.metadata["tts_params"]["audio_prefix"] == {
        "vq_codes": [[5, 6], [7, 8]]
    }

    processor = make_stub_prism_processor()
    rollout_payload = StagePayload(
        request_id="rollout-prefix",
        request=OmniRequest(
            inputs={
                "script": "hello world",
                "references": {"audio1": [[1, 2]]},
                "reference_attributes": {"timbre": "audio1"},
                "audio_prefix": prefix_input,
            },
            params={"max_new_tokens": 8, "return_audio_codes": True},
        ),
        data={},
    )
    prepared = preprocess_prism_payload(
        rollout_payload, processor=processor, reference_encoder=None
    )
    prompt = prepared.data["prism_inputs"]
    assert prepared.data["audio_prefix_frames"] == 2
    assert prepared.data["return_audio_codes"] is True
    torch.testing.assert_close(
        prepared.data["audio_prefix_codes"],
        torch.tensor([[5, 6], [7, 8]], dtype=torch.long),
    )
    assert prompt["audio_role"][-3:].tolist() == [0, 2, 2]
    assert prompt["input_ids"][-2:, 1:].tolist() == [[5, 6], [7, 8]]
    assert prompt["successor_audio_mask"][-3:].tolist() == [True, True, False]
    assert prompt["successor_audio_codes"][-3:].tolist() == [[5, 6], [7, 8], [0, 0]]


@pytest.mark.parametrize(
    "invalid_prefix",
    [
        [],
        [[]],
        [[True, False]],
        [[1], [1, 2]],
        {"vq_codes": [[True, False]]},
        123,
    ],
)
def test_prism_rejects_malformed_audio_prefix_tokens(
    prism_service: MoESpeechRequestAdapter,
    invalid_prefix: object,
) -> None:
    with pytest.raises(SpeechAPIError) as error:
        prism_service.parse_request({"script": "hello", "audio_prefix": invalid_prefix})
    assert error.value.status_code == 400
    assert error.value.param in ("audio_prefix", "audio_prefix.vq_codes")


def test_sequence_continuation_roundtrip_and_validation() -> None:
    """Pretokenized sequence continuation reconstructs exact prompt carriers and rejects bad layouts."""
    processor = make_stub_prism_processor()
    prefix = torch.tensor([[9, 10], [11, 12]], dtype=torch.long)
    reference = torch.tensor([[3, 4]], dtype=torch.long)
    message = processor.build_user_message(
        request={"script": "hello world", "references": {"audio1": reference}}
    )
    expected_prompt = build_moss_tts_moe_prompt(processor, message, prefix)

    token_ids = expected_prompt["input_ids"][:, 0].tolist()
    bundle = {
        "version": 1,
        "tensors": {
            "audio_codes": serialize_tensor(
                expected_prompt["input_ids"][:, 1:], "int64"
            ),
            "item_kind": serialize_tensor(expected_prompt["item_kind"], "int64"),
            "audio_role": serialize_tensor(expected_prompt["audio_role"], "int64"),
        },
    }
    prepared = preprocess_prism_payload(
        StagePayload(
            request_id="seq-cont",
            request=OmniRequest(
                inputs={"input_ids": token_ids, "multimodal_train_inputs": bundle},
                params={"max_new_tokens": 6},
            ),
            data={},
        ),
        processor=processor,
        reference_encoder=None,
    )
    assert prepared.data["audio_prefix_frames"] == 2
    torch.testing.assert_close(prepared.data["audio_prefix_codes"], prefix)
    for key, expected_tensor in expected_prompt.items():
        torch.testing.assert_close(
            prepared.data["prism_inputs"][key], expected_tensor, rtol=0, atol=0
        )

    broken_role = expected_prompt["audio_role"].clone()
    broken_role[-2] = 0
    bad_role_bundle = {
        "version": 1,
        "tensors": {
            **bundle["tensors"],
            "audio_role": serialize_tensor(broken_role, "int64"),
        },
    }
    with pytest.raises(ValueError, match="Invalid MOSS-TTS MoE input"):
        preprocess_prism_payload(
            StagePayload(
                request_id="bad-role",
                request=OmniRequest(
                    inputs={
                        "input_ids": token_ids,
                        "multimodal_train_inputs": bad_role_bundle,
                    },
                    params={"max_new_tokens": 6},
                ),
                data={},
            ),
            processor=processor,
            reference_encoder=None,
        )

    with pytest.raises(ValueError, match="multimodal_train_inputs"):
        preprocess_prism_payload(
            StagePayload(
                request_id="bare-ids",
                request=OmniRequest(inputs=token_ids, params={"max_new_tokens": 6}),
                data={},
            ),
            processor=processor,
            reference_encoder=None,
        )


def test_continuation_immediate_stop_and_returned_audio_codes() -> None:
    """A continuation stopping at zero new frames succeeds and records prefix rows in RL replay."""
    processor = make_stub_prism_processor()
    prefix = torch.tensor([[5, 6], [7, 8]], dtype=torch.long)
    message = processor.build_user_message(request={"script": "hello"})
    packed_prompt = build_moss_tts_moe_prompt(processor, message, prefix)
    prompt_len = len(packed_prompt["input_ids"])
    identity = {
        "policy_family": "moss_tts_prism",
        "architecture": "MOSS-TTS-Prism",
        "n_vq": 2,
        "audio_vocab_size": 64,
        "sample_rate": 24000,
    }

    zero_frame_data = MoERequestData(
        prompt=packed_prompt,
        req=SimpleNamespace(
            sampling_params=SimpleNamespace(stop_token_ids={11}),
            origin_input_ids=packed_prompt["input_ids"][:, 0].tolist(),
        ),
        audio_prefix_codes=prefix,
        output_codes=[],
        code_logprobs=[],
        stop_probabilities=[torch.tensor(0.8)],
        stop_actions=[torch.tensor(1)],
        stop_logprobs=[torch.tensor(0.8).log()],
        routed_experts=[torch.ones((prompt_len, 2, 2), dtype=torch.uint8)],
        moe_layers=(1, 3),
        stop_sampling=True,
        finish_reason="stop",
        weight_version="v1",
        admission_weight_version="v1",
        model_identity=identity,
        stage_payload=StagePayload(
            request_id="zero-stop",
            request=OmniRequest(inputs="hello", params={"return_audio": True}),
            data={},
        ),
    )
    zero_frame_data.state.audio_prefix_frames = 2
    zero_frame_data.state.return_audio_codes = True
    zero_frame_data.state.return_logprob = True
    zero_frame_data.state.return_omni_rollout = True
    zero_frame_data.state.generation_kwargs = {
        "audio_temperature": 1.0,
        "audio_top_p": 1.0,
        "audio_top_k": -1,
        "audio_repetition_penalty": 1.0,
    }
    zero_result = apply_prism_result(zero_frame_data)
    assert zero_result.data.get("completion_tokens", 0) == 0
    assert MossTTSLocalState.from_dict(zero_result.data).completion_tokens == 0
    assert zero_result.data["prompt_tokens"] == prompt_len
    assert zero_result.data["output_audio_codes"] == []
    assert zero_result.data["audio_codes"].shape == (0, 2)
    trace = json.loads(zero_result.data["omni_rollout"])
    assert trace["finish_reason"] == "stop"
    assert trace["action_streams"][0]["actions"] == []
    assert trace["action_streams"][1]["actions"] == [1]
    assert trace["replay_inputs"]["audio_role"][-2:] == [2, 2]
    assert trace["routed_experts"]["shape"] == [prompt_len, 2, 2]

    infer_zero_data = MoERequestData(
        prompt=packed_prompt,
        req=SimpleNamespace(
            sampling_params=SimpleNamespace(stop_token_ids={11}),
            origin_input_ids=packed_prompt["input_ids"][:, 0].tolist(),
        ),
        audio_prefix_codes=prefix,
        output_codes=[],
        finish_reason="stop",
        stage_payload=StagePayload(
            request_id="infer-zero-stop",
            request=OmniRequest(inputs="hello", params={"return_audio": True}),
            data={},
        ),
    )
    infer_zero_data.state.audio_prefix_frames = 2
    infer_zero_result = apply_prism_result(infer_zero_data)
    assert infer_zero_result.data.get("completion_tokens", 0) == 0
    assert MossTTSLocalState.from_dict(infer_zero_result.data).completion_tokens == 0
    assert infer_zero_result.data["audio_codes"].shape == (0, 2)

    continued_frames = [torch.tensor([15, 16]), torch.tensor([17, 18])]
    continued_data = MoERequestData(
        prompt=packed_prompt,
        req=SimpleNamespace(
            sampling_params=SimpleNamespace(stop_token_ids={11}),
            origin_input_ids=packed_prompt["input_ids"][:, 0].tolist(),
        ),
        audio_prefix_codes=prefix,
        output_codes=continued_frames,
        finish_reason="stop",
        stage_payload=StagePayload(
            request_id="continued",
            request=OmniRequest(inputs="hello", params={"return_audio": True}),
            data={},
        ),
    )
    continued_data.state.audio_prefix_frames = 2
    continued_data.state.return_audio_codes = True
    continued_result = apply_prism_result(continued_data)
    assert continued_result.data["output_audio_codes"] == [[15, 16], [17, 18]]
    torch.testing.assert_close(
        continued_result.data["audio_codes"],
        torch.tensor([[5, 6], [7, 8], [15, 16], [17, 18]]),
    )
