# SPDX-License-Identifier: Apache-2.0
"""Batched generation and continuation prompt packing for MOSS-TTS MoE."""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Mapping

import torch
from transformers import PretrainedConfig, ProcessorMixin

SEQUENCE_TENSOR_DTYPES: dict[str, torch.dtype] = {
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
INTEGER_TENSOR_DTYPES = frozenset(
    {torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8}
)
SEQUENCE_TENSOR_NAMES = frozenset(
    {
        "audio_codes",
        "item_kind",
        "audio_role",
        "target_history_retention_mask",
        "successor_audio_mask",
        "successor_audio_codes",
    }
)


def decode_sequence_tensor(tensor_name: str, tensor_spec: object) -> torch.Tensor:
    """Materialize a sequence carrier tensor from an in-memory tensor or serialized spec."""
    if isinstance(tensor_spec, torch.Tensor):
        return tensor_spec.detach().cpu()
    elif not isinstance(tensor_spec, Mapping):
        raise ValueError(
            f"Invalid MOSS-TTS MoE input: {tensor_name} must be a tensor or tensor spec"
        )
    else:
        pass
    dtype_name = tensor_spec.get("dtype")
    shape_value = tensor_spec.get("shape")
    encoded_data = tensor_spec.get("data")
    if (
        not isinstance(dtype_name, str)
        or dtype_name not in SEQUENCE_TENSOR_DTYPES
        or not isinstance(shape_value, list)
        or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
            for dim in shape_value
        )
        or not isinstance(encoded_data, str)
    ):
        raise ValueError(
            f"Invalid MOSS-TTS MoE input: malformed tensor spec for {tensor_name}"
        )
    else:
        tensor_dtype = SEQUENCE_TENSOR_DTYPES[dtype_name]
        tensor_shape = [int(dim) for dim in shape_value]
    try:
        raw_bytes = base64.b64decode(encoded_data, validate=True)
    except binascii.Error as exc:
        raise ValueError(
            f"Invalid MOSS-TTS MoE input: invalid base64 data for {tensor_name}"
        ) from exc
    expected_bytes = (
        math.prod(tensor_shape) * torch.empty((), dtype=tensor_dtype).element_size()
    )
    if len(raw_bytes) != expected_bytes:
        raise ValueError(
            f"Invalid MOSS-TTS MoE input: {tensor_name} byte size {len(raw_bytes)} "
            f"does not match shape {tensor_shape}"
        )
    elif expected_bytes == 0:
        return torch.empty(tensor_shape, dtype=tensor_dtype)
    else:
        return (
            torch.frombuffer(bytearray(raw_bytes), dtype=tensor_dtype)
            .reshape(tensor_shape)
            .clone()
        )


def build_moss_tts_moe_sequence_prompt(
    model_config: PretrainedConfig,
    token_ids: list[int],
    multimodal_train_inputs: Mapping[str, object],
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """Build and validate a pretokenized generation or audio-token continuation prompt."""
    if not token_ids or any(
        isinstance(token_id, bool) or not isinstance(token_id, int)
        for token_id in token_ids
    ):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: input_ids must be a non-empty list of integers"
        )
    else:
        sequence_length = len(token_ids)
        text_token_ids = torch.tensor(token_ids, dtype=torch.long)

    text_vocab_size = int(model_config.language_config.vocab_size)
    if bool(((text_token_ids < 0) | (text_token_ids >= text_vocab_size)).any()):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: input_ids contain a token outside the text vocabulary"
        )
    else:
        pass

    version = multimodal_train_inputs.get("version", 1)
    raw_tensors = multimodal_train_inputs.get("tensors")
    if (
        isinstance(version, bool)
        or version != 1
        or not isinstance(raw_tensors, Mapping)
        or not raw_tensors
    ):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: multimodal_train_inputs requires version=1 and tensors"
        )
    else:
        pass

    unknown_names = set(raw_tensors) - SEQUENCE_TENSOR_NAMES
    if unknown_names:
        raise ValueError(
            "Invalid MOSS-TTS MoE input: unknown multimodal_train_inputs tensors: "
            + ", ".join(sorted(unknown_names))
        )
    else:
        pass

    missing_names = {"audio_codes", "item_kind", "audio_role"} - set(raw_tensors)
    if missing_names:
        raise ValueError(
            "Invalid MOSS-TTS MoE input: missing multimodal_train_inputs tensors: "
            + ", ".join(sorted(missing_names))
        )
    else:
        pass

    codebook_count = int(model_config.n_vq)
    raw_audio_codes = decode_sequence_tensor("audio_codes", raw_tensors["audio_codes"])
    if raw_audio_codes.dtype not in INTEGER_TENSOR_DTYPES or tuple(
        raw_audio_codes.shape
    ) != (sequence_length, codebook_count):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio_codes must be an integer tensor of shape "
            f"[{sequence_length}, {codebook_count}]"
        )
    else:
        audio_codes = raw_audio_codes.to(dtype=torch.long)

    speech_vocab_size = int(model_config.speech_vocab_size)
    if bool(((audio_codes < 0) | (audio_codes >= speech_vocab_size)).any()):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio_codes contain a token outside speech_vocab_size"
        )
    else:
        pass

    raw_item_kind = decode_sequence_tensor("item_kind", raw_tensors["item_kind"])
    raw_audio_role = decode_sequence_tensor("audio_role", raw_tensors["audio_role"])
    if (
        raw_item_kind.dtype not in INTEGER_TENSOR_DTYPES
        or tuple(raw_item_kind.shape) != (sequence_length,)
        or raw_audio_role.dtype not in INTEGER_TENSOR_DTYPES
        or tuple(raw_audio_role.shape) != (sequence_length,)
    ):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: item_kind and audio_role must be 1D integer tensors "
            f"matching input_ids length {sequence_length}"
        )
    else:
        item_kind = raw_item_kind.to(dtype=torch.long)
        audio_role = raw_audio_role.to(dtype=torch.long)

    if bool(((item_kind != 0) & (item_kind != 1)).any()):
        raise ValueError("Invalid MOSS-TTS MoE input: item_kind values must be 0 or 1")
    else:
        is_text = item_kind.eq(0)
        is_audio = item_kind.eq(1)

    if bool(audio_role[is_text].ne(0).any()) or bool(audio_codes[is_text].ne(0).any()):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: text rows require audio_role=0 and zero audio_codes"
        )
    elif bool(((audio_role[is_audio] != 1) & (audio_role[is_audio] != 2)).any()):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio rows require audio_role in {1, 2}"
        )
    elif bool(text_token_ids[is_audio].ne(int(model_config.text_pad_idx)).any()):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio rows must carry text_pad_idx in input_ids"
        )
    elif bool(is_audio[0]):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio rows must follow an audio_start_token_id anchor"
        )
    else:
        pass

    audio_start_id = int(model_config.audio_start_token_id)
    audio_transitions = is_text[:-1] & is_audio[1:]
    if bool(text_token_ids[:-1][audio_transitions].ne(audio_start_id).any()):
        raise ValueError(
            "Invalid MOSS-TTS MoE input: audio segments must immediately follow audio_start_token_id"
        )
    else:
        pass

    is_target = audio_role.eq(2)
    if not bool(is_target.any()):
        if not bool(is_text[-1]) or int(text_token_ids[-1].item()) != audio_start_id:
            raise ValueError(
                "Invalid MOSS-TTS MoE input: prompt sequence without target audio prefix "
                "must end at audio_start_token_id"
            )
        else:
            audio_prefix_codes = None
    else:
        target_positions = is_target.nonzero(as_tuple=False).flatten()
        first_target_index = int(target_positions[0].item())
        if (
            first_target_index < 1
            or int(target_positions.numel()) != sequence_length - first_target_index
        ):
            raise ValueError(
                "Invalid MOSS-TTS MoE input: target audio prefix must form a contiguous suffix"
            )
        else:
            anchor_index = first_target_index - 1
        if (
            not bool(is_text[anchor_index])
            or int(text_token_ids[anchor_index].item()) != audio_start_id
        ):
            raise ValueError(
                "Invalid MOSS-TTS MoE input: target audio prefix must follow audio_start_token_id"
            )
        else:
            audio_prefix_codes = audio_codes[first_target_index:].clone()

    expected_retention = torch.ones((sequence_length, codebook_count), dtype=torch.bool)
    if audio_prefix_codes is not None:
        target_channel_mask = torch.zeros(codebook_count, dtype=torch.bool)
        target_channel_mask[
            [channel - 1 for channel in model_config.prism_input_rvq_channels]
        ] = True
        expected_retention[is_target] = target_channel_mask
    else:
        pass

    if "target_history_retention_mask" in raw_tensors:
        supplied_retention = decode_sequence_tensor(
            "target_history_retention_mask",
            raw_tensors["target_history_retention_mask"],
        )
        if (
            supplied_retention.dtype != torch.bool
            or tuple(supplied_retention.shape) != (sequence_length, codebook_count)
            or not torch.equal(supplied_retention, expected_retention)
        ):
            raise ValueError(
                "Invalid MOSS-TTS MoE input: target_history_retention_mask disagrees with carrier"
            )
        else:
            pass
    else:
        pass

    expected_successor_mask = torch.cat(
        (is_audio[1:], torch.zeros(1, dtype=torch.bool))
    )
    expected_successor_codes = torch.zeros(
        (sequence_length, codebook_count), dtype=torch.long
    )
    edge_positions = expected_successor_mask.nonzero(as_tuple=False).flatten()
    if edge_positions.numel() > 0:
        expected_successor_codes[edge_positions] = audio_codes[edge_positions + 1]
    else:
        pass

    if "successor_audio_mask" in raw_tensors:
        supplied_mask = decode_sequence_tensor(
            "successor_audio_mask", raw_tensors["successor_audio_mask"]
        )
        if (
            supplied_mask.dtype != torch.bool
            or tuple(supplied_mask.shape) != (sequence_length,)
            or not torch.equal(supplied_mask, expected_successor_mask)
        ):
            raise ValueError(
                "Invalid MOSS-TTS MoE input: successor_audio_mask disagrees with carrier"
            )
        else:
            pass
    else:
        pass

    if "successor_audio_codes" in raw_tensors:
        supplied_codes = decode_sequence_tensor(
            "successor_audio_codes", raw_tensors["successor_audio_codes"]
        )
        if (
            supplied_codes.dtype not in INTEGER_TENSOR_DTYPES
            or tuple(supplied_codes.shape) != (sequence_length, codebook_count)
            or not torch.equal(
                supplied_codes.to(dtype=torch.long), expected_successor_codes
            )
        ):
            raise ValueError(
                "Invalid MOSS-TTS MoE input: successor_audio_codes disagree with carrier"
            )
        else:
            pass
    else:
        pass

    prompt = {
        "input_ids": torch.cat((text_token_ids.unsqueeze(1), audio_codes), dim=1),
        "attention_mask": torch.ones(sequence_length, dtype=torch.bool),
        "position_ids": torch.arange(sequence_length, dtype=torch.long),
        "item_kind": item_kind,
        "audio_role": audio_role,
        "target_history_retention_mask": expected_retention,
        "successor_audio_mask": expected_successor_mask,
        "successor_audio_codes": expected_successor_codes,
    }
    return prompt, audio_prefix_codes


def build_moss_tts_moe_prompt(
    processor: ProcessorMixin,
    message: dict[str, object],
    audio_prefix_codes: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Pack a generation prompt without allocating tensors for individual tokens."""
    message = processor._normalize_user(message)  # noqa: leading-underscore
    references = message["audio_codes_list"]
    content = processor._replace_placeholders(  # noqa: leading-underscore
        message["content"], references, role="user"
    )
    content = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        chat_template=processor.chat_template,
        add_generation_prompt=True,
        tokenize=False,
    )
    config = processor.model_config
    tokens = torch.tensor(
        processor.tokenizer.encode(content, add_special_tokens=False)
        + [config.audio_start_token_id],
        dtype=torch.long,
    )
    count = tokens.numel()
    rows = torch.zeros(count, config.n_vq + 1, dtype=torch.long)
    rows[:, 0] = tokens
    kinds = torch.zeros(count, dtype=torch.long)
    successors = torch.zeros(count, config.n_vq, dtype=torch.long)
    successor_mask = torch.zeros(count, dtype=torch.bool)
    if references:
        codes = torch.cat(references)
        audio_rows = (tokens == config.audio_user_slot_token_id).nonzero().flatten()
        rows[audio_rows, 0] = config.text_pad_idx
        rows[audio_rows, 1:] = codes
        kinds[audio_rows] = 1
        # note (Zhang Yiyang): Each reference frame conditions its preceding row.
        successors[audio_rows - 1] = codes
        successor_mask[audio_rows - 1] = True
    else:
        pass
    prompt = {
        "input_ids": rows,
        "attention_mask": torch.ones(count, dtype=torch.bool),
        "position_ids": torch.arange(count),
        "item_kind": kinds,
        "audio_role": kinds.clone(),
        "target_history_retention_mask": torch.ones(
            count, config.n_vq, dtype=torch.bool
        ),
        "successor_audio_mask": successor_mask,
        "successor_audio_codes": successors,
    }
    if audio_prefix_codes is not None:
        prefix_frames = len(audio_prefix_codes)
        prefix_retention = torch.zeros(prefix_frames, config.n_vq, dtype=torch.bool)
        prefix_retention[
            :, [channel - 1 for channel in config.prism_input_rvq_channels]
        ] = True
        prompt["input_ids"] = torch.cat(
            (
                rows,
                torch.cat(
                    (
                        torch.full((prefix_frames, 1), config.text_pad_idx),
                        audio_prefix_codes,
                    ),
                    dim=1,
                ),
            )
        )
        prompt["item_kind"] = torch.cat(
            (kinds, torch.ones(prefix_frames, dtype=torch.long))
        )
        prompt["audio_role"] = torch.cat(
            (kinds, torch.full((prefix_frames,), 2, dtype=torch.long))
        )
        prompt["target_history_retention_mask"] = torch.cat(
            (
                prompt["target_history_retention_mask"],
                prefix_retention,
            )
        )
        # note (Zhang Yiyang): The anchor predicts the first prefix frame; only its last row has no known successor.
        prompt["successor_audio_mask"][-1] = True
        prompt["successor_audio_codes"][-1] = audio_prefix_codes[0]
        prefix_successors = torch.zeros_like(audio_prefix_codes)
        prefix_successors[:-1] = audio_prefix_codes[1:]
        prompt["successor_audio_codes"] = torch.cat((successors, prefix_successors))
        prompt["successor_audio_mask"] = torch.cat(
            (successor_mask, torch.ones(prefix_frames, dtype=torch.bool))
        )
        prompt["successor_audio_mask"][-1] = False
        prompt["attention_mask"] = torch.ones(count + prefix_frames, dtype=torch.bool)
        prompt["position_ids"] = torch.arange(count + prefix_frames)
    else:
        pass
    return prompt
