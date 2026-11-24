# SPDX-License-Identifier: Apache-2.0
"""Batched generation and continuation prompt packing for MOSS-TTS MoE."""

import torch
from transformers import ProcessorMixin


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
