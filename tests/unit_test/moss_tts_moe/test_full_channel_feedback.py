# SPDX-License-Identifier: Apache-2.0
"""The MoE checkpoint conditions on all twenty-four RVQ channels."""

import pytest
import torch
from torch.nn import functional as F

from sglang_omni.models.moss_tts_moe.embedding_kernels import (
    feedback_embeddings,
    input_embeddings,
)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("decode_target", [False, True])
@pytest.mark.parametrize("batch", [1, 13, 64])
def test_all_rvq_channels_preserve_rounded_input_sum(batch, decode_target):
    generator = torch.Generator(device="cuda").manual_seed(42)
    vocab, width, channels = 32, 2048, 24
    text_weight = torch.randn(
        vocab, width, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    audio_weights = tuple(torch.randn_like(text_weight) for _ in range(channels))
    rows = torch.randint(
        vocab, (batch, channels + 1), device="cuda", generator=generator
    )
    kinds = torch.ones(batch, device="cuda", dtype=torch.long)
    roles = torch.full((batch,), 2, device="cuda", dtype=torch.long)
    retention = torch.ones(batch, channels, device="cuda", dtype=torch.bool)
    if not decode_target:
        kinds[::3] = 0
        roles[1::3] = 1
        retention[2::3, ::2] = False
    else:
        pass
    text_mask = (kinds == 0) & (rows[:, 0] != 0)
    expected = (
        F.embedding(rows[:, 0].masked_fill(~text_mask, 0), text_weight)
        * text_mask[:, None]
    )
    for channel, weight in enumerate(audio_weights):
        mask = (kinds != 0) & ((roles != 2) | retention[:, channel])
        expected = (
            expected
            + F.embedding(rows[:, channel + 1].masked_fill(~mask, 0), weight)
            * mask[:, None]
        )
    actual = input_embeddings(
        rows,
        kinds,
        roles,
        retention,
        text_weight,
        audio_weights,
        0,
        tuple(range(1, 25)),
        decode_target=decode_target,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # note (Zhang Yiyang): The highest channel must contribute in both input and feedback paths.
    codes = rows[:, 1:]
    mask = torch.ones(batch, device="cuda", dtype=torch.bool)
    actual_feedback = feedback_embeddings(
        codes, mask, (audio_weights[22], audio_weights[23]), (22, 23)
    )
    expected_feedback = (
        audio_weights[22][codes[:, 22]] + audio_weights[23][codes[:, 23]]
    )
    torch.testing.assert_close(actual_feedback, expected_feedback, rtol=0, atol=0)
