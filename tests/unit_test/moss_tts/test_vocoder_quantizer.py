# SPDX-License-Identifier: Apache-2.0
"""Exact grouped RVQ decode and its activation gate."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_omni.models.moss_tts.vocoder_quantizer import (
    MossAudioTokenizerQuantizerDecoder,
)


@pytest.fixture
def decoder(request):
    device = getattr(request, "param", "cpu")
    if device == "cuda" and (not torch.cuda.is_available() or torch.version.hip):
        pytest.skip("NVIDIA CUDA required")
    torch.manual_seed(19)
    source = SimpleNamespace(
        quantizers=[
            SimpleNamespace(
                codebook=nn.Embedding(32, 4, device=device),
                out_proj=nn.Conv1d(4, 8, 1, device=device),
            )
            for _ in range(7)
        ],
        output_proj=nn.Conv1d(8, 6, 1, device=device),
    )
    return MossAudioTokenizerQuantizerDecoder(source)


@pytest.mark.parametrize("decoder", ["cuda"], indirect=True)
@pytest.mark.parametrize("levels", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("frames", [1, 5])
@torch.no_grad()
def test_fused_decode_matches_loop_for_partial_groups(decoder, levels, frames):
    codes = torch.randint(32, (levels, 3, frames), device=decoder.device)
    expected = decoder.decode_codes(codes)
    assert decoder.enable_fused_prologue()
    assert torch.equal(decoder.decode_codes(codes), expected)


def test_cpu_gate_skips_self_check(decoder, monkeypatch, caplog):
    def unexpected_decode(*args):
        pytest.fail("Unsupported devices must not run the numerical self-check")

    monkeypatch.setattr(decoder, "decode_codes", unexpected_decode)
    assert not decoder.enable_fused_prologue()
    assert not decoder.fused_prologue
    assert not caplog.records


@pytest.mark.parametrize("levels", [0, 8])
def test_invalid_level_count_rejected(decoder, levels):
    with pytest.raises(ValueError, match="num_quantizers"):
        decoder.enable_fused_prologue(levels)
    assert not decoder.fused_prologue


@pytest.mark.parametrize("decoder", ["cuda"], indirect=True)
@pytest.mark.parametrize("failure", ["no_bias", "mismatch"])
@torch.no_grad()
def test_fused_decode_reverts_to_loop(decoder, failure, monkeypatch):
    if failure == "no_bias":
        decoder.biases = (None, *decoder.biases[1:])
    else:
        decode = decoder.decode_codes

        def mismatched(codes):
            output = decode(codes)
            return output + 1 if decoder.fused_prologue else output

        monkeypatch.setattr(decoder, "decode_codes", mismatched)
    codes = torch.randint(32, (5, 2, 3), device=decoder.device)
    expected = decoder.decode_codes(codes)
    assert not decoder.enable_fused_prologue()
    assert not decoder.fused_prologue
    assert torch.equal(decoder.decode_codes(codes), expected)
