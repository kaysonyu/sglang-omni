# SPDX-License-Identifier: Apache-2.0
"""Startup encoding must not populate the cold reference cache."""

import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.moss_tts_moe.reference_warmup import warm_reference_encoder


@pytest.mark.parametrize("maximum", [1, 8])
def test_synthetic_warmup_uses_worker_without_cache_entries(monkeypatch, maximum):
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    encoder = SimpleNamespace(
        device="cuda", prepare_waveform=Mock(side_effect=lambda wave, *a, **kw: wave)
    )
    queued = []

    def submit(item):
        reference, future = item
        queued.append(reference)
        future.set_result(torch.zeros(12, 24, dtype=torch.long))

    cache = {"existing": object()}
    reference = SimpleNamespace(
        hook=SimpleNamespace(audio_encoder=encoder, stream=None),
        number_channels=2,
        sample_rate=48000,
        max_batch_size=maximum,
        batch_queue=SimpleNamespace(put=submit),
        lock=threading.Lock(),
        closed=False,
        timeout_s=1,
        cache=cache,
    )
    warm_reference_encoder(reference)
    assert len(queued) == (1 if maximum == 1 else 9)
    assert len({item.source for item in queued}) == len(queued)
    assert all(item.content_key is None for item in queued)
    assert all(item.waveform.shape == (2, 48000) for item in queued)
    assert all(not item.waveform.any() for item in queued)
    assert reference.cache is cache and list(cache) == ["existing"]
    assert encoder.prepare_waveform.call_args.kwargs == {"pin_upload": True}


def test_cpu_reference_skips_cuda_initialization():
    reference = SimpleNamespace(
        hook=SimpleNamespace(audio_encoder=SimpleNamespace(device="cpu"))
    )
    warm_reference_encoder(reference)
