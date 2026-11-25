# SPDX-License-Identifier: Apache-2.0
"""Preserve native reference batching and notify upstream admission."""

from types import SimpleNamespace
from unittest.mock import Mock

from sglang_omni.models.moss_tts_moe import stages
from sglang_omni.models.moss_tts_moe.engine_builder import MossTTSMoEEngineBuilder


def test_native_reference_batching_notifies_prefill(monkeypatch):
    config = SimpleNamespace(prompt_renderer_revision=7, n_vq=24)
    monkeypatch.setattr(stages.AutoConfig, "from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr(stages.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(stages, "load_moss_processor_class", lambda *a: Mock())
    encoder = Mock()
    load = Mock(return_value=encoder)
    monkeypatch.setattr(stages, "load_moss_audio_encoder", load)
    reference = Mock()
    reference_factory = Mock(return_value=reference)
    monkeypatch.setattr(stages, "MossReferenceEncoder", reference_factory)
    warmup = Mock()
    monkeypatch.setattr(stages, "warm_reference_encoder", warmup)
    scheduler = Mock()
    scheduler_factory = Mock(return_value=scheduler)
    monkeypatch.setattr(stages, "SimpleScheduler", scheduler_factory)
    assert (
        stages.create_preprocessing_executor(
            "model", codec_model_path="codec", device="cpu"
        )
        is scheduler
    )
    warmup.assert_called_once_with(reference)
    assert load.call_args.kwargs["should_normalize_loudness"] is False
    encoder.enable_fused_encoder_norms.assert_called_once_with()
    kwargs = reference_factory.call_args.kwargs
    assert kwargs["n_vq"] == 24
    assert kwargs["max_batch_size"] == 8
    assert kwargs["max_batch_wait_ms"] == 4
    preprocess = scheduler_factory.call_args.args[0]
    preprocess.keywords["notify_prefill_intent"]("request")
    notice = scheduler.outbox.put.call_args.args[0]
    assert (notice.type, notice.request_id, notice.target) == (
        "prefill_notice",
        "request",
        "tts_engine",
    )
    gate = MossTTSMoEEngineBuilder().extra_scheduler_kwargs()
    assert gate["prefill_coalesce_requests"] == 8
    assert gate["prefill_coalesce_wait_ms"] == 32.0
    assert gate["prefill_coalesce_notice_anchor"] is True
    assert gate["prefill_coalesce_notice_wait_ms"] == 12.0
    assert scheduler_factory.call_args.kwargs["max_concurrency"] == 16
