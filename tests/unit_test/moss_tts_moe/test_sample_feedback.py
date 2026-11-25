# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from sglang.srt.layers.layernorm import RMSNorm

from sglang_omni.models.moss_tts.sampling_kernels import sample_seeded_fused
from sglang_omni.models.moss_tts_moe.normalization_kernels import residual_rmsnorm


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("channels", [1, 2, 3])
def test_sample_into_frames_with_feedback(channels):
    rows, vocab, hidden = 13, 1024, 2048
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(42)
    weights = tuple(
        torch.randn(
            vocab, hidden, dtype=torch.bfloat16, device=device, generator=generator
        )
        for _ in range(channels)
    )
    frames = torch.full((rows, 24), -1, device=device, dtype=torch.long)
    arrivals = torch.zeros(rows, device=device, dtype=torch.long)
    feedback = torch.empty(rows, hidden, device=device, dtype=torch.bfloat16)
    for offset in (2, 5):
        logits = torch.randn(rows, channels, vocab, device=device, generator=generator)
        params = dict(
            temperature=torch.full((rows,), 1.7, device=device),
            top_p=torch.full((rows,), 0.8, device=device),
            top_k=torch.full((rows,), 25, device=device),
            seeds=torch.arange(rows, device=device),
            positions=torch.arange(rows, device=device),
            position_offset=offset,
        )
        expected_codes = sample_seeded_fused(logits, **params)
        view = frames[:, offset : offset + channels]
        sample_seeded_fused(
            logits,
            **params,
            frames=view,
            feedback=feedback,
            weights=weights,
            arrivals=arrivals,
        )
        torch.testing.assert_close(view, expected_codes, rtol=0, atol=0)
        expected = sum(w[expected_codes[:, i]] for i, w in enumerate(weights))
        torch.testing.assert_close(feedback, expected, rtol=0, atol=0)
        assert not arrivals.any()
    assert (frames[:, 0] == -1).all()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_three_term_residual_and_stop_head_input():
    device = torch.device("cuda")
    norm = RMSNorm(2048, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    hidden, block, feedback = torch.randn(
        3, 13, 2048, device=device, dtype=torch.bfloat16
    ).unbind()
    wide = hidden.new_empty(hidden.shape, dtype=torch.float32)
    normalized, summed = residual_rmsnorm(
        hidden, block, norm, extra=feedback, wide=wide
    )
    expected = (hidden + block) + feedback
    torch.testing.assert_close(summed, expected, rtol=0, atol=0)
    torch.testing.assert_close(normalized, norm(expected), rtol=0, atol=0)
    torch.testing.assert_close(wide, normalized.float(), rtol=0, atol=0)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("terms", [2, 3, 4])
@torch.inference_mode()
def test_dense_loop_seam_rounding_and_replayed_inputs(terms):
    rows, width, vocab, channels = 13, 2048, 1024, 2
    torch.manual_seed(42)
    device = torch.device("cuda")
    norm = RMSNorm(width, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    hidden, block, accumulated = torch.randn(
        3, rows, width, device=device, dtype=torch.bfloat16
    ).unbind()
    weights = tuple(
        torch.randn(vocab, width, device=device, dtype=torch.bfloat16)
        for _ in range(channels)
    )
    logits = torch.randn(rows, channels, vocab, device=device)
    frames = torch.empty(rows, channels, device=device, dtype=torch.long)
    feedback, summed, normalized = (torch.empty_like(hidden) for _ in range(3))
    arrivals = torch.zeros(rows, device=device, dtype=torch.long)
    seam = (hidden, norm.weight, summed, normalized)
    if terms >= 3:
        seam += (block,)
    else:
        pass
    if terms == 4:
        seam += (accumulated,)
    else:
        pass
    params = dict(
        temperature=torch.full((rows,), 1.7, device=device),
        top_p=torch.full((rows,), 0.8, device=device),
        top_k=torch.full((rows,), 25, device=device),
        seeds=torch.arange(rows, device=device),
        positions=torch.zeros(rows, device=device, dtype=torch.long),
    )

    def run():
        sample_seeded_fused(
            logits,
            frames=frames,
            feedback=feedback,
            weights=weights,
            arrivals=arrivals,
            seam=seam,
            seam_epsilon=norm.variance_epsilon,
            **params,
        )

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for offset in (0, 7):
        params["positions"].fill_(offset)
        graph.replay()
        expected_feedback = weights[0][frames[:, 0]] + weights[1][frames[:, 1]]
        if terms == 4:
            expected_feedback = accumulated + expected_feedback
        else:
            pass
        expected_sum = hidden + block if terms >= 3 else hidden
        expected_sum = expected_sum + expected_feedback
        expected_norm = norm(expected_sum)
        torch.testing.assert_close(feedback, expected_feedback, rtol=0, atol=0)
        torch.testing.assert_close(summed, expected_sum, rtol=0, atol=0)
        # note (Zhang Yiyang): The donor seam has a different FP32 reduction tree; bound the BF16 result to one representable step.
        up = torch.nextafter(
            expected_norm, torch.full_like(expected_norm, float("inf"))
        )
        down = torch.nextafter(
            expected_norm, torch.full_like(expected_norm, -float("inf"))
        )
        spacing = torch.maximum(
            (up.float() - expected_norm.float()).abs(),
            (down.float() - expected_norm.float()).abs(),
        )
        assert ((normalized.float() - expected_norm.float()).abs() <= spacing).all()
        captured = (
            frames.clone(),
            feedback.clone(),
            summed.clone(),
            normalized.clone(),
        )
        run()
        assert all(
            torch.equal(a, b)
            for a, b in zip(
                captured, (frames, feedback, summed, normalized), strict=True
            )
        )
        assert not arrivals.any()
