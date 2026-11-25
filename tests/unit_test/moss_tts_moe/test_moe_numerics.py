# SPDX-License-Identifier: Apache-2.0
"""Real checkpoint comparison for fused expert routing and BF16 arithmetic."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from sglang.srt.layers.moe.topk import StandardTopKOutput
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from sglang_omni.models.moss_tts_moe.engine_builder import MossTTSMoEEngineBuilder
from sglang_omni.models.moss_tts_moe.moe import MossTTSMoESparseBlock


def test_shared_expert_keeps_the_input_before_inplace_routed_experts() -> None:
    """The routed runner may overwrite the activation needed by the shared expert."""

    class InplaceExperts(nn.Module):
        def forward(
            self, hidden_states: torch.Tensor, routing: StandardTopKOutput
        ) -> torch.Tensor:
            return hidden_states.fill_(3)

    block = MossTTSMoESparseBlock.__new__(MossTTSMoESparseBlock)
    nn.Module.__init__(block)
    block.top_k = 1
    block.gate = nn.Linear(2, 2, bias=False)
    block.shared_expert = nn.Linear(2, 2, bias=False)
    block.shared_expert.weight.data.copy_(torch.eye(2))
    block.experts = InplaceExperts()
    torch.testing.assert_close(
        block(torch.tensor([[1.0, 2.0]])), torch.tensor([[4.0, 5.0]]), rtol=0, atol=0
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_real_experts_match_reference_routing_and_rounding() -> None:
    """A skipped or incorrectly scaled expert load changes the reference output."""
    checkpoint = os.environ.get("MOSS_TTS_MOE_TEST_MODEL")
    if not checkpoint:
        pytest.skip("MOSS_TTS_MOE_TEST_MODEL is required for real-weight parity")
    torch.backends.cuda.matmul.allow_tf32 = False
    scheduler = MossTTSMoEEngineBuilder().build(
        checkpoint,
        gpu_id=0,
        server_args_overrides={
            "context_length": 1024,
            "max_total_tokens": 2048,
            "max_running_requests": 1,
            "mem_fraction_static": 0.5,
            "disable_cuda_graph": True,
            "attention_backend": "fa3",
        },
    )
    model = scheduler.model_runner.model
    reference_class = get_class_from_dynamic_module(
        "modeling_moss_tts.PrismSparseMoeBlock", checkpoint
    )
    reference = reference_class(model.config).to(device=model.device, dtype=model.dtype)
    prefix = "transformer.layers.14.mlp."
    index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    tensors = {}
    for name, shard in index.items():
        if name.startswith(prefix):
            with safe_open(
                Path(checkpoint) / shard, framework="pt", device="cpu"
            ) as weights:
                tensors[name.removeprefix(prefix)] = weights.get_tensor(name)
    reference.load_state_dict(tensors, strict=True)
    block = model.transformer.layers[14].mlp
    generator = torch.Generator(device=model.device).manual_seed(42)
    try:
        with torch.inference_mode():
            for batch_size in (1, 16, 64):
                hidden = torch.randn(
                    batch_size,
                    model.hidden_size,
                    generator=generator,
                    device=model.device,
                    dtype=model.dtype,
                )
                logits = torch.nn.functional.linear(hidden.float(), block.gate.weight)
                scores, indices = logits.topk(block.top_k, dim=-1)
                probabilities, reference_indices = reference.gate(hidden)
                torch.testing.assert_close(indices, reference_indices, rtol=0, atol=0)
                torch.testing.assert_close(
                    scores.softmax(-1), probabilities, rtol=0, atol=0
                )
                expected = reference(hidden).float()
                actual = block(hidden).float()
                relative_error = (actual - expected).norm() / expected.norm()
                # note (Zhang Yiyang): Pre/post projection BF16 scaling measured below 0.0046 relative L2 across the reference shapes.
                assert relative_error < 0.006, relative_error.item()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        else:
            pass
