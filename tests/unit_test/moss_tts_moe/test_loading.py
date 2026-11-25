# SPDX-License-Identifier: Apache-2.0
"""Checkpoint detection and complete tensor consumption contracts."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.moss_tts_moe.config import MossTTSMoEPipelineConfig
from sglang_omni.models.moss_tts_moe.sglang_model import MossTTSMoESGLangModel
from sglang_omni.utils import hf


@pytest.mark.parametrize(
    "metadata, expected",
    [
        ({"model_type": "moss_tts_prism", "prism_moe_layers": [1]}, "MossTTSMoEModel"),
        (
            {"architectures": ["MossTTSPrismModel"], "prism_moe_layers": [1]},
            "MossTTSMoEModel",
        ),
        ({"model_type": "moss_tts_prism", "prism_moe_layers": []}, None),
        ({"model_type": "moss_tts_prism"}, None),
        ({"model_type": "other", "prism_moe_layers": [1]}, None),
    ],
)
def test_sparse_architecture_does_not_capture_dense_checkpoints(
    tmp_path, metadata, expected
):
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    assert hf.try_resolve_moss_tts_moe(str(tmp_path)) == expected
    if expected is not None:
        assert (
            resolve_config_cls_for_model_path(str(tmp_path)) is MossTTSMoEPipelineConfig
        )


def test_pinned_revision_reaches_raw_config(monkeypatch):
    observed = []

    def read_config(repo_id, revision=None):
        observed.append((repo_id, revision))
        return {"model_type": "moss_tts_prism", "prism_moe_layers": [1]}

    monkeypatch.setattr(hf, "load_raw_config", read_config)
    assert (
        resolve_config_cls_for_model_path("owner/model@fixed-revision")
        is MossTTSMoEPipelineConfig
    )
    assert observed == [("owner/model", "fixed-revision")]


def test_loader_requires_complete_mapping_and_expert_weight_suffix():
    """Suffixless experts must not be silently ignored by the fused loader."""
    model = MossTTSMoESGLangModel.__new__(MossTTSMoESGLangModel)
    nn.Module.__init__(model)
    model.transformer = nn.Module()
    model.transformer.embed_tokens = nn.Embedding(2, 2, dtype=torch.bfloat16)
    model.transformer.layers = nn.ModuleList([nn.Module()])
    block = nn.Module()
    model.transformer.layers[0].mlp = block
    block.gate = nn.Linear(2, 2, bias=False, dtype=torch.float32)
    block.experts = nn.Module()
    block.experts.moe_tp_size = 1
    block.experts.moe_ep_size = 1
    block.experts.w13_weight = nn.Parameter(torch.zeros(2, 4, 2, dtype=torch.bfloat16))
    block.experts.w2_weight = nn.Parameter(torch.zeros(2, 2, 2, dtype=torch.bfloat16))
    loaded = []

    def fused_loader(parameter, weight, weight_name, shard_id):
        loaded.append((weight_name, shard_id))
        if "weight" in weight_name:
            parameter.data.copy_(weight)
        else:
            pass

    block.experts.w13_weight.weight_loader = fused_loader
    block.experts.w2_weight.weight_loader = fused_loader
    prefix = "transformer.layers.0.mlp"
    weights = {
        "transformer.embed_tokens.weight": torch.ones(2, 2, dtype=torch.bfloat16),
        f"{prefix}.gate.weight": torch.full((2, 2), 0.123456),
        f"{prefix}.experts.gate_up_proj": torch.full(
            (2, 4, 2), 3, dtype=torch.bfloat16
        ),
        f"{prefix}.experts.down_proj": torch.full((2, 2, 2), 4, dtype=torch.bfloat16),
    }
    model.load_weights(weights.items())
    assert loaded == [
        (f"{prefix}.experts.gate_up_proj.weight", "w13"),
        (f"{prefix}.experts.down_proj.weight", "w2"),
    ]
    assert torch.all(block.experts.w13_weight == 3)
    assert torch.all(block.experts.w2_weight == 4)
    assert block.gate.weight.dtype == torch.float32
    torch.testing.assert_close(
        block.gate.weight,
        weights[f"{prefix}.gate.weight"].bfloat16().float(),
        rtol=0,
        atol=0,
    )
    assert model.loaded_checkpoint_tensors == set(weights)
    with pytest.raises(ValueError, match="missing=.*down_proj"):
        model.load_weights(list(weights.items())[:-1])
    with pytest.raises(ValueError, match="Unexpected checkpoint tensor"):
        model.load_weights([("unknown.weight", torch.ones(1))])
    with pytest.raises(ValueError, match="Duplicate checkpoint tensor"):
        model.load_weights(list(weights.items()) * 2)


@pytest.mark.parametrize("shape", [(1, 4, 2), (2, 3, 2), (2, 4, 3)])
def test_parallel_loader_rejects_incomplete_expert_arrays(shape):
    """A rank-local loader must not silently leave an expert or projection uninitialized."""
    model = MossTTSMoESGLangModel.__new__(MossTTSMoESGLangModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        language_config=SimpleNamespace(hidden_size=2),
        prism_moe_num_experts=2,
        prism_moe_ffn_hidden_size=2,
    )
    model.transformer = nn.Module()
    model.transformer.layers = nn.ModuleList([nn.Module()])
    block = nn.Module()
    model.transformer.layers[0].mlp = block
    block.experts = nn.Module()
    block.experts.moe_tp_size = 1
    block.experts.moe_ep_size = 2
    block.experts.w13_weight = nn.Parameter(torch.zeros(1, 4, 2))
    with pytest.raises(ValueError, match="Invalid checkpoint tensor shape"):
        model.load_weights(
            [("transformer.layers.0.mlp.experts.gate_up_proj", torch.zeros(shape))]
        )
