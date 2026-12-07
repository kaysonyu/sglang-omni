# SPDX-License-Identifier: Apache-2.0
"""Checkpoint detection and complete tensor consumption contracts."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.moss_tts_moe import rollout_trace
from sglang_omni.models.moss_tts_moe.config import MossTTSMoEPipelineConfig
from sglang_omni.models.moss_tts_moe.rollout_trace import build_prism_rollout_trace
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
    model._initial_weights_loaded = False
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


def test_cached_weight_load_tables_skip_repeated_module_walks(monkeypatch):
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
    block.experts.w13_weight.weight_loader = lambda p, w, _n, shard_id: p.data.copy_(w)
    block.experts.w2_weight.weight_loader = lambda p, w, _n, shard_id: p.data.copy_(w)
    prefix = "transformer.layers.0.mlp"
    initial = {
        "transformer.embed_tokens.weight": torch.ones(2, 2, dtype=torch.bfloat16),
        f"{prefix}.gate.weight": torch.full((2, 2), 0.25),
        f"{prefix}.experts.gate_up_proj": torch.ones(2, 4, 2, dtype=torch.bfloat16),
        f"{prefix}.experts.down_proj": torch.ones(2, 2, 2, dtype=torch.bfloat16),
    }
    model.load_weights(initial.items())
    assert model._initial_weights_loaded is True
    assert model._weight_load_cache is not None

    monkeypatch.setattr(
        model,
        "named_parameters",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("named_parameters called on cached RL bucket")
        ),
    )
    monkeypatch.setattr(
        model,
        "get_submodule",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("get_submodule called on cached RL bucket")
        ),
    )
    model.load_weights(
        [
            (
                f"{prefix}.experts.gate_up_proj.1",
                torch.full((4, 2), 7, dtype=torch.bfloat16),
            ),
            (
                f"{prefix}.experts.down_proj.0",
                torch.full((2, 2), 9, dtype=torch.bfloat16),
            ),
        ]
    )
    assert torch.all(block.experts.w13_weight[1] == 7)
    assert torch.all(block.experts.w2_weight[0] == 9)

    model.float()
    assert model._weight_load_cache is None


def test_build_prism_rollout_trace_orjson_matches_stdlib_schema_v2(monkeypatch):
    prompt = {
        "input_ids": torch.tensor([[3, 0, 0], [7, 0, 0]], dtype=torch.long),
        "item_kind": torch.tensor([0, 0], dtype=torch.long),
        "audio_role": torch.tensor([0, 0], dtype=torch.long),
        "successor_audio_mask": torch.tensor([False, False], dtype=torch.bool),
        "successor_audio_codes": torch.zeros((2, 2), dtype=torch.long),
        "target_history_retention_mask": torch.tensor(
            [[True, False], [True, False]], dtype=torch.bool
        ),
    }
    codes = torch.tensor([[11, 22], [33, 44], [55, 66]], dtype=torch.long)
    code_logprobs = torch.tensor(
        [[-0.125, -0.5], [-1.25, -0.75], [-0.375, -2.0]], dtype=torch.float32
    )
    stop_probs = torch.tensor([0.05, 0.1, 0.2, 0.8], dtype=torch.float32)
    stop_actions = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    stop_logprobs = torch.where(stop_actions.bool(), stop_probs, 1.0 - stop_probs).log()
    routed_experts = torch.arange(5 * 2 * 4, dtype=torch.uint8).reshape(5, 2, 4)
    kwargs = dict(
        prompt=prompt,
        codes=codes,
        code_logprobs=code_logprobs,
        stop_probabilities=stop_probs,
        stop_actions=stop_actions,
        stop_logprobs=stop_logprobs,
        routed_experts=routed_experts,
        moe_layers=(1, 2),
        finish_reason="stop",
        request_id="req-42",
        admission_weight_version="v5",
        model_identity={"audio_vocab_size": 1024, "n_vq": 2},
        sampling={
            "audio_temperature": 1.0,
            "audio_top_p": 1.0,
            "audio_top_k": -1,
            "audio_repetition_penalty": 1.0,
        },
    )
    fast_bytes = build_prism_rollout_trace(**kwargs)
    monkeypatch.setattr(rollout_trace, "orjson", None)
    stdlib_bytes = build_prism_rollout_trace(**kwargs)

    fast_obj = json.loads(fast_bytes)
    stdlib_obj = json.loads(stdlib_bytes)
    assert fast_obj.keys() == stdlib_obj.keys()
    assert fast_obj["replay_inputs"] == stdlib_obj["replay_inputs"]
    assert fast_obj["routed_experts"] == stdlib_obj["routed_experts"]
    assert fast_obj["total_action_count"] == stdlib_obj["total_action_count"]
    for f_stream, s_stream in zip(
        fast_obj["action_streams"], stdlib_obj["action_streams"]
    ):
        assert f_stream["actions"] == s_stream["actions"]
        assert f_stream["action_mask"] == s_stream["action_mask"]
        torch.testing.assert_close(
            torch.tensor(f_stream["logprobs"], dtype=torch.float32),
            torch.tensor(s_stream["logprobs"], dtype=torch.float32),
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(
        torch.tensor(
            fast_obj["non_action_outputs"][0]["values"], dtype=torch.float32
        ),
        torch.tensor(
            stdlib_obj["non_action_outputs"][0]["values"], dtype=torch.float32
        ),
        rtol=0,
        atol=0,
    )
