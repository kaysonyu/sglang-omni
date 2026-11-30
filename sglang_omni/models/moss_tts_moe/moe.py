# SPDX-License-Identifier: Apache-2.0
"""FP32 routing and BF16 experts for MOSS-TTS MoE."""

import torch
import torch.nn.functional as F
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models.qwen3 import Qwen3MLP
from torch import nn
from transformers import PretrainedConfig


class MossTTSMoESparseBlock(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.top_k = config.prism_moe_router_topk
        hidden_size = config.language_config.hidden_size
        self.gate = nn.Linear(
            hidden_size, config.prism_moe_num_experts, bias=False, dtype=torch.float32
        )
        self.experts = FusedMoE(
            num_experts=config.prism_moe_num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.prism_moe_ffn_hidden_size,
            layer_id=layer_id,
            quant_config=quant_config,
            apply_router_weight_on_input=False,
            reduce_results=True,
            use_weight_loader_fused=True,
            prefix=f"transformer.layers.{layer_id}.mlp.experts",
        )
        shared_size = config.prism_moe_shared_expert_intermediate_size
        self.shared_expert = (
            Qwen3MLP(
                hidden_size,
                shared_size,
                config.language_config.hidden_act,
                quant_config=quant_config,
                prefix=f"transformer.layers.{layer_id}.mlp.shared_expert",
            )
            if shared_size is not None
            else None
        )
        self.route_ids: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            router_logits = F.linear(hidden_states.float(), self.gate.weight)
        scores, indices = torch.topk(router_logits, self.top_k, dim=-1)
        if self.route_ids is not None:
            self.route_ids[: indices.shape[0]].copy_(indices)
        routing = StandardTopKOutput(
            torch.softmax(scores, dim=-1), indices.to(torch.int32), router_logits
        )
        shared_output = (
            self.shared_expert(hidden_states)
            if self.shared_expert is not None
            else None
        )
        output = self.experts(hidden_states, routing)
        if shared_output is not None:
            output = output + shared_output
        else:
            pass
        return output
