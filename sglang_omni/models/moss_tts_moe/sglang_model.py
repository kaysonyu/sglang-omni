# SPDX-License-Identifier: Apache-2.0
"""SGLang execution for MOSS-TTS MoE."""

from __future__ import annotations

import copy
import re
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3 import Qwen3Attention, Qwen3MLP
from sglang.srt.runtime_context import get_parallel
from torch import nn
from transformers import PretrainedConfig

from sglang_omni.models.moss_tts.sampling_kernels import (
    MAX_FUSED_SAMPLE_VOCAB,
    sample_seeded_branchless,
    sample_seeded_fused,
)
from sglang_omni.models.moss_tts_moe.config import prism_cache_layout
from sglang_omni.models.moss_tts_moe.embedding_kernels import (
    feedback_embeddings,
    input_embeddings,
)
from sglang_omni.models.moss_tts_moe.moe import MossTTSMoESparseBlock
from sglang_omni.models.moss_tts_moe.normalization_kernels import residual_rmsnorm


class FrameSampler(Protocol):
    def __call__(self, logits: torch.Tensor, channel: int) -> torch.Tensor: ...


class LayerRange(Protocol):
    def __call__(self, start: int, stop: int, hidden: torch.Tensor) -> torch.Tensor: ...


class PredictionSite(Protocol):
    def __call__(self, index: int, hidden: torch.Tensor) -> torch.Tensor | None: ...


@dataclass(kw_only=True)
class MoEBatchInputs:
    rows: torch.Tensor
    item_kind: torch.Tensor
    audio_role: torch.Tensor
    retention: torch.Tensor
    successor_mask: torch.Tensor
    successor_codes: torch.Tensor
    sample_indices: torch.Tensor
    sample: FrameSampler
    code_logprobs: torch.Tensor | None = None


class MoEDecodeInputs:
    """Stable typed inputs and per-request sampling buffers for decode graphs."""

    def __init__(
        self,
        config: PretrainedConfig,
        capacity: int,
        device: torch.device,
        *,
        enable_rl: bool = False,
    ) -> None:
        self.enable_rl = enable_rl
        self.rows = torch.zeros(
            capacity, config.n_vq + 1, dtype=torch.long, device=device
        )
        self.rows[:, 0] = config.text_pad_idx
        self.item_kind = torch.ones(capacity, dtype=torch.long, device=device)
        self.audio_role = torch.full((capacity,), 2, dtype=torch.long, device=device)
        self.retention = torch.zeros(
            capacity, config.n_vq, dtype=torch.bool, device=device
        )
        self.retention[:, [c - 1 for c in config.prism_input_rvq_channels]] = True
        self.successor_mask = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.successor_codes = torch.zeros(
            capacity, config.n_vq, dtype=torch.long, device=device
        )
        self.sample_indices = torch.arange(capacity, device=device)
        self.host_sampling = torch.zeros(
            6, capacity, dtype=torch.long, pin_memory=device.type == "cuda"
        )
        self.host_sampling[:3].view(torch.float32)[:, :capacity].fill_(1)
        self.host_sampling[3].fill_(1)
        self.sampling_buffer = self.host_sampling.to(device, copy=True)
        self.sampling_floats = self.sampling_buffer[:3].view(torch.float32)[
            :, :capacity
        ]
        self.sampling_ints = self.sampling_buffer[3:]
        self.temperature, self.top_p, self.penalty = self.sampling_floats.unbind()
        self.top_k, self.seeds, self.positions = self.sampling_ints.unbind()
        self.stop_ones = torch.ones(capacity, dtype=torch.float32, device=device)
        self.stop_neg_ones = torch.full((capacity,), -1, dtype=torch.long, device=device)
        self.stop_seeds = torch.empty(capacity, dtype=torch.long, device=device)
        self.stop_positions = torch.empty(capacity, dtype=torch.long, device=device)
        self.stop_logprobs = (
            torch.empty(capacity, dtype=torch.float32, device=device)
            if enable_rl
            else None
        )
        self.previous_upload = None
        self.rows_cpu = torch.zeros_like(
            self.rows, device="cpu", pin_memory=device.type == "cuda"
        )
        self.rows_cpu[:, 0] = config.text_pad_idx
        self.floats_cpu = self.host_sampling[:3].view(torch.float32)[:, :capacity]
        self.ints_cpu = self.host_sampling[3:]
        self.arrivals = torch.zeros(capacity, dtype=torch.int64, device=device)
        self.history = torch.zeros(
            capacity,
            config.n_vq,
            config.speech_vocab_size,
            dtype=torch.bool,
            device=device,
        )
        self.code_logprobs = (
            torch.empty(capacity, config.n_vq, dtype=torch.float32, device=device)
            if enable_rl
            else None
        )

    def for_batch(self, batch_size: int) -> MoEBatchInputs:
        code_logprobs = (
            self.code_logprobs[:batch_size] if self.code_logprobs is not None else None
        )
        use_fused = (
            self.rows.is_cuda and self.history.shape[-1] <= MAX_FUSED_SAMPLE_VOCAB
        )

        def sample(logits: torch.Tensor, channel: int) -> torch.Tensor:
            penalty = self.penalty[:batch_size, None]
            logits = torch.where(
                self.history[:batch_size, channel],
                torch.where(logits < 0, logits * penalty, logits / penalty),
                logits,
            )
            if use_fused:
                return sample_seeded_fused(
                    logits,
                    temperature=self.temperature[:batch_size],
                    top_p=self.top_p[:batch_size],
                    top_k=self.top_k[:batch_size],
                    seeds=self.seeds[:batch_size],
                    positions=self.positions[:batch_size] + channel,
                    full_vocab_logprobs=(
                        code_logprobs[:, channel] if code_logprobs is not None else None
                    ),
                )
            actions = sample_seeded_branchless(
                logits,
                temperature=self.temperature[:batch_size],
                top_p=self.top_p[:batch_size],
                top_k=self.top_k[:batch_size],
                seeds=self.seeds[:batch_size],
                positions=self.positions[:batch_size] + channel,
            )
            if code_logprobs is not None:
                temp = self.temperature[:batch_size].clamp(min=1e-8).unsqueeze(-1)
                lp = F.log_softmax(logits.float() / temp, dim=-1)
                code_logprobs[:, channel].copy_(
                    lp.gather(1, actions.unsqueeze(-1)).squeeze(-1)
                )
            return actions

        return MoEBatchInputs(
            rows=self.rows[:batch_size],
            item_kind=self.item_kind[:batch_size],
            audio_role=self.audio_role[:batch_size],
            retention=self.retention[:batch_size],
            successor_mask=self.successor_mask[:batch_size],
            successor_codes=self.successor_codes[:batch_size],
            sample_indices=self.sample_indices[:batch_size],
            sample=sample,
            code_logprobs=code_logprobs,
        )


class MoEDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        *,
        layer_id: int,
        mlp_only: bool,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.mlp_only = mlp_only
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = Qwen3MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp" if prefix else "mlp",
        )
        if not mlp_only:
            self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.self_attn = Qwen3Attention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                layer_id=layer_id,
                rope_theta=config.rope_parameters["rope_theta"],
                rope_scaling=config.rope_parameters,
                head_dim=config.head_dim,
                max_position_embeddings=config.max_position_embeddings,
                quant_config=quant_config,
                rms_norm_eps=config.rms_norm_eps,
                attention_bias=config.attention_bias,
                prefix=f"{prefix}.self_attn" if prefix else "self_attn",
            )
            self.self_attn.o_proj.reduce_results = True
        else:
            pass

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if not self.mlp_only:
            hidden = hidden + self.self_attn(
                positions, self.input_layernorm(hidden), forward_batch
            )
        else:
            pass
        normalized = self.post_attention_layernorm(hidden)
        mlp_output = (
            self.mlp(normalized)
            if isinstance(self.mlp, MossTTSMoESparseBlock)
            else self.mlp(normalized, forward_batch)
        )
        return hidden + mlp_output


class MoETransformer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        language = config.language_config
        self.embed_tokens = nn.Embedding(language.vocab_size, language.hidden_size)
        self.layers = nn.ModuleList(
            MoEDecoderLayer(
                language,
                layer_id=index,
                mlp_only=index in config.prism_mlp_only_layers,
                quant_config=quant_config,
                prefix=f"transformer.layers.{index}",
            )
            for index in range(config.prism_topology.num_layers)
        )

        for index in config.prism_moe_layers:
            self.layers[index].mlp = MossTTSMoESparseBlock(
                config, index, quant_config=quant_config
            )


_PER_EXPERT_WEIGHT = re.compile(
    r"(transformer\.layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)\.(\d+)$"
)


class MossTTSMoESGLangModel(nn.Module):
    stop_head_stream: torch.cuda.Stream | None = None
    fused_decode_history = False
    reported_seams = False
    enable_rl: bool = False
    model_identity: dict[str, str | int | bool] | None = None
    moe_layers: tuple[int, ...] = ()
    route_ids: torch.Tensor | None = None
    quant_config: QuantizationConfig | None = None
    _initial_weights_loaded: bool = False
    _weight_load_cache: (
        tuple[
            bool,
            dict[str, nn.Parameter],
            dict[str, tuple[str, str | int | None]],
            dict[str, nn.Module],
        ]
        | None
    ) = None

    def rollout_model_info(self) -> dict[str, object]:
        info: dict[str, object] = {
            "enable_rl": self.enable_rl,
            "captures_routed_experts": self.route_ids is not None,
            "moe_layers": list(self.moe_layers),
        }
        if self.model_identity is not None:
            info["model_identity"] = self.model_identity
        return info

    def enable_route_capture(self, max_rows: int) -> None:
        moe_layers = tuple(getattr(self.config, "prism_moe_layers", None) or ())
        if not moe_layers:
            raise ValueError("capture_routes requires a MoE checkpoint")
        self.moe_layers = moe_layers
        self.route_ids = torch.empty(
            (max_rows, len(moe_layers), self.config.prism_moe_router_topk),
            dtype=torch.uint8,
            device=self.device,
        )
        for position, layer_index in enumerate(moe_layers):
            mlp = self.transformer.layers[layer_index].mlp
            assert isinstance(mlp, MossTTSMoESparseBlock)
            mlp.route_ids = self.route_ids[:, position, :]

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.quant_config = quant_config
        tensor_parallel_size = get_parallel().tp_size
        language = config.language_config
        partition_dimensions = (
            language.num_attention_heads,
            language.num_key_value_heads,
            language.intermediate_size,
            config.prism_moe_ffn_hidden_size,
            config.prism_moe_num_experts,
        )
        if tensor_parallel_size not in (1, 2, 4) or any(
            dimension % tensor_parallel_size for dimension in partition_dimensions
        ):
            raise ValueError("MOSS-TTS MoE dimensions must divide the TP=1,2,4 ranks")
        else:
            pass
        self.config = config
        self.topology = config.prism_topology
        self.n_vq = config.n_vq
        self.hidden_size = config.language_config.hidden_size
        self.transformer = MoETransformer(config, quant_config=quant_config)
        self.prediction_norms = nn.ModuleList(
            RMSNorm(self.hidden_size, eps=config.language_config.rms_norm_eps)
            for _ in range(self.topology.num_prediction_norms)
        )
        self.audio_embeddings = nn.ModuleList(
            nn.Embedding(config.speech_vocab_size, self.hidden_size)
            for _ in range(self.n_vq)
        )
        self.audio_lm_heads = nn.ModuleList(
            nn.Linear(self.hidden_size, config.speech_vocab_size, bias=False)
            for _ in range(self.n_vq)
        )
        self.stop_head = nn.Linear(self.hidden_size, 2, bias=False, dtype=torch.float32)
        self.start_layer = 0
        self.end_layer = len(prism_cache_layout(config))
        self.batch_inputs: MoEBatchInputs | None = None
        self.decode_inputs: MoEDecodeInputs | None = None
        self.model: MoEPrefillBody | None = None

    @property
    def device(self) -> torch.device:
        return self.transformer.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.transformer.embed_tokens.weight.dtype

    def audio_weight(self, channel: int) -> torch.Tensor:
        if self.config.embedding_head_usage == "tied_head_authoritative":
            return self.audio_lm_heads[channel].weight
        else:
            pass
        return self.audio_embeddings[channel].weight

    def prepare_inputs(
        self, inputs: MoEBatchInputs, *, decode_target: bool = False
    ) -> torch.Tensor:
        if inputs.rows.is_cuda:
            return input_embeddings(
                inputs.rows,
                inputs.item_kind,
                inputs.audio_role,
                inputs.retention,
                self.transformer.embed_tokens.weight,
                tuple(self.audio_weight(channel) for channel in range(self.n_vq)),
                self.config.text_pad_idx,
                tuple(self.config.prism_input_rvq_channels),
                decode_target=decode_target,
            )
        else:
            pass
        text = inputs.item_kind.eq(0)
        active = text & inputs.rows[:, 0].ne(self.config.text_pad_idx)
        hidden = self.transformer.embed_tokens(
            inputs.rows[:, 0].masked_fill(~active, 0)
        ) * active.unsqueeze(-1)
        target = inputs.audio_role.eq(2)
        for channel in range(self.n_vq):
            active = ~text & (
                ~target
                | (
                    (channel + 1 in self.config.prism_input_rvq_channels)
                    & inputs.retention[:, channel]
                )
            )
            hidden = hidden + F.embedding(
                inputs.rows[:, channel + 1].masked_fill(~active, 0),
                self.audio_weight(channel),
            ) * active.unsqueeze(-1)
        return hidden

    def execute_schedule(
        self, hidden: torch.Tensor, apply_range: LayerRange, read_site: PredictionSite
    ) -> torch.Tensor:
        incoming = None
        index = 0
        units = self.topology.execution_units
        while index < len(units):
            unit = units[index]
            is_loop = unit.kind == "loop"
            stop = index + 1
            if is_loop:
                while (
                    stop < len(units)
                    and units[stop].kind == "loop"
                    and units[stop].index == unit.index
                ):
                    stop += 1
            else:
                pass
            block_input = hidden
            accumulated = incoming
            for application in range(index, stop):
                if is_loop:
                    # note (Zhang Yiyang): Repeated blocks keep the original residual and accumulate RVQ feedback separately.
                    hidden = (
                        block_input if application == index else hidden + block_input
                    )
                    if accumulated is not None:
                        hidden = hidden + accumulated
                    else:
                        pass
                elif incoming is not None:
                    hidden = hidden + incoming
                else:
                    pass

                hidden = apply_range(unit.layer_start, unit.layer_stop, hidden)
                incoming = read_site(application, hidden)
                if is_loop:
                    if self.topology.reapply_rvq_conditioning_in_loop:
                        if incoming is not None:
                            accumulated = (
                                incoming
                                if accumulated is None
                                else accumulated + incoming
                            )
                        else:
                            pass
                    else:
                        accumulated = incoming
                else:
                    pass
            index = stop
        return hidden

    def sample_audio_heads(
        self, index: int, hidden: torch.Tensor, inputs: MoEBatchInputs
    ) -> tuple[torch.Tensor | None, list[tuple[int, torch.Tensor]]]:
        heads = self.topology.execution_units[index].rvq_heads
        normalized = self.prediction_norms[
            self.topology.prediction_norm_index_by_execution_unit[index]
        ](hidden[inputs.sample_indices])
        stop_logits = None
        if 1 in heads:
            with torch.autocast(device_type=normalized.device.type, enabled=False):
                stop_logits = F.linear(
                    normalized.float(), self.stop_head.weight.float()
                )
        else:
            pass
        logits = [self.audio_lm_heads[head - 1](normalized) for head in heads]
        sampled = [
            (head, inputs.sample(scores.float(), head - 1))
            for head, scores in zip(heads, logits)
        ]
        return stop_logits, sampled

    def rvq_feedback(
        self, codes: torch.Tensor, mask: torch.Tensor, heads: tuple[int, ...]
    ) -> torch.Tensor:
        if codes.is_cuda:
            return feedback_embeddings(
                codes,
                mask,
                tuple(self.audio_weight(head - 1) for head in heads),
                tuple(head - 1 for head in heads),
            )
        else:
            pass
        delta = None
        for head in heads:
            embedding = F.embedding(
                codes[:, head - 1].masked_fill(~mask, 0), self.audio_weight(head - 1)
            ) * mask.unsqueeze(-1)
            delta = embedding if delta is None else delta + embedding
        assert delta is not None
        return delta

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> LogitsProcessorOutput:
        inputs = self.batch_inputs
        if (
            self.model is not None
            and forward_batch.forward_mode.is_extend()
            and is_in_breakable_cuda_graph()
        ):
            assert inputs is not None
            self.model.prepare(inputs)
            try:
                frames, stop_logits = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    input_embeds=self.prepare_inputs(inputs),
                )
                return LogitsProcessorOutput(
                    next_token_logits=stop_logits[inputs.sample_indices],
                    customized_info={
                        "audio_codes": frames[inputs.sample_indices],
                        **(
                            {"code_logprobs": inputs.code_logprobs}
                            if self.enable_rl and inputs.code_logprobs is not None
                            else {}
                        ),
                    },
                )
            finally:
                self.model.inputs = self.model.capture_inputs
        else:
            pass
        if self.decode_inputs is not None and forward_batch.forward_mode.is_decode():
            inputs = self.decode_inputs.for_batch(input_ids.numel())
            if self.stop_head_stream is not None:
                return self.decode_with_feedback(inputs, positions, forward_batch)
            else:
                pass
        else:
            pass
        assert inputs is not None
        hidden = self.prepare_inputs(inputs)
        codes = inputs.successor_codes.clone()
        mask = inputs.successor_mask.clone()
        mask.index_fill_(0, inputs.sample_indices, True)
        frames = torch.empty(
            (inputs.sample_indices.numel(), self.n_vq),
            dtype=torch.long,
            device=hidden.device,
        )
        stop_logits = None
        cache_slot = 0

        def apply_range(start: int, stop: int, value: torch.Tensor) -> torch.Tensor:
            nonlocal cache_slot
            for index in range(start, stop):
                layer = self.transformer.layers[index]
                if not layer.mlp_only:
                    # note (Zhang Yiyang): Repeated attention invocations need independent KV histories.
                    layer.self_attn.attn.layer_id = cache_slot
                    cache_slot += 1
                else:
                    pass
                value = layer(value, positions, forward_batch)
            return value

        def read_site(index: int, value: torch.Tensor) -> torch.Tensor | None:
            nonlocal stop_logits
            heads = self.topology.execution_units[index].rvq_heads
            if not heads:
                return None
            else:
                pass
            site_stop_logits, sampled = self.sample_audio_heads(index, value, inputs)
            if site_stop_logits is not None:
                stop_logits = site_stop_logits
            else:
                pass
            for head, selected in sampled:
                frames[:, head - 1] = selected
                codes[inputs.sample_indices, head - 1] = selected
            if index == len(self.topology.execution_units) - 1:
                return None
            else:
                return self.rvq_feedback(codes, mask, heads)

        self.execute_schedule(hidden, apply_range, read_site)
        assert stop_logits is not None
        return LogitsProcessorOutput(
            next_token_logits=stop_logits,
            customized_info={
                "audio_codes": frames,
                **(
                    {"code_logprobs": inputs.code_logprobs}
                    if self.enable_rl and inputs.code_logprobs is not None
                    else {}
                ),
            },
        )

    @staticmethod
    def _is_online_quant_scale(name: str) -> bool:
        return name.endswith(
            (
                ".weight_scale",
                ".weight_scale_inv",
                ".input_scale",
                ".w13_weight_scale",
                ".w2_weight_scale",
                ".w13_weight_scale_inv",
                ".w2_weight_scale_inv",
                ".w13_input_scale",
                ".w2_input_scale",
            )
        )

    def _update_fp8_expert_weight(
        self,
        experts: nn.Module,
        param: nn.Parameter,
        shard: str,
        expert_index: int,
        weight: torch.Tensor,
    ) -> None:
        from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

        if experts.moe_tp_size != 1 or experts.moe_ep_size != 1:
            raise NotImplementedError(
                "Live online FP8 per-expert update currently supports TP=1, EP=1"
            )
        dest = param.data[expert_index]
        if tuple(dest.shape) != tuple(weight.shape):
            raise ValueError(
                f"Invalid FP8 expert tensor shape: {weight.shape}, expected {dest.shape}"
            )
        q_weight, scale = scaled_fp8_quant(
            weight.to(device=param.device, dtype=self.dtype).contiguous()
        )
        dest.copy_(q_weight)
        scale_param = (
            experts.w13_weight_scale if shard == "w13" else experts.w2_weight_scale
        )
        scale_param.data[expert_index].copy_(scale.reshape(()))

    def _update_fp8_linear_weight(
        self,
        target: str,
        param: nn.Parameter,
        shard: str | int | None,
        weight: torch.Tensor,
    ) -> None:
        from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
        from sglang.srt.layers.quantization.fp8_utils import input_to_float8

        module = self.get_submodule(target.rsplit(".", 1)[0])
        weight_scale = getattr(module, "weight_scale", None)
        if weight_scale is None:
            raise RuntimeError(
                f"Expected weight_scale on FP8 linear module for {target}"
            )
        w = weight.to(device=param.device, dtype=self.dtype).contiguous()
        # Fp8LinearMethod.process_weights_after_loading stores weight transposed (K, N)
        # and per-channel weight_scale as (1, N) on Hopper (cutlass_fp8_supported).
        is_per_channel = weight_scale.numel() == param.shape[1] and param.shape[1] > 1
        if is_per_channel:
            q_w, w_s = per_token_group_quant_fp8(w, w.shape[-1])
            q_t = q_w.t()
            s_t = w_s.t().contiguous()
        else:
            if shard is not None:
                raise NotImplementedError(
                    f"Per-tensor live FP8 update not supported for sharded linear {target}"
                )
            q_w, w_s = input_to_float8(w)
            q_t = q_w.t()
            s_t = w_s

        if shard is None:
            if tuple(param.shape) != tuple(q_t.shape):
                raise ValueError(
                    f"Invalid FP8 linear shape for {target}: {q_t.shape}, expected {param.shape}"
                )
            param.data.copy_(q_t)
            weight_scale.data.copy_(s_t.reshape(weight_scale.shape))
        elif shard in ("q", "k", "v"):
            q_size = module.num_heads * module.head_size
            kv_size = module.num_kv_heads * module.head_size
            if shard == "q":
                start, size = 0, q_size
            elif shard == "k":
                start, size = q_size, kv_size
            else:
                start, size = q_size + kv_size, kv_size
            param.data[:, start : start + size].copy_(q_t)
            weight_scale.data[:, start : start + size].copy_(s_t)
        elif isinstance(shard, int):
            tp_size = getattr(module, "tp_size", 1)
            if tp_size != 1:
                raise NotImplementedError(
                    f"Live online FP8 sharded update currently supports TP=1 ({target})"
                )
            start = sum(module.output_sizes[:shard])
            size = module.output_sizes[shard]
            param.data[:, start : start + size].copy_(q_t)
            weight_scale.data[:, start : start + size].copy_(s_t)
        else:
            raise ValueError(f"Unsupported FP8 shard {shard!r} for {target}")

    def _apply(self, fn, recurse: bool = True):
        self._weight_load_cache = None
        return super()._apply(fn, recurse=recurse)

    def _get_weight_load_tables(
        self, online_quant: bool
    ) -> tuple[
        dict[str, nn.Parameter],
        dict[str, tuple[str, str | int | None]],
        dict[str, nn.Module],
    ]:
        cached = self._weight_load_cache
        if (
            self._initial_weights_loaded
            and cached is not None
            and cached[0] == online_quant
        ):
            return cached[1], cached[2], cached[3]
        params = dict(self.named_parameters())
        mapping: dict[str, tuple[str, str | int | None]] = {}
        expert_modules: dict[str, nn.Module] = {}
        for name in params:
            if online_quant and self._is_online_quant_scale(name):
                continue
            if ".qkv_proj." in name:
                for projection, shard in (
                    ("q_proj", "q"),
                    ("k_proj", "k"),
                    ("v_proj", "v"),
                ):
                    mapping[name.replace(".qkv_proj.", f".{projection}.")] = (
                        name,
                        shard,
                    )
            elif name.endswith(".experts.w13_weight"):
                prefix = name.rsplit(".", 1)[0]
                if prefix not in expert_modules:
                    expert_modules[prefix] = self.get_submodule(prefix)
                mapping[name.replace(".w13_weight", ".gate_up_proj")] = (name, "w13")
            elif name.endswith(".experts.w2_weight"):
                prefix = name.rsplit(".", 1)[0]
                if prefix not in expert_modules:
                    expert_modules[prefix] = self.get_submodule(prefix)
                mapping[name.replace(".w2_weight", ".down_proj")] = (name, "w2")
            elif ".gate_up_proj." in name:
                for projection, shard in (("gate_proj", 0), ("up_proj", 1)):
                    mapping[name.replace(".gate_up_proj.", f".{projection}.")] = (
                        name,
                        shard,
                    )
            else:
                mapping[name] = (name, None)
        if self._initial_weights_loaded:
            self._weight_load_cache = (online_quant, params, mapping, expert_modules)
        return params, mapping, expert_modules

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        online_quant = self.quant_config is not None and not getattr(
            self.quant_config, "is_checkpoint_fp8_serialized", False
        )
        params, mapping, expert_modules = self._get_weight_load_tables(online_quant)
        seen = set()
        loaded_parameters = set()
        for name, weight in weights:
            if name in seen:
                raise ValueError(f"Duplicate checkpoint tensor: {name}")
            per_expert = _PER_EXPERT_WEIGHT.fullmatch(name)
            if per_expert is not None:
                prefix, projection, expert_str = per_expert.groups()
                expert_index = int(expert_str)
                shard = "w13" if projection == "gate_up_proj" else "w2"
                target = f"{prefix}.{'w13_weight' if shard == 'w13' else 'w2_weight'}"
                if target not in params:
                    raise ValueError(f"Unexpected expert checkpoint tensor: {name}")
                param = params[target]
                experts = expert_modules.get(prefix)
                if experts is None:
                    experts = self.get_submodule(prefix)
                    expert_modules[prefix] = experts
                if (
                    self._initial_weights_loaded
                    and param.dtype == torch.float8_e4m3fn
                    and weight.dtype != torch.float8_e4m3fn
                ):
                    self._update_fp8_expert_weight(
                        experts, param, shard, expert_index, weight
                    )
                elif experts.moe_tp_size == 1 and experts.moe_ep_size == 1:
                    dest = param.data[expert_index]
                    if tuple(dest.shape) != tuple(weight.shape):
                        raise ValueError(
                            f"Invalid expert tensor shape for {name}: {weight.shape}, expected {dest.shape}"
                        )
                    dest.copy_(weight)
                else:
                    projections = (
                        zip(("w1", "w3"), weight.chunk(2, dim=0))
                        if shard == "w13"
                        else (("w2", weight),)
                    )
                    for proj, proj_weight in projections:
                        experts.weight_loader(
                            param,
                            proj_weight,
                            f"{prefix}.{projection}.weight",
                            shard_id=proj,
                            expert_id=expert_index,
                        )
                seen.add(name)
                loaded_parameters.add(target)
                continue
            elif name not in mapping:
                raise ValueError(f"Unexpected checkpoint tensor: {name}")
            else:
                pass
            target, shard = mapping[name]
            param = params[target]
            if (
                self._initial_weights_loaded
                and param.dtype == torch.float8_e4m3fn
                and weight.dtype != torch.float8_e4m3fn
            ):
                if shard in ("w13", "w2"):
                    prefix = target.rsplit(".", 1)[0]
                    experts = expert_modules.get(prefix)
                    if experts is None:
                        experts = self.get_submodule(prefix)
                        expert_modules[prefix] = experts
                    for expert_index, expert_weight in enumerate(weight.unbind(0)):
                        self._update_fp8_expert_weight(
                            experts, param, shard, expert_index, expert_weight
                        )
                else:
                    self._update_fp8_linear_weight(target, param, shard, weight)
            elif shard in ("w13", "w2"):
                prefix = target.rsplit(".", 1)[0]
                experts = expert_modules.get(prefix)
                if experts is None:
                    experts = self.get_submodule(prefix)
                    expert_modules[prefix] = experts
                if experts.moe_tp_size == 1 and experts.moe_ep_size == 1:
                    param.weight_loader(param, weight, f"{name}.weight", shard_id=shard)
                else:
                    hidden_size = self.config.language_config.hidden_size
                    expert_width = self.config.prism_moe_ffn_hidden_size
                    expected_shape = (
                        self.config.prism_moe_num_experts,
                        2 * expert_width if shard == "w13" else hidden_size,
                        hidden_size if shard == "w13" else expert_width,
                    )
                    if tuple(weight.shape) != expected_shape:
                        raise ValueError(
                            f"Invalid checkpoint tensor shape for {name}: {weight.shape}, expected {expected_shape}"
                        )
                    else:
                        pass
                    # note (Zhang Yiyang): The fused checkpoint loader does not split gate/up halves or select rank-local experts.
                    for expert_index, expert_weight in enumerate(weight.unbind(0)):
                        projections = (
                            zip(("w1", "w3"), expert_weight.chunk(2, dim=0))
                            if shard == "w13"
                            else (("w2", expert_weight),)
                        )
                        for projection, projection_weight in projections:
                            experts.weight_loader(
                                param,
                                projection_weight,
                                f"{name}.weight",
                                shard_id=projection,
                                expert_id=expert_index,
                            )
            elif shard is not None:
                param.weight_loader(param, weight, shard)
            elif name == "stop_head.weight" or name.endswith(".mlp.gate.weight"):
                if param.shape != weight.shape:
                    raise ValueError(
                        f"Invalid checkpoint tensor shape for {name}: {weight.shape}, expected {param.shape}"
                    )
                else:
                    pass
                param.data.copy_(
                    weight.to(device=param.device, dtype=self.dtype).float()
                )
            else:
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, weight)
            seen.add(name)
            loaded_parameters.add(target)
        if not self._initial_weights_loaded:
            expected_params = {
                name
                for name in params
                if not (online_quant and self._is_online_quant_scale(name))
            }
            missing = set(mapping) - seen
            unloaded = expected_params - loaded_parameters
            if missing or unloaded:
                raise ValueError(
                    f"Incomplete MOSS-TTS MoE checkpoint: missing={sorted(missing)}, "
                    f"unloaded_parameters={sorted(unloaded)}"
                )
            else:
                pass
            self.loaded_checkpoint_tensors = frozenset(seen)
            self._initial_weights_loaded = True
            self._weight_load_cache = (online_quant, params, mapping, expert_modules)

    def decode_with_feedback(self, inputs, positions, forward_batch):
        """Carry a layer's rounded residual into the next norm and sample directly into the frame."""
        buffers = self.decode_inputs
        code_logprobs = inputs.code_logprobs
        hidden = self.prepare_inputs(inputs, decode_target=True)
        prepared = None
        seam_count = 0
        rows = hidden.shape[0]
        frames = hidden.new_empty((rows, self.n_vq), dtype=torch.long)
        stop_logits = None
        incoming = None
        accumulated = None
        block_input = None
        cache_slot = 0
        units = self.topology.execution_units
        for index, unit in enumerate(units):
            repeats = (
                unit.kind == "loop"
                and index > 0
                and units[index - 1].kind == "loop"
                and units[index - 1].index == unit.index
            )
            if repeats:
                residual, extra = block_input, accumulated
            else:
                block_input = hidden
                accumulated = incoming
                residual, extra = incoming, None
            for layer_index in range(unit.layer_start, unit.layer_stop):
                layer = self.transformer.layers[layer_index]
                norm = (
                    layer.post_attention_layernorm
                    if layer.mlp_only
                    else layer.input_layernorm
                )
                if prepared is not None:
                    normalized, residual = prepared
                    prepared = None
                elif residual is None:
                    normalized, residual = norm(hidden), hidden
                else:
                    normalized, residual = residual_rmsnorm(
                        hidden, residual, norm, extra=extra
                    )
                extra = None
                if not layer.mlp_only:
                    layer.self_attn.attn.layer_id = cache_slot
                    cache_slot += 1
                    attention = layer.self_attn(positions, normalized, forward_batch)
                    normalized, residual = residual_rmsnorm(
                        attention, residual, layer.post_attention_layernorm
                    )
                else:
                    pass
                hidden = (
                    layer.mlp(normalized)
                    if isinstance(layer.mlp, MossTTSMoESparseBlock)
                    else layer.mlp(normalized, forward_batch)
                )
            heads = unit.rvq_heads
            if not heads:
                hidden = hidden + residual
                incoming = None
            else:
                prediction_norm = self.prediction_norms[
                    self.topology.prediction_norm_index_by_execution_unit[index]
                ]
                wide = (
                    hidden.new_empty(hidden.shape, dtype=torch.float32)
                    if 1 in heads
                    else None
                )
                normalized, hidden = residual_rmsnorm(
                    hidden, residual, prediction_norm, wide=wide
                )
                if wide is not None:
                    stop_input = wide
                    self.stop_head_stream.wait_stream(torch.cuda.current_stream())
                    with (
                        torch.cuda.stream(self.stop_head_stream),
                        torch.autocast("cuda", enabled=False),
                    ):
                        stop_logits = F.linear(
                            stop_input, self.stop_head.weight.float()
                        )
                else:
                    pass
                logits = [self.audio_lm_heads[h - 1](normalized) for h in heads]
                first, end = heads[0] - 1, heads[-1]
                weights = (
                    tuple(self.audio_weight(h - 1) for h in heads)
                    if index + 1 < len(units)
                    else ()
                )
                incoming = torch.empty_like(hidden) if weights else None
                seam = ()
                if (
                    weights
                    and hidden.shape[1] == 2048
                    and hidden.dtype == torch.bfloat16
                    and self.transformer.layers[units[index + 1].layer_start].mlp_only
                ):
                    next_unit = units[index + 1]
                    layer = self.transformer.layers[next_unit.layer_start]
                    norm = (
                        layer.post_attention_layernorm
                        if layer.mlp_only
                        else layer.input_layernorm
                    )
                    summed, normalized_next = torch.empty_like(
                        hidden
                    ), torch.empty_like(hidden)
                    seam = (hidden, norm.weight, summed, normalized_next)
                    if (
                        unit.kind == next_unit.kind == "loop"
                        and unit.index == next_unit.index
                    ):
                        seam += (block_input,)
                        if (
                            self.topology.reapply_rvq_conditioning_in_loop
                            and accumulated is not None
                        ):
                            seam += (accumulated,)
                        else:
                            pass
                    else:
                        pass
                    prepared = normalized_next, summed
                    seam_count += 1
                else:
                    pass
                sample_seeded_fused(
                    (
                        torch.stack(logits, dim=1)
                        if len(heads) > 1
                        else logits[0][:, None, :]
                    ),
                    temperature=buffers.temperature[:rows],
                    top_p=buffers.top_p[:rows],
                    top_k=buffers.top_k[:rows],
                    seeds=buffers.seeds[:rows],
                    positions=buffers.positions[:rows],
                    repetition_penalty=buffers.penalty[:rows],
                    history=buffers.history[:rows, first:end],
                    position_offset=first,
                    frames=frames[:, first:end],
                    feedback=incoming,
                    weights=weights,
                    arrivals=buffers.arrivals,
                    update_history=True,
                    full_vocab_logprobs=(
                        code_logprobs[:, first:end]
                        if code_logprobs is not None
                        else None
                    ),
                )
                if seam:
                    seam_hidden = hidden
                    if len(seam) >= 5:
                        seam_hidden = seam_hidden + seam[4]
                    else:
                        pass
                    if len(seam) == 6:
                        incoming.copy_(seam[5] + incoming)
                    else:
                        pass
                    summed = seam_hidden + incoming
                    seam[2].copy_(summed)
                    seam[3].copy_(norm(summed))
                else:
                    pass
            if (
                unit.kind == "loop"
                and index + 1 < len(units)
                and units[index + 1].kind == "loop"
                and units[index + 1].index == unit.index
            ):
                if prepared is not None:
                    accumulated = incoming
                elif self.topology.reapply_rvq_conditioning_in_loop:
                    if incoming is not None:
                        accumulated = (
                            incoming if accumulated is None else accumulated + incoming
                        )
                    else:
                        pass
                else:
                    accumulated = incoming
            else:
                pass
        if seam_count and not self.reported_seams:
            import logging

            logging.getLogger(__name__).info(
                "MOSS-TTS MoE native seam normalization at %d decode sites",
                seam_count,
            )
            self.reported_seams = True
        else:
            pass
        assert stop_logits is not None
        torch.cuda.current_stream().wait_stream(self.stop_head_stream)
        return LogitsProcessorOutput(
            next_token_logits=stop_logits,
            customized_info={
                "audio_codes": frames,
                **(
                    {"code_logprobs": code_logprobs}
                    if self.enable_rl and code_logprobs is not None
                    else {}
                ),
            },
        )


class MoEAttentionSlot(nn.Module):
    def __init__(self, attention: RadixAttention, slot: int) -> None:
        super().__init__()
        # note (Zhang Yiyang): Prefill graphs need immutable metadata for each repeated attention call.
        self.attn = copy.copy(attention)
        self.attn.layer_id = slot


class MoEPrefillBody(nn.Module):
    def __init__(self, owner: MossTTSMoESGLangModel, capacity: int) -> None:
        super().__init__()
        self.owner_ref = weakref.ref(owner)
        self.layers = nn.ModuleList(
            MoEAttentionSlot(owner.transformer.layers[layer].self_attn.attn, slot)
            for slot, (_, layer) in enumerate(prism_cache_layout(owner.config))
        )
        self.register_buffer(
            "codes",
            torch.zeros(capacity, owner.n_vq, dtype=torch.long, device=owner.device),
            persistent=False,
        )
        self.register_buffer(
            "mask",
            torch.zeros(capacity, dtype=torch.bool, device=owner.device),
            persistent=False,
        )
        self.capture_inputs = MoEDecodeInputs(
            owner.config, 1, owner.device, enable_rl=owner.enable_rl
        ).for_batch(1)
        self.inputs = self.capture_inputs
        self.mask[0] = True

    def prepare(self, inputs: MoEBatchInputs) -> None:
        self.inputs = inputs
        length = inputs.rows.shape[0]
        self.codes[:length].copy_(inputs.successor_codes)
        self.mask.zero_()
        self.mask[:length].copy_(inputs.successor_mask)
        self.mask.index_fill_(0, inputs.sample_indices, True)

    @eager_on_graph
    def read_site(
        self,
        index: int,
        hidden: torch.Tensor,
        codes: torch.Tensor,
        mask: torch.Tensor,
        frames: torch.Tensor,
        stop_logits: torch.Tensor,
    ) -> torch.Tensor | None:
        owner = self.owner_ref()
        assert owner is not None
        # note (Zhang Yiyang): Read live request indices and sampling parameters at replay, not capture.
        inputs = self.inputs
        heads = owner.topology.execution_units[index].rvq_heads
        site_stop_logits, sampled = owner.sample_audio_heads(index, hidden, inputs)
        if site_stop_logits is not None:
            stop_logits[inputs.sample_indices] = site_stop_logits
        else:
            pass
        for head, selected in sampled:
            frames[inputs.sample_indices, head - 1] = selected
            codes[inputs.sample_indices, head - 1] = selected
        if index == len(owner.topology.execution_units) - 1:
            return None
        else:
            return owner.rvq_feedback(codes, mask, heads)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        owner = self.owner_ref()
        assert owner is not None
        count = input_ids.numel()
        codes = self.codes[:count].clone()
        mask = self.mask[:count]
        frames = torch.zeros_like(codes)
        stop_logits = torch.zeros(count, 2, dtype=torch.float32, device=codes.device)
        slot = 0

        def apply_range(start: int, stop: int, hidden: torch.Tensor) -> torch.Tensor:
            nonlocal slot
            for index in range(start, stop):
                layer = owner.transformer.layers[index]
                if not layer.mlp_only:
                    layer.self_attn.attn.layer_id = slot
                    slot += 1
                else:
                    pass
                hidden = layer(hidden, positions, forward_batch)
            return hidden

        def read_site(index: int, hidden: torch.Tensor) -> torch.Tensor | None:
            if not owner.topology.execution_units[index].rvq_heads:
                return None
            else:
                return self.read_site(index, hidden, codes, mask, frames, stop_logits)

        owner.execute_schedule(input_embeds, apply_range, read_site)
        return frames, stop_logits


EntryClass = MossTTSMoESGLangModel
