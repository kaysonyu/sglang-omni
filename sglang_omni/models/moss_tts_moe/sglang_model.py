# SPDX-License-Identifier: Apache-2.0
"""SGLang execution for MOSS-TTS MoE."""

from __future__ import annotations

import copy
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
from torch import nn
from transformers import PretrainedConfig

from sglang_omni.models.moss_tts.channel_embedding import ChannelEmbeddingTables
from sglang_omni.models.moss_tts.sampling_kernels import (
    MAX_FUSED_SAMPLE_VOCAB,
    sample_seeded_branchless,
    sample_seeded_fused,
)
from sglang_omni.models.moss_tts_moe.config import prism_cache_layout
from sglang_omni.models.moss_tts_moe.moe import MossTTSMoESparseBlock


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


class MoEDecodeInputs:
    """Stable typed inputs and per-request sampling buffers for decode graphs."""

    def __init__(
        self, config: PretrainedConfig, capacity: int, device: torch.device
    ) -> None:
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
        self.temperature = torch.ones(capacity, device=device)
        self.top_p = torch.ones(capacity, device=device)
        self.top_k = torch.ones(capacity, dtype=torch.long, device=device)
        self.seeds = torch.zeros(capacity, dtype=torch.long, device=device)
        self.positions = torch.zeros(capacity, dtype=torch.long, device=device)
        self.penalty = torch.ones(capacity, device=device)
        self.history = torch.zeros(
            capacity,
            config.n_vq,
            config.speech_vocab_size,
            dtype=torch.bool,
            device=device,
        )

    def for_batch(self, batch_size: int) -> MoEBatchInputs:
        sample_tokens = (
            sample_seeded_fused
            if self.rows.is_cuda and self.history.shape[-1] <= MAX_FUSED_SAMPLE_VOCAB
            else sample_seeded_branchless
        )

        def sample(logits: torch.Tensor, channel: int) -> torch.Tensor:
            penalty = self.penalty[:batch_size, None]
            logits = torch.where(
                self.history[:batch_size, channel],
                torch.where(logits < 0, logits * penalty, logits / penalty),
                logits,
            )
            return sample_tokens(
                logits,
                temperature=self.temperature[:batch_size],
                top_p=self.top_p[:batch_size],
                top_k=self.top_k[:batch_size],
                seeds=self.seeds[:batch_size],
                positions=self.positions[:batch_size] + channel,
            )

        return MoEBatchInputs(
            rows=self.rows[:batch_size],
            item_kind=self.item_kind[:batch_size],
            audio_role=self.audio_role[:batch_size],
            retention=self.retention[:batch_size],
            successor_mask=self.successor_mask[:batch_size],
            successor_codes=self.successor_codes[:batch_size],
            sample_indices=self.sample_indices[:batch_size],
            sample=sample,
        )


class MoEDecoderLayer(nn.Module):
    def __init__(
        self, config: PretrainedConfig, *, layer_id: int, mlp_only: bool
    ) -> None:
        super().__init__()
        self.mlp_only = mlp_only
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = Qwen3MLP(
            config.hidden_size, config.intermediate_size, config.hidden_act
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
                rms_norm_eps=config.rms_norm_eps,
                attention_bias=config.attention_bias,
            )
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
    def __init__(self, config: PretrainedConfig) -> None:
        super().__init__()
        language = config.language_config
        self.embed_tokens = nn.Embedding(language.vocab_size, language.hidden_size)
        self.layers = nn.ModuleList(
            MoEDecoderLayer(
                language,
                layer_id=index,
                mlp_only=index in config.prism_mlp_only_layers,
            )
            for index in range(config.prism_topology.num_layers)
        )

        for index in config.prism_moe_layers:
            self.layers[index].mlp = MossTTSMoESparseBlock(config, index)


class MossTTSMoESGLangModel(nn.Module):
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
        if quant_config is not None:
            raise ValueError("MOSS-TTS MoE does not support quantized weights yet")
        else:
            pass
        self.config = config
        self.topology = config.prism_topology
        self.n_vq = config.n_vq
        self.hidden_size = config.language_config.hidden_size
        self.transformer = MoETransformer(config)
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
        self.channel_embedding_tables = ChannelEmbeddingTables()
        self.register_buffer(
            "input_rvq_mask",
            torch.tensor(
                [
                    channel + 1 in config.prism_input_rvq_channels
                    for channel in range(self.n_vq)
                ],
                dtype=torch.bool,
                device=self.device,
            ),
            persistent=False,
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

    def prepare_inputs(self, inputs: MoEBatchInputs) -> torch.Tensor:
        text = inputs.item_kind.eq(0)
        active = text & inputs.rows[:, 0].ne(self.config.text_pad_idx)
        if inputs.rows.is_cuda:
            weights = [
                self.transformer.embed_tokens.weight,
                *[self.audio_weight(channel) for channel in range(self.n_vq)],
            ]
            if self.channel_embedding_tables.refresh(weights):
                audio_active = ~text[:, None] & (
                    inputs.audio_role.ne(2)[:, None]
                    | (inputs.retention & self.input_rvq_mask)
                )
                active_columns = torch.cat((active[:, None], audio_active), dim=1)
                return self.channel_embedding_tables.embed(
                    inputs.rows.masked_fill(~active_columns, -1), weights
                )
            else:
                pass
        else:
            pass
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
                    customized_info={"audio_codes": frames[inputs.sample_indices]},
                )
            finally:
                self.model.inputs = self.model.capture_inputs
        else:
            pass
        if self.decode_inputs is not None and forward_batch.forward_mode.is_decode():
            inputs = self.decode_inputs.for_batch(input_ids.numel())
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
            customized_info={"audio_codes": frames},
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        mapping = {}
        for name in params:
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
                mapping[name.replace(".w13_weight", ".gate_up_proj")] = (name, "w13")
            elif name.endswith(".experts.w2_weight"):
                mapping[name.replace(".w2_weight", ".down_proj")] = (name, "w2")
            elif ".gate_up_proj." in name:
                for projection, shard in (("gate_proj", 0), ("up_proj", 1)):
                    mapping[name.replace(".gate_up_proj.", f".{projection}.")] = (
                        name,
                        shard,
                    )
            else:
                mapping[name] = (name, None)
        seen = set()
        loaded_parameters = set()
        for name, weight in weights:
            if name in seen:
                raise ValueError(f"Duplicate checkpoint tensor: {name}")
            elif name not in mapping:
                raise ValueError(f"Unexpected checkpoint tensor: {name}")
            else:
                pass
            target, shard = mapping[name]
            param = params[target]
            if shard in ("w13", "w2"):
                param.weight_loader(param, weight, f"{name}.weight", shard_id=shard)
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
        missing = set(mapping) - seen
        unloaded = set(params) - loaded_parameters
        if missing or unloaded:
            raise ValueError(
                f"Incomplete MOSS-TTS MoE checkpoint: missing={sorted(missing)}, "
                f"unloaded_parameters={sorted(unloaded)}"
            )
        else:
            pass
        self.loaded_checkpoint_tensors = frozenset(seen)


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
        self.capture_inputs = MoEDecodeInputs(owner.config, 1, owner.device).for_batch(
            1
        )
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
