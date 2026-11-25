# SPDX-License-Identifier: Apache-2.0
"""Write the padded tails of MOSS-TTS MoE's decode graph inputs in the same grouped copy as the batch rows."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import NamedTuple

import torch
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    FillContext,
    GraphSlot,
    PaddingPolicy,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

RESET_POLICIES = (PaddingPolicy.ZERO, PaddingPolicy.FILL_SENTINEL)


def reset_value(slot: GraphSlot) -> int:
    return 0 if slot.padding_policy == PaddingPolicy.ZERO else slot.pad_value


class BatchRowCopy(NamedTuple):
    position: int
    slot_name: str
    shape: torch.Size


class MirrorRowCopy(NamedTuple):
    slot_name: str
    destination: torch.Tensor


@dataclass(kw_only=True)
class PaddedFillPlan:
    """The device ops of a padded fill at one size pair, which only the batch-row sources change between steps."""

    destinations: list[torch.Tensor]
    # note (zhaochenyang20): a batch-row position holds its own destination until bind puts that step's source there.
    sources: list[torch.Tensor]
    batch_rows: list[BatchRowCopy]
    mirror_rows: list[MirrorRowCopy]
    absent_slot_names: list[str]
    mirror_resets: list[tuple[GraphSlot, int, int]]
    post_fill_slots: list[GraphSlot]
    dtype: torch.dtype
    device: torch.device

    def bind(
        self, forward_batch: ForwardBatch
    ) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]] | None:
        """This step's foreach sources and mirror copies, or None when the batch no longer carries the tensors the plan was built for."""
        sources = self.sources.copy()
        for position, slot_name, shape in self.batch_rows:
            source = getattr(forward_batch, slot_name, None)
            if (
                not isinstance(source, torch.Tensor)
                or source.shape != shape
                or source.dtype != self.dtype
                or source.device != self.device
                or not source.is_contiguous()
            ):
                return None
            else:
                sources[position] = source
        mirror_copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        for slot_name, destination in self.mirror_rows:
            source = getattr(forward_batch, slot_name, None)
            if isinstance(source, torch.Tensor):
                mirror_copies.append((destination, source))
            else:
                return None
        for slot_name in self.absent_slot_names:
            if isinstance(getattr(forward_batch, slot_name, None), torch.Tensor):
                return None
            else:
                pass
        return sources, mirror_copies


class PaddedTailCopyRegistry(CudaGraphBufferRegistry):
    """Decode registry whose padded fills copy each reset tail from a constant row inside the batch-row copy."""

    constant_rows: dict[tuple[torch.dtype, int], torch.Tensor]
    fill_plans: dict[tuple[int, int, int, int], PaddedFillPlan]
    warned_fallback: bool = False

    @classmethod
    def adopt(cls, registry: CudaGraphBufferRegistry) -> PaddedTailCopyRegistry:
        """Share the slots and buffers of the registry the decode graph runner captured with."""
        adopted = cls(
            device=registry.device,
            max_bs=registry.max_bs,
            max_num_tokens=registry.max_num_tokens,
        )
        adopted.constant_rows = {}
        adopted.fill_plans = {}
        registered_slots = (
            registry._slots
        )  # noqa: leading-underscore  # SGLang registry contract, disabled slots included
        for slot in registered_slots.values():
            assert (
                slot.source_fn is None
            ), f"decode slot {slot.name} copies from a side source, which the tail copy does not gather"
            adopted.register_slot(slot, bind=slot.buffer)
            if (
                slot.enabled
                and slot.padding_policy in RESET_POLICIES
                and slot.device is None
            ):
                row_key = (slot.dtype, reset_value(slot))
                row = adopted.constant_rows.get(row_key)
                if row is None or row.numel() < slot.buffer.numel():
                    adopted.constant_rows[row_key] = torch.full(
                        (slot.buffer.numel(),),
                        row_key[1],
                        dtype=slot.dtype,
                        device=slot.buffer.device,
                    )
                else:
                    pass
            else:
                pass
        return adopted

    def fill_from(
        self,
        forward_batch: ForwardBatch,
        *,
        raw_bs: int,
        padded_bs: int,
        raw_num_tokens: int,
        padded_num_tokens: int,
        pp_proxy_tensors: object | None = None,
        skip_slots: frozenset[str] = frozenset(),
    ) -> None:
        if (
            skip_slots
            or pp_proxy_tensors is not None
            or (raw_bs >= padded_bs and raw_num_tokens >= padded_num_tokens)
        ):
            super().fill_from(
                forward_batch,
                raw_bs=raw_bs,
                padded_bs=padded_bs,
                raw_num_tokens=raw_num_tokens,
                padded_num_tokens=padded_num_tokens,
                pp_proxy_tensors=pp_proxy_tensors,
                skip_slots=skip_slots,
            )
            return
        else:
            pass
        plan_key = (raw_bs, padded_bs, raw_num_tokens, padded_num_tokens)
        reuses_plan = pp_proxy_tensors is None
        plan = self.fill_plans.get(plan_key) if reuses_plan else None
        bound_copies = None if plan is None else plan.bind(forward_batch)
        if bound_copies is None:
            plan = self.plan_padded_fill(
                forward_batch,
                raw_bs=raw_bs,
                padded_bs=padded_bs,
                raw_num_tokens=raw_num_tokens,
                padded_num_tokens=padded_num_tokens,
            )
            if plan is None:
                super().fill_from(
                    forward_batch,
                    raw_bs=raw_bs,
                    padded_bs=padded_bs,
                    raw_num_tokens=raw_num_tokens,
                    padded_num_tokens=padded_num_tokens,
                    pp_proxy_tensors=pp_proxy_tensors,
                    skip_slots=skip_slots,
                )
                return
            elif reuses_plan:
                self.fill_plans[plan_key] = plan
            else:
                pass
            bound_copies = plan.bind(forward_batch)
            assert bound_copies is not None
        else:
            pass
        sources, mirror_copies = bound_copies
        for slot, raw_rows, padded_rows in plan.mirror_resets:
            slot.reset_padding(raw_rows, padded_rows)
        torch._foreach_copy_(
            plan.destinations, sources
        )  # noqa: leading-underscore  # torch has no public foreach copy
        for destination, source in mirror_copies:
            destination.copy_(source)
        fill_context = FillContext(
            raw_bs=raw_bs,
            padded_bs=padded_bs,
            raw_num_tokens=raw_num_tokens,
            padded_num_tokens=padded_num_tokens,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        for slot in plan.post_fill_slots:
            slot.post_fill(slot.buffer, forward_batch, fill_context)

    def plan_padded_fill(
        self,
        forward_batch: ForwardBatch,
        *,
        raw_bs: int,
        padded_bs: int,
        raw_num_tokens: int,
        padded_num_tokens: int,
    ) -> PaddedFillPlan | None:
        """Plan a padded fill as one foreach copy, or return None after one warning when this batch needs SGLang's fill."""
        copy_slot_names: list[str] = []
        destinations: list[torch.Tensor] = []
        sources: list[torch.Tensor] = []
        batch_rows: list[BatchRowCopy] = []
        mirror_rows: list[MirrorRowCopy] = []
        absent_slot_names: list[str] = []
        mirror_resets: list[tuple[GraphSlot, int, int]] = []
        enabled_slots = [self.get_slot(name) for name in self.slot_names()]
        for slot in enabled_slots:
            if slot.buffer is None:
                continue
            else:
                pass
            raw_rows = slot._raw_n(
                raw_bs, raw_num_tokens
            )  # noqa: leading-underscore  # SGLang GraphSlot contract
            padded_rows = slot._padded_n(
                padded_bs, padded_num_tokens
            )  # noqa: leading-underscore  # SGLang GraphSlot contract
            if slot.padding_policy not in RESET_POLICIES or raw_rows >= padded_rows:
                pass
            elif slot.device is not None:
                mirror_resets.append((slot, raw_rows, padded_rows))
            else:
                if slot.slice_fn is None:
                    tail = slot.buffer[raw_rows:padded_rows]
                else:
                    padded_view = slot.slice_fn(slot.buffer, padded_rows)
                    tail = (
                        padded_view[..., raw_rows:padded_rows]
                        if padded_view.dim() > 1
                        else padded_view[raw_rows:padded_rows]
                    )
                row = self.constant_rows[(slot.dtype, reset_value(slot))]
                for tail_part in (
                    [tail.view(-1)] if tail.is_contiguous() else tail.unbind(0)
                ):
                    copy_slot_names.append(slot.name)
                    destinations.append(tail_part)
                    sources.append(row[: tail_part.numel()])
            source = (
                getattr(forward_batch, slot.name, None) if slot.copy_from_fb else None
            )
            if not isinstance(source, torch.Tensor):
                if slot.copy_from_fb:
                    absent_slot_names.append(slot.name)
                else:
                    pass
                continue
            elif slot.slice_fn is not None:
                destination = slot.slice_fn(slot.buffer, raw_rows)
            elif slot.axis == "none":
                destination = slot.buffer
            else:
                destination = slot.buffer[:raw_rows]
            if slot.device is not None:
                mirror_rows.append(MirrorRowCopy(slot.name, destination))
            else:
                batch_rows.append(
                    BatchRowCopy(len(destinations), slot.name, destination.shape)
                )
                copy_slot_names.append(slot.name)
                destinations.append(destination)
                sources.append(source)
        # note (zhaochenyang20): a foreach copy over contiguous tensors of one dtype on one device is a single kernel, where SGLang launches a fill per reset tail before its grouped copy.
        ungroupable_copy = next(
            (
                (slot_name, destination, source)
                for slot_name, destination, source in zip(
                    copy_slot_names, destinations, sources
                )
                if destination.shape != source.shape
                or any(
                    tensor.dtype != destinations[0].dtype
                    or tensor.device != destinations[0].device
                    or not tensor.is_contiguous()
                    for tensor in (destination, source)
                )
            ),
            None,
        )
        if destinations and ungroupable_copy is None:
            for batch_row in batch_rows:
                sources[batch_row.position] = destinations[batch_row.position]
            return PaddedFillPlan(
                destinations=destinations,
                sources=sources,
                batch_rows=batch_rows,
                mirror_rows=mirror_rows,
                absent_slot_names=absent_slot_names,
                mirror_resets=mirror_resets,
                post_fill_slots=[
                    slot
                    for slot in enabled_slots
                    if slot.buffer is not None and slot.post_fill is not None
                ],
                dtype=destinations[0].dtype,
                device=destinations[0].device,
            )
        elif self.warned_fallback:
            return None
        elif ungroupable_copy is None:
            self.warned_fallback = True
            logger.warning(
                "MOSS-TTS MoE padded decode fills keep SGLang's fill: no device buffer takes a reset tail or batch rows"
            )
            return None
        else:
            self.warned_fallback = True
            slot_name, destination, source = ungroupable_copy
            logger.warning(
                f"MOSS-TTS MoE padded decode fills keep a fill per reset tail: one foreach copy needs contiguous {destinations[0].dtype} tensors on {destinations[0].device} of matching shapes, but {slot_name} copies {source.dtype} on {source.device} shape {tuple(source.shape)} contiguous={source.is_contiguous()} into {destination.dtype} on {destination.device} shape {tuple(destination.shape)} contiguous={destination.is_contiguous()}"
            )
            return None
