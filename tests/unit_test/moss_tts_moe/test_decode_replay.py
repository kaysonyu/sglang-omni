# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.cuda_graph_buffer_registry import build_decode_registry

from sglang_omni.models.moss_tts_moe.decode_bookkeeping import (
    advance_decode_rows,
    compile_decode_rows_launch,
)
from sglang_omni.models.moss_tts_moe.decode_graph_inputs import PaddedTailCopyRegistry


@pytest.mark.parametrize(
    "skip_slots", [frozenset(), frozenset({"input_ids", "seq_lens", "seq_lens_cpu"})]
)
def test_padded_replay_matches_stock_across_bucket_switches(skip_slots):
    kwargs = dict(
        device=torch.device("cpu"),
        max_bs=16,
        max_num_token=16,
        seq_len_fill_value=1,
        cache_loc_dtype=torch.int64,
        share_pool=False,
    )
    stock = build_decode_registry(**kwargs)
    folded = PaddedTailCopyRegistry.adopt(build_decode_registry(**kwargs))
    for step, (rows, bucket) in enumerate([(5, 8), (3, 4), (5, 8), (8, 8)]):
        values = torch.arange(rows, dtype=torch.int64) + step
        fb = SimpleNamespace(
            input_ids=values,
            positions=values,
            out_cache_loc=values,
            req_pool_indices=values,
            seq_lens=values + 1,
            seq_lens_cpu=values + 1,
        )
        for reg in (stock, folded):
            for name in reg.slot_names():
                reg.get_slot(name).buffer.fill_(17)
            reg.fill_from(
                fb,
                raw_bs=rows,
                padded_bs=bucket,
                raw_num_tokens=rows,
                padded_num_tokens=bucket,
                skip_slots=skip_slots,
            )
        for name in stock.slot_names():
            assert torch.equal(
                stock.get_slot(name).buffer, folded.get_slot(name).buffer
            )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_row_updates_preserve_pending_lengths_and_other_slots():
    mapping = torch.full((16, 100), -1, device="cuda", dtype=torch.int32)
    ids = torch.tensor([7, 1, 3], device="cuda")
    lengths = torch.tensor([18, 4, 22], device="cuda")
    original = lengths + 2
    allocation = torch.arange(10, 14, device="cuda")[1:]
    expected = mapping.clone()
    expected[ids, lengths] = allocation.int()
    launcher = compile_decode_rows_launch(mapping)
    for launch in (None, launcher):
        mapping.fill_(-1)
        new, new_original = advance_decode_rows(
            mapping, ids, lengths, original, allocation, launch
        )
        assert torch.equal(mapping, expected)
        assert new.tolist() == [19, 5, 23] and new_original.tolist() == [21, 7, 25]
        assert lengths.tolist() == [18, 4, 22] and original.tolist() == [20, 6, 24]
