# SPDX-License-Identifier: Apache-2.0
"""Configurable rendezvous ranges retain native exclusive port claims."""

import pytest

from sglang_omni.pipeline import mp_runner


def test_environment_selects_a_port_range(monkeypatch: pytest.MonkeyPatch) -> None:
    port_claims: list[tuple[int, int]] = []

    def claim(first_port: int, port_probe_count: int) -> int:
        port_claims.append((first_port, port_probe_count))
        return first_port

    monkeypatch.setenv("SGLANG_OMNI_NCCL_PORT_BASE", "48000")
    monkeypatch.setattr(mp_runner, "claim_tcp_port", claim)
    port_allocator = mp_runner.NcclPortAllocator()
    assert [port_allocator.allocate(), port_allocator.allocate()] == [48000, 48001]
    assert port_claims == [
        (48000, mp_runner.NCCL_PORT_SPAN),
        (48001, mp_runner.NCCL_PORT_SPAN),
    ]
    assert mp_runner.NcclPortAllocator(49000).allocate() == 49000


@pytest.mark.parametrize("port_text", ["0", "-1", "65536", "invalid"])
def test_invalid_port_ranges_fail_early(
    port_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_NCCL_PORT_BASE", port_text)
    with pytest.raises(ValueError):
        mp_runner.NcclPortAllocator()


def test_last_tcp_port_has_a_bounded_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    def claim(first_port: int, port_probe_count: int) -> int:
        assert (first_port, port_probe_count) == (65535, 1)
        return first_port

    monkeypatch.setattr(mp_runner, "claim_tcp_port", claim)
    assert mp_runner.NcclPortAllocator(65535).allocate() == 65535
