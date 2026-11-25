# SPDX-License-Identifier: Apache-2.0
"""Residual normalization preserving MOSS-TTS MoE's intermediate rounding."""

import struct
from functools import lru_cache

import torch
import triton
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.layernorm import RMSNorm
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout

WARP_SIZE = 32
VALUES_PER_VECTOR = 8
ROWS_PER_BLOCK = 4
SINGLE_WARP_MAX_HIDDEN_SIZE = 3072


@lru_cache(maxsize=None)
def rmsnorm_assembly(values: int, hidden_size: int, epsilon: float) -> tuple[str, str]:
    # note (Zhang Yiyang): Preserve the unfused norm's serial FMA and butterfly order.
    instructions = [
        "{",
        ".reg .f32 accumulator, peer, inverse;",
        "mov.f32 accumulator, 0f00000000;",
    ]
    instructions.extend(
        f"fma.rn.f32 accumulator, ${values + index}, ${values + index}, accumulator;"
        for index in range(values)
    )
    for offset in (1, 2, 4, 8, 16):
        instructions.extend(
            (
                f"shfl.sync.bfly.b32 peer, accumulator, {offset}, 31, -1;",
                "add.rn.f32 accumulator, accumulator, peer;",
            )
        )
    epsilon_bits = "0f" + struct.pack(">f", epsilon).hex()
    if hidden_size & (hidden_size - 1) == 0:
        scale_bits = "0f" + struct.pack(">f", 1.0 / hidden_size).hex()
        instructions.append(
            f"fma.rn.f32 accumulator, accumulator, {scale_bits}, {epsilon_bits};"
        )
    else:
        hidden_bits = "0f" + struct.pack(">f", hidden_size).hex()
        instructions.extend(
            (
                f"div.rn.f32 accumulator, accumulator, {hidden_bits};",
                f"add.rn.f32 accumulator, accumulator, {epsilon_bits};",
            )
        )
    instructions.append("rsqrt.approx.ftz.f32 inverse, accumulator;")
    instructions.extend(f"mov.f32 ${index}, inverse;" for index in range(values))
    instructions.append("}")
    return "\n".join(instructions), ",".join(["=f"] * values + ["f"] * values)


@gluon.jit
def residual_rmsnorm_kernel(
    inputs,
    residual,
    weight,
    normalized,
    summed,
    rows,
    HIDDEN: gl.constexpr,
    VALUES: gl.constexpr,
    ASSEMBLY: gl.constexpr,
    CONSTRAINTS: gl.constexpr,
    WARP_SIZE: gl.constexpr = WARP_SIZE,
    VALUES_PER_VECTOR: gl.constexpr = VALUES_PER_VECTOR,
    ROWS_PER_BLOCK: gl.constexpr = ROWS_PER_BLOCK,
    extra=None,
    wide=None,
    HAS_EXTRA: gl.constexpr = False,
    HAS_WIDE: gl.constexpr = False,
):
    layout: gl.constexpr = BlockedLayout(
        [1, VALUES_PER_VECTOR], [1, WARP_SIZE], [ROWS_PER_BLOCK, 1], [1, 0]
    )
    row = gl.program_id(0) * ROWS_PER_BLOCK + gl.arange(
        0, ROWS_PER_BLOCK, layout=SliceLayout(1, layout)
    )
    column = gl.arange(0, VALUES * WARP_SIZE, layout=SliceLayout(0, layout))
    offset = row[:, None] * HIDDEN + column[None, :]
    mask = (row[:, None] < rows) & (column[None, :] < HIDDEN)
    value = gl.load(inputs + offset, mask, other=0).to(gl.float32)
    previous = gl.load(residual + offset, mask, other=0).to(gl.float32)
    # note (Zhang Yiyang): The unfused path materializes the BF16 sum before RMSNorm.
    value = (value + previous).to(summed.dtype.element_ty)
    if HAS_EXTRA:
        addition = gl.load(extra + offset, mask, other=0).to(gl.float32)
        value = (value.to(gl.float32) + addition).to(summed.dtype.element_ty)
    else:
        pass
    inverse = gl.inline_asm_elementwise(
        ASSEMBLY,
        constraints=CONSTRAINTS,
        args=[value.to(gl.float32)],
        dtype=gl.float32,
        is_pure=True,
        pack=VALUES,
    )
    scale = gl.load(weight + column, column < HIDDEN, other=0).to(gl.float32)
    result = (value.to(gl.float32) * inverse) * scale[None, :]
    gl.store(summed + offset, value, mask)
    gl.store(normalized + offset, result, mask)
    if HAS_WIDE:
        gl.store(
            wide + offset, result.to(normalized.dtype.element_ty).to(gl.float32), mask
        )
    else:
        pass


def residual_rmsnorm(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    norm: RMSNorm,
    *,
    extra: torch.Tensor | None = None,
    wide: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized and summed hidden states without overwriting either input."""
    hidden_size = inputs.shape[-1]
    if (
        inputs.is_cuda
        and inputs.dtype == torch.bfloat16
        and 0 < hidden_size <= SINGLE_WARP_MAX_HIDDEN_SIZE
        and hidden_size % (WARP_SIZE * VALUES_PER_VECTOR) == 0
        and not is_batch_invariant_mode_enabled()
    ):
        normalized = torch.empty_like(inputs)
        summed = torch.empty_like(inputs)
        values = triton.next_power_of_2(hidden_size // WARP_SIZE)
        assembly, constraints = rmsnorm_assembly(
            values, hidden_size, norm.variance_epsilon
        )
        residual_rmsnorm_kernel[(triton.cdiv(inputs.shape[0], ROWS_PER_BLOCK),)](
            inputs,
            residual,
            norm.weight,
            normalized,
            summed,
            inputs.shape[0],
            hidden_size,
            values,
            assembly,
            constraints,
            extra=extra,
            wide=wide,
            HAS_EXTRA=extra is not None,
            HAS_WIDE=wide is not None,
            num_warps=ROWS_PER_BLOCK,
            enable_fp_fusion=False,
        )
        return normalized, summed
    else:
        summed = inputs + residual
        if extra is not None:
            summed = summed + extra
        else:
            pass
        normalized = norm(summed)
        if wide is not None:
            wide.copy_(normalized)
        else:
            pass
        return normalized, summed
