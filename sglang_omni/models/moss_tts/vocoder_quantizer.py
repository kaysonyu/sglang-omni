# SPDX-License-Identifier: Apache-2.0
"""Inference-only residual LFQ decode helpers for MOSS-Audio-Tokenizer."""

from __future__ import annotations

import logging

import torch
from torch import nn
from torch.nn import functional as F

from sglang_omni.models.moss_tts.quantizer_kernels import (
    QUANTIZER_GROUP_SIZE,
    add_biased_projections,
    fused_lfq_supported,
)

logger = logging.getLogger(__name__)

# note (zhaochenyang20): the CUDA caching allocator's block alignment, so each sliced conv input starts where the fresh copy F.conv1d makes of a transposed input would.
CONV_INPUT_ALIGNMENT_BYTES = 512
# note (zhaochenyang20): (batch, frames) of a WAV-final row and a streaming step, which cuDNN serves with different GEMM kernels (TF32 and FFMA) on H100, and of one-frame rows and steps, whose uncopied transposed inputs cuDNN runs channels-last.
FUSED_PROLOGUE_CHECK_SHAPES = ((1, 64), (8, 10), (1, 1), (8, 1))


def pointwise_conv1d_parameters(
    module: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not isinstance(module, nn.Conv1d):
        raise TypeError(f"expected Conv1d, got {module.__class__.__name__}")
    else:
        pass
    if (
        module.kernel_size != (1,)
        or module.stride != (1,)
        or module.padding != (0,)
        or module.dilation != (1,)
        or module.groups != 1
    ):
        raise ValueError("cached quantizer decode requires pointwise Conv1d")
    else:
        pass
    weight = module.weight.detach().squeeze(-1).to(dtype=torch.float32)
    bias = None if module.bias is None else module.bias.detach().to(dtype=torch.float32)
    return weight, bias


class MossAudioTokenizerQuantizerDecoder:
    """Cache FP32 codebooks and projections used by residual codec decode."""

    def __init__(self, source: nn.Module) -> None:
        quantizers = list(getattr(source, "quantizers", ()))
        if not quantizers:
            raise ValueError("MOSS quantizer has no residual codebooks")
        else:
            pass

        codebooks: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        biases: list[torch.Tensor | None] = []
        codebook_size = 0
        output_dim = 0
        for quantizer in quantizers:
            codebook = getattr(getattr(quantizer, "codebook", None), "weight", None)
            if not isinstance(codebook, torch.Tensor) or codebook.ndim != 2:
                raise TypeError("MOSS quantizer codebook must be a 2D tensor")
            else:
                pass
            weight, bias = pointwise_conv1d_parameters(quantizer.out_proj)
            if int(codebook.shape[1]) != int(weight.shape[1]):
                raise ValueError("MOSS codebook and projection dimensions do not match")
            else:
                pass
            if not codebooks:
                codebook_size = int(codebook.shape[0])
                output_dim = int(weight.shape[0])
            elif (
                tuple(codebook.shape) != tuple(codebooks[0].shape)
                or int(weight.shape[0]) != output_dim
            ):
                raise ValueError(
                    "MOSS residual codebooks must share input and output sizes"
                )
            else:
                pass
            codebooks.append(codebook.detach().to(dtype=torch.float32))
            weights.append(weight)
            biases.append(bias)

        output_proj = getattr(source, "output_proj", None)
        if isinstance(output_proj, nn.Identity):
            output_weight = None
            output_bias = None
        else:
            output_weight, output_bias = pointwise_conv1d_parameters(output_proj)
            if int(output_weight.shape[1]) != output_dim:
                raise ValueError(
                    "MOSS quantizer output projection has an unexpected input size"
                )
            else:
                pass

        self.num_quantizers = len(quantizers)
        self.codebook_size = codebook_size
        self.output_dim = output_dim
        self.fused_prologue = False
        self.flat_codebooks = torch.stack(codebooks).flatten(0, 1)
        self.weights = tuple(weights)
        self.biases = tuple(biases)
        self.offsets = (
            torch.arange(
                self.num_quantizers,
                device=self.flat_codebooks.device,
                dtype=torch.long,
            )
            * codebook_size
        ).view(-1, 1, 1)
        self.output_weight = output_weight
        self.output_bias = output_bias

    @property
    def device(self) -> torch.device:
        return self.flat_codebooks.device

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim != 3:
            raise ValueError(
                f"MOSS quantizer codes must be [N, B, T], got {tuple(codes.shape)}"
            )
        else:
            pass
        num_quantizers = int(codes.shape[0])
        if num_quantizers <= 0 or num_quantizers > self.num_quantizers:
            raise ValueError(
                "MOSS quantizer codebook count must be within "
                f"[1, {self.num_quantizers}], got {num_quantizers}"
            )
        else:
            pass
        if codes.device != self.flat_codebooks.device:
            raise ValueError(
                "MOSS quantizer codes and cached weights must share one device"
            )
        else:
            pass

        _, batch_size, frames = codes.shape
        embedded = F.embedding(
            codes + self.offsets[:num_quantizers],
            self.flat_codebooks,
        )
        if self.fused_prologue:
            # note (zhaochenyang20): one transposed copy replaces the copy F.conv1d makes of each transposed input, and the bias leaves the conv because PyTorch's cuDNN path adds it after the GEMM anyway.
            transposed_embedded = embedded.transpose(2, 3)
            if transposed_embedded.is_contiguous():
                # note (zhaochenyang20): F.conv1d does not copy a contiguous transpose such as a one-frame input, and cuDNN picks its memory format from these strides, so each level keeps the loop's own view.
                conv_inputs = transposed_embedded
            else:
                codebook_dim = int(embedded.shape[-1])
                slice_elements = batch_size * codebook_dim * frames
                alignment_elements = (
                    CONV_INPUT_ALIGNMENT_BYTES // embedded.element_size()
                )
                slice_stride_elements = (
                    (slice_elements + alignment_elements - 1)
                    // alignment_elements
                    * alignment_elements
                )
                conv_inputs = torch.empty(
                    num_quantizers * slice_stride_elements,
                    device=codes.device,
                    dtype=embedded.dtype,
                ).as_strided(
                    (num_quantizers, batch_size, codebook_dim, frames),
                    (slice_stride_elements, codebook_dim * frames, frames, 1),
                )
                conv_inputs.copy_(transposed_embedded)
            decoded = torch.empty(
                batch_size,
                self.output_dim,
                frames,
                device=codes.device,
                dtype=torch.float32,
            )
            for start in range(0, num_quantizers, QUANTIZER_GROUP_SIZE):
                stop = min(start + QUANTIZER_GROUP_SIZE, num_quantizers)
                add_biased_projections(
                    decoded,
                    [
                        F.conv1d(conv_inputs[index], self.weights[index].unsqueeze(-1))
                        for index in range(start, stop)
                    ],
                    self.biases[start:stop],
                    accumulate=start > 0,
                )
        else:
            decoded = torch.zeros(
                batch_size,
                self.output_dim,
                frames,
                device=codes.device,
                dtype=torch.float32,
            )
            for index in range(num_quantizers):
                decoded.add_(
                    F.conv1d(
                        embedded[index].transpose(1, 2),
                        self.weights[index].unsqueeze(-1),
                        self.biases[index],
                    )
                )
        if self.output_weight is not None:
            decoded = F.conv1d(
                decoded,
                self.output_weight.unsqueeze(-1),
                self.output_bias,
            )
        else:
            pass
        return decoded

    @torch.no_grad()
    def enable_fused_prologue(self, num_quantizers: int | None = None) -> bool:
        """Turn on the fused prologue only if every projection has a bias and it decodes fixed random codes at FUSED_PROLOGUE_CHECK_SHAPES bit for bit like the per-quantizer loop."""
        self.fused_prologue = False
        num_quantizers = (
            self.num_quantizers if num_quantizers is None else num_quantizers
        )
        if not 1 <= num_quantizers <= self.num_quantizers:
            raise ValueError(
                f"num_quantizers must be within [1, {self.num_quantizers}], got {num_quantizers}"
            )
        elif not fused_lfq_supported(self.device):
            return False
        else:
            pass
        if any(bias is None for bias in self.biases):
            logger.warning(
                "MOSS quantizer fused RVQ prologue needs biased projections; "
                "keeping the per-quantizer loop"
            )
            self.fused_prologue = False
            return False
        else:
            pass
        generator = torch.Generator(device=self.device).manual_seed(0)
        mismatched_shapes: list[tuple[int, int]] = []
        for batch_size, frames in FUSED_PROLOGUE_CHECK_SHAPES:
            codes = torch.randint(
                0,
                self.codebook_size,
                (num_quantizers, batch_size, frames),
                generator=generator,
                device=self.device,
            )
            self.fused_prologue = False
            expected = self.decode_codes(codes)
            self.fused_prologue = True
            try:
                if not torch.equal(self.decode_codes(codes), expected):
                    mismatched_shapes.append((batch_size, frames))
                else:
                    pass
            finally:
                self.fused_prologue = False
        self.fused_prologue = not mismatched_shapes
        if mismatched_shapes:
            logger.warning(
                f"MOSS quantizer fused RVQ prologue differs from the per-quantizer "
                f"decode at (batch, frames)={mismatched_shapes}; keeping the loop"
            )
        else:
            pass
        return self.fused_prologue


__all__ = ["MossAudioTokenizerQuantizerDecoder"]
