# SPDX-License-Identifier: Apache-2.0
"""Initialize native encoding on its serving thread before accepting requests."""

import concurrent.futures
import logging
import time

import torch

from sglang_omni.models.moss_tts.reference_encoder import (
    MossAudioReference,
    MossReferenceEncoder,
)

logger = logging.getLogger(__name__)


def warm_reference_encoder(reference: MossReferenceEncoder) -> None:
    encoder = reference.hook.audio_encoder
    if torch.device(encoder.device).type != "cuda":
        return
    else:
        pass
    started = time.perf_counter()
    waveform = torch.zeros(reference.number_channels, reference.sample_rate)
    with torch.cuda.stream(reference.hook.stream):
        prepared = encoder.prepare_waveform(
            waveform, reference.sample_rate, pin_upload=True
        )
    assert reference.batch_queue is not None
    for batch_size in dict.fromkeys((1, reference.max_batch_size)):
        futures = []
        with reference.lock:
            if reference.closed:
                raise RuntimeError("MOSS-TTS reference encoder is closed")
            else:
                pass
            for index in range(batch_size):
                item = MossAudioReference(
                    source=f"encoder-warmup:{batch_size}:{index}",
                    content_key=None,
                    waveform=prepared,
                )
                future = concurrent.futures.Future()
                futures.append(future)
                # note (Zhang Yiyang): Bypass the reference cache while using the serving thread and stream.
                reference.batch_queue.put((item, future))
        for future in futures:
            future.result(timeout=reference.timeout_s)
    logger.info(
        "MOSS-TTS MoE native reference encoder warmed before readiness: %.3f s",
        time.perf_counter() - started,
    )
