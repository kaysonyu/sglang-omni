# SPDX-License-Identifier: Apache-2.0
"""Native stereo remains interleaved through streaming and codec wrappers."""

import struct

import numpy as np
import pytest

from sglang_omni.client.audio import encode_audio, select_audio_delta
from sglang_omni.client.types import GenerateChunk
from sglang_omni.serve.speech_streaming import (
    SpeechAudioStream,
    create_streaming_wav_header,
)


@pytest.mark.parametrize("output_rate", [None, 24000])
def test_stereo_stream_preserves_channels_and_resampling(output_rate):
    signal = np.stack((np.full(4800, 0.25), np.full(4800, -0.5))).astype(np.float32)
    stream = SpeechAudioStream(output_sample_rate=output_rate, speed=1.0)
    blocks = [
        stream.push(
            GenerateChunk(
                request_id="stereo",
                audio_data=signal[:, offset : offset + 1200],
                sample_rate=48000,
            )
        )
        for offset in range(0, 4800, 1200)
    ]
    blocks.append(stream.finish())
    samples = np.frombuffer(
        b"".join(block for block in blocks if block), dtype=np.int16
    ).reshape(-1, 2)
    assert stream.channels == 2
    assert len(samples) == (output_rate or 48000) // 10
    assert np.mean(samples[100:-100, 0]) > 0
    assert np.mean(samples[100:-100, 1]) < 0
    header = create_streaming_wav_header(stream.sample_rate, stream.channels)
    assert struct.unpack_from("<H", header, 22)[0] == 2
    assert struct.unpack_from("<I", header, 28)[0] == stream.sample_rate * 4
    delta, count = select_audio_delta(signal, emitted_samples=1200, is_terminal=True)
    assert count == 4800
    np.testing.assert_array_equal(delta, signal[:, 1200:])


def test_nonstreaming_stereo_pcm_and_wav_roundtrip():
    waveform = np.array([[0.25, -0.25], [-0.5, 0.5]], dtype=np.float32)
    pcm = encode_audio(waveform, response_format="pcm", sample_rate=48000)
    decoded = np.frombuffer(pcm.audio_bytes, dtype=np.int16).reshape(-1, 2).T
    np.testing.assert_allclose(decoded / 32767, waveform, atol=1 / 32767)
    wav = encode_audio(waveform, response_format="wav", sample_rate=48000)
    assert struct.unpack_from("<H", wav.audio_bytes, 22)[0] == 2
