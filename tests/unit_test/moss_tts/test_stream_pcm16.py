# SPDX-License-Identifier: Apache-2.0
import io
import wave

import numpy as np
import pytest
import torch

from sglang_omni.client.audio import encode_audio, encode_pcm
from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateChunk
from sglang_omni.models.moss_tts.codec_session import CodecStreamSession
from sglang_omni.serve.speech_streaming import SpeechAudioStream
from sglang_omni.utils.audio_payload import audio_waveform_payload


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("channels,samples", [(1, 513), (2, 1025)])
def test_stream_readback_and_standard_audio_payload(channels, samples):
    device = torch.device("cuda", torch.cuda.device_count() - 1)
    audio = torch.randn(3, samples, channels, device=device).transpose(1, 2)
    audio[1, 0, :4] = audio.new_tensor([float("nan"), float("inf"), float("-inf"), 0.5])
    session = CodecStreamSession.__new__(CodecStreamSession)
    session.stream_output_pcm16 = False
    fp32 = session.read_audio(audio)
    session.stream_output_pcm16 = True
    pcm = session.read_audio(audio)
    assert pcm.dtype == torch.int16 and pcm.shape == audio.shape and pcm.is_pinned()
    retained = pcm.clone()
    session.read_audio(audio + 0.25)
    torch.testing.assert_close(pcm, retained, rtol=0, atol=0)
    trimmed = pcm[1, :, 2:]
    payload = audio_waveform_payload(trimmed, sample_rate=48000, keep_channels=True)
    chunk = GenerateChunk(request_id="pcm")
    Client.set_audio_data(chunk, payload)
    np.testing.assert_array_equal(chunk.audio_data, trimmed.numpy())
    expected = encode_pcm(fp32[1, :, 2:].numpy(), 48000)
    stream = SpeechAudioStream(output_sample_rate=None, speed=1)
    assert stream.push(chunk) == expected
    assert (stream.emitted_samples, stream.sample_rate, stream.channels) == (
        samples - 2,
        48000,
        channels,
    )
    chunk.finish_reason = "stop"
    terminal = SpeechAudioStream(output_sample_rate=None, speed=1)
    terminal.emitted_samples = 17
    assert terminal.push(chunk) == expected[17 * channels * 2 :]
    wav = encode_audio(chunk.audio_data, sample_rate=48000).audio_bytes
    with wave.open(io.BytesIO(wav)) as file:
        assert file.getnchannels() == channels
        assert file.readframes(samples) == expected
    scaled = encode_audio(
        chunk.audio_data, response_format="pcm", speed=1.5
    ).audio_bytes
    reference = encode_audio(
        trimmed.numpy().astype(np.float32) / 32768, response_format="pcm", speed=1.5
    ).audio_bytes
    assert scaled == reference
