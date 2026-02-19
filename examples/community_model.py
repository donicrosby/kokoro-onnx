"""
Load Kokoro from Hugging Face Hub (onnx-community) and generate audio.

  uv add kokoro-onnx[hf] soundfile
  uv run examples/community_model.py
"""

import numpy as np
import soundfile as sf

from kokoro_onnx import Kokoro

kokoro = Kokoro.from_pretrained(
    "onnx-community/Kokoro-82M-v1.0-ONNX",
    model_filename="onnx/model.onnx",
    voices_subdir="voices",
)

text = "Hello. This audio was generated using the onnx-community Kokoro model from Hugging Face."
samples, sample_rate = kokoro.create(text, voice="af_bella", speed=1.0, lang="en-us")

# Flatten in case model returns (1, samples); soundfile expects (samples,) for mono
sf.write("audio_community.wav", np.asarray(samples).flatten(), sample_rate)
print("Created audio_community.wav")
print("Available voices (first 10):", kokoro.get_voices()[:10])
