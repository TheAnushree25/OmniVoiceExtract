"""Minimal OmniVoice inference example (voice clone + duration).

Call pattern taken from the upstream ``omnivoice-infer`` CLI.
Weights download from Hugging Face on first ``from_pretrained()``.
"""

import torch
import soundfile as sf

from omnivoice import OmniVoice, VoiceClonePrompt
from omnivoice.utils.common import get_best_device


def main():
    device = get_best_device()
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map=device,
        dtype=torch.float16,
    )

    # Encode the reference speaker once and reuse across segments.
    prompt = model.create_voice_clone_prompt(
        ref_audio="ref.wav",
        ref_text="Transcription of the reference audio.",  # omit to auto-ASR the clip
    )
    prompt.save("my_voice.pt")
    # Later: prompt = VoiceClonePrompt.load("my_voice.pt")

    audios = model.generate(
        text="Hello, this is a test of zero-shot voice cloning.",
        voice_clone_prompt=prompt,
        language="en",
        duration=3.5,  # seconds; overrides speed when both are set
        num_step=32,
        guidance_scale=2.0,
        speed=1.0,
        denoise=True,
        postprocess_output=True,
    )

    sf.write("out.wav", audios[0], model.sampling_rate)
    print(f"Wrote out.wav ({model.sampling_rate} Hz)")


if __name__ == "__main__":
    main()
