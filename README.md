# OmniVoiceExtract

Inference-only extract of [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) for zero-shot TTS, voice cloning, and dubbed-segment synthesis.

This repo is **not** a fork of the full project. Training, evaluation, Gradio demo, batch CLI, and FlashInfer kernels are omitted on purpose so teammates can drop OmniVoice into a dubbing pipeline without the rest of the tree.

Upstream: [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) (Apache-2.0). Model weights: [k2-fsa/OmniVoice on Hugging Face](https://huggingface.co/k2-fsa/OmniVoice). Paper: [arXiv:2604.00688](https://arxiv.org/abs/2604.00688).

## What is included

```
omnivoice/
  __init__.py
  models/
    omnivoice.py          # OmniVoice, VoiceClonePrompt, OmniVoiceGenerationConfig
  utils/
    audio.py              # load / trim / silence / fade / cross-fade
    duration.py           # RuleDurationEstimator
    lang_map.py           # LANG_IDS / LANG_NAMES (600+ languages)
    text.py               # punctuation, chunking, optional text norm
    voice_design.py       # import-required by the model (voice-design attrs)
    common.py             # get_best_device(), str2bool
```

Public API:

- `OmniVoice.from_pretrained(...)` — loads the LLM backbone, text tokenizer, `HiggsAudioV2TokenizerModel`, and feature extractor. Optionally auto-loads Whisper.
- `model.generate(...)` — returns `list[np.ndarray]` at 24 kHz float32 mono.
- `model.create_voice_clone_prompt(ref_audio, ref_text=None)` — encode a speaker once.
- `VoiceClonePrompt.save(path)` / `.load(path)` — cache a cloned voice as `.pt`.
- `model.load_asr_model()` / `model.transcribe(audio)` — Whisper over the **short reference clip only**.

Not included: `data/`, `training/`, `eval/`, `scripts/`, CLI (`infer`, `demo`, `train`), `omnivoice_flashinfer.py`.

## Install

Python 3.10+. Use a fresh venv.

```bash
# 1. PyTorch (pick the index for your CUDA / MPS / CPU)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2. This package
git clone https://github.com/TheAnushree25/OmniVoiceExtract.git
cd OmniVoiceExtract
pip install -e .
```

Requirements: `torch>=2.4`, `torchaudio>=2.4`, `transformers>=5.3.0` (must include `HiggsAudioV2TokenizerModel`), `accelerate`, `pydub`, `numpy`, `soundfile`, `librosa`.

Optional number/date spoken-form normalization:

```bash
pip install -e ".[tn]"
```

If Hugging Face downloads fail, set `HF_ENDPOINT=https://hf-mirror.com` before the first `from_pretrained()` call.

## Usage

```python
from omnivoice import OmniVoice, VoiceClonePrompt
import soundfile as sf
import torch

model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map="cuda:0",   # "mps" on Apple Silicon, "cpu" otherwise
    dtype=torch.float16,
)

prompt = model.create_voice_clone_prompt(
    ref_audio="ref.wav",
    ref_text="Transcription of the reference audio.",
)
prompt.save("my_voice.pt")

audio = model.generate(
    text="Hello, this is a test of zero-shot voice cloning.",
    voice_clone_prompt=prompt,
    language="en",
    duration=3.5,
)
sf.write("out.wav", audio[0], model.sampling_rate)  # 24000 Hz
```

If `ref_text` is omitted, OmniVoice transcribes the **reference clip** with Whisper (`openai/whisper-large-v3-turbo`). That is not a general ASR / subtitle tool: no timestamps, no long-form chunking, no diarization.

See [`examples/generate.py`](examples/generate.py) for the same call pattern the upstream CLI uses.

### Parameters that matter for dubbing

| Arg | Role |
|---|---|
| `ref_audio` / `ref_text` | Voice clone. Path or `(waveform, sr)`. |
| `voice_clone_prompt` | Reuse a cached `VoiceClonePrompt` instead of re-encoding. |
| `language` | Target language name or code (`LANG_IDS` / `LANG_NAMES`). |
| `speed` | Speaking-rate multiplier. |
| `duration` | Fixed output length in seconds. **Overrides `speed` when both are set.** Use this to fit a translated segment to the source-segment length. |
| `normalize_text` | Opt-in spoken-form numbers (`pip install "omnivoice[tn]"`). |

Cross-lingual cloning (ref language A, target language B) works, but output can carry an accent from the reference language. Test per language before committing lecture content.

## Dubbing pipeline (what this package covers)

```
source video/audio
   → [Whisper / faster-whisper, external] → timestamped source transcript
   → [translation model, external]        → translated text per segment
   → OmniVoice.create_voice_clone_prompt(ref_audio, ref_text)   # once per speaker
   → OmniVoice.generate(
         text=translated_segment,
         voice_clone_prompt=prompt,
         language=target_lang,
         duration=source_segment_duration,
     )
   → concatenate / align 24 kHz segments → dubbed audio track
```

OmniVoice does **not** transcribe the source video. You still need an external ASR with timestamps (for example `faster-whisper`) plus a translation model. Feed each translated segment into `generate(..., duration=...)`.

## Citation

```bibtex
@article{zhu2026omnivoice,
      title={OmniVoice: Towards Omnilingual Zero-Shot Text-to-Speech with Diffusion Language Models},
      author={Zhu, Han and Ye, Lingxuan and Kang, Wei and Yao, Zengwei and Guo, Liyong and Kuang, Fangjun and Han, Zhifeng and Zhuang, Weiji and Lin, Long and Povey, Daniel},
      journal={arXiv preprint arXiv:2604.00688},
      year={2026}
}
```

## License

Apache-2.0, same as upstream [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice). See [LICENSE](LICENSE).

Users must not use this model for unauthorized voice cloning, impersonation, fraud, or other illegal activity.
