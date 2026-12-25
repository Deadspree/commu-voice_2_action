# Kokoro speech benchmark — 2026-12-24

Tested Kokoro-82M locally on this **Apple M5 / 24 GiB Mac** with MLX/Metal,
using the exact 8-, 32- and 70-word prompts from the Qwen benchmark.
The main benchmark uses the American English **Heart (`af_heart`)** voice at speed 1.0.
Bella (`af_bella`) and Puck (`am_puck`) greeting samples are also saved.

## Results

Warm results average two complete generations with the model resident:

| Prompt | Words | Speech duration | Inference time | RTF |
| --- | ---: | ---: | ---: | ---: |
| Short introduction | 8 | 2.825 s | 0.123 s | 0.043 |
| Greeting | 32 | 9.900 s | 0.396 s | 0.040 |
| Paragraph | 70 | 21.875 s | 1.063 s | 0.049 |

For the same 32-word text, earlier local warm measurements were **2.223 s** for
Samantha (including WAV conversion) and **9.655 s** for Qwen3-TTS 1.7B 8-bit MLX.
Kokoro was approximately **5.6× faster than Samantha** and **24.4× faster than
Qwen** in these runs. Audio durations differ between voices. These were sequential
benchmarks with other applications running, not a controlled hardware comparison.

- Library imports: **6.21 s**.
- Weight loading: **0.033 s**, using the operating-system file cache.
- First short inference: **5.53 s**, including English pronunciation setup and first-use GPU work.
- Import + loading + first WAV: **11.77 s**.
- Peak MLX allocation across all prompts: **2.97 GB** (decimal).
- Nine WAVs verified: nonempty/nonsilent, finite, 24 kHz mono PCM16, expected frame counts.
- Runtime dependency checks and benchmark-script lint/format checks passed.

Downloads are excluded from inference timings. GPU work is synchronized before
stopping the clock, and WAV writing is timed separately. Long input is joined
from all generated segments. Inference runs with Hugging Face offline mode and
local voice files. Pronunciation includes an installed English spaCy model and
eSpeak-ng fallback for words outside the dictionary.

Kokoro should stay loaded for the low warm latency above. A new process for every
sentence would repeatedly pay startup costs. These timings exclude EMAGE motion
generation, audio upload and physical robot playback. Speech quality and the
preferred voice should be decided by listening to the samples.

## Download and runtime

- Source: [`mlx-community/Kokoro-82M-bf16`](https://huggingface.co/mlx-community/Kokoro-82M-bf16).
- Revision: `a71e4d38b236d968966a2002c4c895dbd12b1c3c`.
- Downloaded weights/configuration/three voice packs: **328,684,463 bytes**.
- The repository is named `bf16`, but the supplied weight file stores **81,763,410 F32 parameters**.
  The benchmark uses that file as supplied; it does not claim BF16 execution.
- MLX-Audio **0.6.13**, MLX/MLX-Metal **0.33.0**, Misaki **0.9.4**, spaCy **3.8.21**.
- PyTorch is pinned to **2.10.0** in this environment: a pronunciation dependency
  imports `torch.jit.script`, which was absent in the initially installed 2.16.0.
  The failed setup attempt generated no audio and is excluded from the results.
- English spaCy model: **en_core_web_sm 3.8.0**; eSpeak-ng loader **0.2.4**.

The benchmark did not modify the Qwen/EMAGE environments or send robot commands.
Subsequently, [Kokoro Puck was integrated into the speech-motion scene](kokoro_speech_motion.md).

```text
.venv-kokoro-tts/                               # Isolated runtime, ignored by Git
emage_face_test/assets/kokoro_82m_bf16/          # Pinned weights and voice packs
scripts/benchmark_kokoro_tts.py                 # Download/benchmark utility
outputs/emage_sentence/kokoro_tts_benchmark_20261224/
  results.json                                # Timings, text, versions and provenance
  environment.txt                             # Installed distributions
  af_heart_greeting_warm_2.wav                  # Main listening sample
  af_bella_greeting_warm_1.wav
  am_puck_greeting_warm_1.wav
  ...                                         # Remaining short/paragraph WAVs
```

Repeat using a new output directory:

```sh
.venv-kokoro-tts/bin/python scripts/benchmark_kokoro_tts.py \
  --output-dir outputs/emage_sentence/kokoro_tts_benchmark_repeat_01
```

Fresh-environment setup:

```sh
uv venv --python .venv-emage/bin/python .venv-kokoro-tts
uv pip install --python .venv-kokoro-tts/bin/python \
  mlx-audio==0.6.13 mlx==0.33.0 mlx-metal==0.33.0 soundfile==0.14.0 \
  'misaki[en]==0.9.4' espeakng-loader==0.2.4 torch==2.10.0
uv pip install --python .venv-kokoro-tts/bin/python \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
.venv-kokoro-tts/bin/python scripts/benchmark_kokoro_tts.py --download-only
```

The full installed dependency versions are recorded in `environment.txt`; the
English model comes from the explicit spaCy release URL above rather than PyPI.
