# Qwen3-TTS inference benchmark — 2026-12-24

Downloaded and benchmarked `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit`
on this Mac: **Apple M5, 24 GiB unified memory, macOS 26.6.2**, using MLX/Metal.
The 1.7B CustomVoice variant supports delivery instructions; this experiment uses
the preset English voice **Ryan**, with warm, cheerful, expressive intonation.
The model snapshot is **3,080,141,538 bytes** (3.08 GB), including its speech tokenizer.

## Measured timings

Warm values are means of two runs per prompt, with one model resident in one
process. Each run resets the sampling seed to 20261224. Downloads and WAV writing
are excluded from inference time; GPU execution is synchronized before stopping
the timer. Other applications, including Unity, remained running.

| Prompt | Words | Generated speech | Warm inference | RTF |
| --- | ---: | ---: | ---: | ---: |
| Short introduction | 8 | 3.60 s | 3.34 s | 0.93 |
| Greeting | 32 | 11.52 s | 9.65 s | 0.84 |
| Paragraph | 70 | 22.96 s | 18.23 s | 0.79 |

RTF is inference time divided by speech duration; values below 1 mean generation
is faster than playback. Warm requests here took about 0.8–0.9 seconds per second
of speech. This is a small local full-WAV benchmark, not a streaming latency test.

- Library imports: **4.47 s**.
- Model loading and GPU synchronization: **6.07 s**.
- First short inference: **19.46 s**, producing **3.60 s** of speech.
- Process-start import + load + first WAV: approximately **30.01 s**.
- Later short inferences: **4.03 s**, then **2.65 s**.
- Peak MLX allocation observed: **7.16 GB** (decimal; about 6.67 GiB).

"Cold" means the first generation in this Python process; the operating-system
file cache was not cleared. First-use execution includes runtime/kernel warmup.
Keeping the model resident avoids repeatedly paying process startup and loading
costs. These measurements do not include EMAGE inference, audio upload, or robot
playback. No robot connection or speaker playback was attempted.

All seven generated WAVs were verified as nonempty, finite, nonsilent,
24 kHz mono PCM16 with the expected sample counts. No generation reached its
token limit. Speech naturalness and pronunciation still require listening.

## Local files and reproduction

### Samantha comparison

The same 32-word greeting was subsequently rendered using macOS Samantha at
150 WPM, including conversion to 16 kHz mono PCM16 as in the application:

| Engine | First request | Warm generation | Speech duration |
| --- | ---: | ---: | ---: |
| Samantha | 4.45 s | 2.22 s | 10.35 s |
| Qwen3-TTS 1.7B 8-bit MLX | 30.01 s including import/load | 9.65 s | 11.52 s |

Warm values average two runs after the initial request. Samantha was about
**4.3 times faster** for this text, even including its WAV conversion. The engines
were benchmarked sequentially, not under controlled thermal/load conditions.
Samantha results and three verified WAVs are in
`outputs/emage_sentence/qwen_tts_benchmark_20261224/samantha_comparison_verified/`.
An earlier sandboxed attempt produced empty files and is marked invalid; its
timings are excluded.

```text
.venv-qwen-tts/                                  # Isolated inference environment
emage_face_test/assets/qwen3_tts_1.7b_customvoice_8bit/
  download_provenance.json                       # Snapshot SHA and file sizes
scripts/benchmark_qwen_tts.py                    # Download/benchmark utility
outputs/emage_sentence/qwen_tts_benchmark_20261224/
  results.json                                  # Every run, timings and configuration
  environment.txt                               # Exact installed distributions
  greeting_warm_2.wav                            # Suggested listening sample
  ...                                           # Remaining short/paragraph WAVs
```

The environment and model/output folders are ignored by Git. The existing EMAGE
environment and application TTS backend have not been changed.

From the repository root, the existing isolated environment can repeat the test:

```sh
.venv-qwen-tts/bin/python scripts/benchmark_qwen_tts.py \
  --output-dir outputs/emage_sentence/qwen_tts_benchmark_repeat_01
```

Use a new output directory for each run. For a fresh environment:

```sh
uv venv --python .venv-emage/bin/python .venv-qwen-tts
uv pip install --python .venv-qwen-tts/bin/python \
  mlx-audio==0.6.13 mlx==0.33.0 mlx-metal==0.33.0 \
  transformers==5.27.1 soundfile==0.14.0
.venv-qwen-tts/bin/python scripts/benchmark_qwen_tts.py --download-only
.venv-qwen-tts/bin/python scripts/benchmark_qwen_tts.py \
  --output-dir outputs/emage_sentence/qwen_tts_benchmark_repeat_01
```

The utility pins model revision `41d3337e8b7f2843a75841595fc14e4b9a7a4b96`.
Inference runs with Hugging Face/Transformers offline mode, so no network download
is included in the measurements. The exact full dependency set is in the saved
`environment.txt`; the command above pins the principal runtime packages.

Model references: [Qwen3-TTS upstream](https://github.com/QwenLM/Qwen3-TTS),
[the MLX model conversion](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit),
[MLX-Audio](https://github.com/Neywa-Labs/mlx-audio).
