# On-device AI benchmarks

Two benchmarks, measured on real phones:

1. **Vision:** one ResNet18 image classifier in LiteRT, ExecuTorch and ONNX Runtime.
2. **Language:** one fine-tuned Gemma 3 270M in llama.cpp, 8-bit and 4-bit.

## Vision results

Lower is better for everything except accuracy.

<!-- vision-results:start -->
### A059 (SM7635, Android 17)

| Version | File (MB) | Accuracy (%) | Median (ms) | 90th percentile (ms) | Memory (MB) | Same as PyTorch |
|---|--:|--:|--:|--:|--:|--:|
| LiteRT 32-bit | 44.7 | 92.2 | 27.6 | 28.7 | 200 | 20/20 |
| LiteRT 8-bit weights | 11.3 | 92.2 | 8.4 | 9.4 | 137 | 20/20 |
| LiteRT 8-bit | 11.3 | 91.5 | 7.2 | 7.8 | 129 | 20/20 |
| ExecuTorch 32-bit | 44.7 | 92.2 | 27.6 | 28.8 | 184 | 20/20 |
| ExecuTorch 8-bit | 11.3 | 92.2 | 6.8 | 7.7 | 192 | 20/20 |
| ONNX Runtime 32-bit | 44.8 | 92.2 | 35.9 | 36.7 | 163 | 20/20 |
| ONNX Runtime 8-bit | 11.3 | 91.5 | 9.9 | 11.0 | 214 | 20/20 |

### ONEPLUS A6010 (sdm845, Android 11)

| Version | File (MB) | Accuracy (%) | Median (ms) | 90th percentile (ms) | Memory (MB) | Same as PyTorch |
|---|--:|--:|--:|--:|--:|--:|
| LiteRT 32-bit | 44.7 | 92.2 | 57.1 | 58.2 | 179 | 20/20 |
| LiteRT 8-bit weights | 11.3 | 92.2 | 44.1 | 44.8 | 113 | 20/20 |
| LiteRT 8-bit | 11.3 | 91.5 | 35.2 | 36.0 | 107 | 20/20 |
| ExecuTorch 32-bit | 44.7 | 92.2 | 57.2 | 58.2 | 134 | 20/20 |
| ExecuTorch 8-bit | 11.3 | 92.2 | 34.5 | 35.4 | 98 | 20/20 |
| ONNX Runtime 32-bit | 44.8 | 92.2 | 83.0 | 84.8 | 152 | 20/20 |
| ONNX Runtime 8-bit | 11.3 | 91.5 | 39.2 | 40.0 | 120 | 20/20 |

### SM-S948B (SM8850, Android 17)

| Version | File (MB) | Accuracy (%) | Median (ms) | 90th percentile (ms) | Memory (MB) | Same as PyTorch |
|---|--:|--:|--:|--:|--:|--:|
| LiteRT 32-bit | 44.7 | 92.2 | 5.3 | 5.7 | 228 | 20/20 |
| LiteRT 8-bit weights | 11.3 | 92.2 | 3.3 | 3.6 | 164 | 20/20 |
| LiteRT 8-bit | 11.3 | 91.5 | 1.6 | 1.7 | 159 | 20/20 |
| ExecuTorch 32-bit | 44.7 | 92.2 | 4.9 | 5.4 | 254 | 20/20 |
| ExecuTorch 8-bit | 11.3 | 92.2 | 1.6 | 1.7 | 222 | 20/20 |
| ONNX Runtime 32-bit | 44.8 | 92.2 | 8.2 | 8.3 | 335 | 20/20 |
| ONNX Runtime 8-bit | 11.3 | 91.5 | 3.5 | 3.7 | 242 | 20/20 |
<!-- vision-results:end -->

## Language results

Higher is better for tokens per second.

<!-- llama-results:start -->
### A059 (SM7635, Android 17)

| Version | File (MB) | Prompt (tokens/s) | Answer (tokens/s) | Memory (MB) | Heat test, first minute (tokens/s) | Heat test, last minute (tokens/s) | Good replies out of 20 |
|---|--:|--:|--:|--:|--:|--:|--:|
| Q8_0 | 291.6 | 1334.5 | 50.0 | 605 | 50.2 | 50.1 |  |
| Q4_K_M | 253.1 | 450.0 | 57.2 | 491 | 56.9 | 56.4 |  |

### ONEPLUS A6010 (sdm845, Android 11)

| Version | File (MB) | Prompt (tokens/s) | Answer (tokens/s) | Memory (MB) | Heat test, first minute (tokens/s) | Heat test, last minute (tokens/s) | Good replies out of 20 |
|---|--:|--:|--:|--:|--:|--:|--:|
| Q8_0 | 291.6 | 365.8 | 52.6 | 601 | 52.5 | 44.8 |  |
| Q4_K_M | 253.1 | 169.4 | 54.4 | 464 | 55.4 | 43.1 |  |

### SM-S948B (SM8850, Android 17)

| Version | File (MB) | Prompt (tokens/s) | Answer (tokens/s) | Memory (MB) | Heat test, first minute (tokens/s) | Heat test, last minute (tokens/s) | Good replies out of 20 |
|---|--:|--:|--:|--:|--:|--:|--:|
| Q8_0 | 291.6 | 3028.2 | 203.0 | 602 | 199.0 | 158.4 |  |
| Q4_K_M | 253.1 | 886.8 | 209.1 | 487 | 170.2 | 133.0 |  |
<!-- llama-results:end -->

"Good replies" is judged by a person and is blank until that is done.

## Conclusion

_To be written._

## How vision was measured

- **Model:** ResNet18 pretrained on ImageNet, fine-tuned to tell ants from bees.
- **Accuracy:** 153 validation images, run on a Mac. One image is worth 0.7 points, so small gaps mean little. The validation images were also used to compare two training setups, so expect slightly lower accuracy on new photos.
- **Agreement:** before timing, each runtime classifies the same 20 images on the phone and is compared with PyTorch.
- **Speed:** CPU with 4 threads, 10 warmup runs, then 100 timed runs. The tables show the median of three rounds, each in a fresh app process.
- **Memory:** total PSS of the whole app from `dumpsys meminfo`, right after the run.
- **"8-bit weights"** keeps activations in 32-bit. The other 8-bit files use 8-bit for both, calibrated on 100 training images.

## How language was measured

- **Model:** Gemma 3 270M, fine-tuned in Colab to turn a sentence into emoji.
- **Speed:** `llama-bench` on the CPU with 4 threads: 128 prompt tokens, 64 answer tokens, average of 5 repeats.
- **Threads:** each thread is pinned to its own core, using the 4 fastest cores. Without pinning, results on the Nothing A059 varied between runs, and one 64-token answer took 9 minutes because two threads shared a core.
- **CPU build:** llama.cpp ships several and picks the newest a phone supports. On the S26 Ultra that was ARMv9.2, which read prompts about 3 times slower than ARMv8.6 for `Q8_0` (and 1.6 times for `Q4_K_M`), so the ARMv9 builds are left out. Answer speed was within 4% when pinned. The S26 heat test ran before this change, on ARMv9.2.
- **Memory:** peak memory (`VmHWM`) of the `llama-bench` process.
- **Heat test:** 64-token answers repeated for 10 minutes per version, with a cooldown between versions. The phone stays plugged in.
- **`Q4_K_M` is not purely 4-bit here.** Gemma 270M is 640 values wide, and 4-bit K blocks need a multiple of 256, so most of those layers fall back to 5-bit. llama.cpp also keeps the large word table in 8-bit. That is why the file is only 13% smaller than `Q8_0`.

## Run it yourself

You need a Mac or Linux machine, [uv](https://docs.astral.sh/uv/), the Android SDK, and a phone with USB debugging on.

```bash
scripts/make_vision_models.sh        # download data, train, export, check accuracy
./gradlew :vision-app:assembleRelease
python3 scripts/bench_vision.py      # add --serial if several phones are connected
python3 scripts/update_readme.py     # refresh the tables above
```

For the language benchmark, fine-tune Gemma with Google's [emoji notebook](https://colab.research.google.com/github/google-gemini/gemma-cookbook/blob/main/Demos/Emoji-Gemma-on-Web/resources/Fine_tune_Gemma_3_270M_for_emoji_generation.ipynb), save the merged model to `data/gemma-emoji`, then:

```bash
scripts/build_llama_android.sh       # build llama.cpp for Android
scripts/make_gguf_models.sh          # make the 8-bit and 4-bit files
python3 scripts/bench_llama.py       # speed, memory, replies and heat test
```

The Gemma notebook needed three changes on a free T4 GPU: `report_to="none"`, `ensure_weight_tying=True` in `LoraConfig`, and turning off bf16 matrix output in TRL (`chunked._MM_OUT_DTYPE_DEVICES = ()`).

Models and photos are not in this repository; the first script recreates them. Retraining can give slightly different accuracy.

## Layout

| Path | What it holds |
|---|---|
| `bench-core` | Timing, percentiles and image normalization, with unit tests |
| `vision-app` | One `Classifier` for each runtime, and the benchmark screen |
| `python` | Training, export and accuracy checks |
| `scripts` | Building models and running phone benchmarks |
| `results` | Raw measurements as JSON |

## Licence

Code: [Apache-2.0](LICENSE).
