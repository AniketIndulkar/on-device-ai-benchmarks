#!/usr/bin/env bash
# Makes the 8-bit and 4-bit llama.cpp files from a fine-tuned Gemma folder.
#
#     scripts/make_gguf_models.sh [data/gemma-emoji]
#
# The folder is the merged model saved by the Colab notebook (see README).
# Run scripts/build_llama_android.sh first: it fetches the llama.cpp source.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:-data/gemma-emoji}"
[ -f "$MODEL/model.safetensors" ] || { echo "No model in $MODEL" >&2; exit 1; }
SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
CMAKE_BIN="$(ls -d "$SDK"/cmake/*/bin | sort -V | tail -1)"
SRC=data/llama.cpp

"$CMAKE_BIN/cmake" -S "$SRC" -B build/llama-host -G Ninja -DCMAKE_MAKE_PROGRAM="$CMAKE_BIN/ninja" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
"$CMAKE_BIN/cmake" --build build/llama-host --target llama-quantize llama-completion

mkdir -p models
[ -f "$MODEL/tokenizer.model" ] || uv run --project python python python/rebuild_tokenizer.py "$MODEL"
uv run --project python python "$SRC/convert_hf_to_gguf.py" "$MODEL" --outtype f16 --outfile models/gemma-emoji-f16.gguf
build/llama-host/bin/llama-quantize models/gemma-emoji-f16.gguf models/gemma-emoji-Q8_0.gguf Q8_0
build/llama-host/bin/llama-quantize models/gemma-emoji-f16.gguf models/gemma-emoji-Q4_K_M.gguf Q4_K_M
ls -lh models/*.gguf
