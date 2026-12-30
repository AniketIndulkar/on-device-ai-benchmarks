#!/usr/bin/env bash
# Builds llama.cpp command-line tools for arm64 Android into build/llama-android.
# Needs the Android SDK with an NDK and CMake (both installable from Android Studio).
set -euo pipefail
cd "$(dirname "$0")/.."

LLAMA_TAG=v1.2.0
SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
NDK="$(ls -d "$SDK"/ndk/* | sort -V | tail -1)"
CMAKE_BIN="$(ls -d "$SDK"/cmake/*/bin | sort -V | tail -1)"
SRC=data/llama.cpp

[ -d "$SRC" ] || git clone --quiet --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$SRC"

# GGML_CPU_ALL_VARIANTS builds the CPU code once per instruction set (baseline,
# dotprod, i8mm, SVE, SME). Each phone loads the best one it supports, so an old
# phone does not crash and a new one is not held back.
"$CMAKE_BIN/cmake" -S "$SRC" -B build/llama-android -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$CMAKE_BIN/ninja" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
"$CMAKE_BIN/cmake" --build build/llama-android --target llama-bench llama-completion

STRIP="$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip)"
OUT=build/llama-android/phone
mkdir -p "$OUT"
cp build/llama-android/bin/{llama-bench,llama-completion,*.so} "$OUT"
"$STRIP" "$OUT"/*
