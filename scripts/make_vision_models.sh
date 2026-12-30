#!/usr/bin/env bash
# Downloads the data, trains ResNet18, exports every version and checks them.
# Needs uv (https://docs.astral.sh/uv/). Takes a few minutes on an Apple M3 Pro.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d data/hymenoptera_data ]; then
  mkdir -p data
  curl -fsSL https://download.pytorch.org/tutorial/hymenoptera_data.zip -o data/hymenoptera_data.zip
  unzip -qo data/hymenoptera_data.zip -d data
fi

cd python
uv sync
for step in train export_litert export_executorch export_onnx evaluate; do
  echo "== $step"
  uv run python "$step.py"
done
