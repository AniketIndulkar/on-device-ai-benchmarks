#!/usr/bin/env python3
"""Rebuilds the README result tables from results/*.json, so no number is typed by hand."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "LITERT_FP32": "resnet18_fp32.tflite",
    "LITERT_INT8_WEIGHTS": "resnet18_int8_weights.tflite",
    "LITERT_INT8": "resnet18_int8.tflite",
    "EXECUTORCH_FP32": "resnet18_fp32.pte",
    "EXECUTORCH_INT8": "resnet18_int8.pte",
    "ONNX_FP32": "resnet18_fp32.onnx",
    "ONNX_INT8": "resnet18_int8.onnx",
}


def vision_tables() -> str:
    accuracy = json.loads((ROOT / "results/desktop_accuracy.json").read_text())
    parts = []
    for path in sorted((ROOT / "results").glob("vision_*.json")):
        data = json.loads(path.read_text())
        phone = data["phone"]
        rows = {row["variant"]: row for row in data["summary"]}
        parts.append(f"### {phone['model']} ({phone['chip']}, Android {phone['android']})\n")
        parts.append("| Version | File (MB) | Accuracy (%) | Median (ms) | 90th percentile (ms) | Memory (MB) | Same as PyTorch |")
        parts.append("|---|--:|--:|--:|--:|--:|--:|")
        for variant, file in FILES.items():
            row, desktop = rows[variant], accuracy[file]
            parts.append(f"| {row['label']} | {desktop['size_mb']} | {desktop['accuracy_pct']} | {row['median_ms']} | "
                         f"{row['p90_ms']} | {row['memory_pss_mb']:.0f} | {row['same_answer_as_pytorch']}/{row['images']} |")
        parts.append("")
    return "\n".join(parts)


def llama_tables() -> str:
    parts = []
    for path in sorted((ROOT / "results").glob("llama_*.json")):
        data = json.loads(path.read_text())
        phone = data["phone"]
        parts.append(f"### {phone['model']} ({phone['chip']}, Android {phone['android']})\n")
        parts.append("| Version | File (MB) | Prompt (tokens/s) | Answer (tokens/s) | Memory (MB) | "
                     "Heat test, first minute (tokens/s) | Heat test, last minute (tokens/s) | Good replies out of 20 |")
        parts.append("|---|--:|--:|--:|--:|--:|--:|--:|")
        for name, row in data["versions"].items():
            heat = row.get("heat", {})
            parts.append(f"| {name} | {row['file_mb']} | {row['prompt_tps']} | {row['answer_tps']} | {row['peak_memory_mb']} | "
                         f"{heat.get('first_minute_tps', '')} | {heat.get('last_minute_tps', '')} | {row.get('good_replies', '')} |")
        parts.append("")
    return "\n".join(parts)


def main() -> None:
    readme = ROOT / "README.md"
    text = readme.read_text()
    for name, tables in {"vision": vision_tables(), "llama": llama_tables()}.items():
        start, end = f"<!-- {name}-results:start -->", f"<!-- {name}-results:end -->"
        text = re.sub(f"{start}.*?{end}", lambda _: f"{start}\n{tables}{end}", text, flags=re.S)
    readme.write_text(text)


if __name__ == "__main__":
    main()
