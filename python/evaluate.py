"""Accuracy of every exported file, and agreement with PyTorch.

Writes results/desktop_accuracy.json, plus the 20 test images and PyTorch's
answers for them into the Android app's assets.
"""
import json
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from PIL import Image

from common import CLASSES, DATA, MODELS, RESULTS, ROOT, crop, eval_dataset, load_trained

ASSETS = ROOT / "vision-app" / "src" / "main" / "assets"
FILES = [
    "resnet18.pt",
    "resnet18_fp32.tflite", "resnet18_int8_weights.tflite", "resnet18_int8.tflite",
    "resnet18_fp32.pte", "resnet18_int8.pte",
    "resnet18_fp32.onnx", "resnet18_int8.onnx",
]


def runner(name: str):
    path = str(MODELS / name)
    if name.endswith(".pt"):
        model = load_trained()
        return lambda x: model(x).detach().numpy()
    if name.endswith(".tflite"):
        from ai_edge_litert.interpreter import Interpreter

        sig = Interpreter(path, num_threads=2).get_signature_runner()
        arg = next(iter(sig.get_input_details()))
        return lambda x: next(iter(sig(**{arg: x.numpy()}).values()))
    if name.endswith(".pte"):
        from executorch.runtime import Runtime

        method = Runtime.get().load_program(path).load_method("forward")
        return lambda x: method.execute([x])[0].numpy().copy()
    import onnxruntime

    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    return lambda x: session.run(None, {"input": x.numpy()})[0]


def logits_for(name: str) -> np.ndarray:
    torch.set_num_threads(2)
    run = runner(name)
    with torch.no_grad():
        return np.concatenate([run(x.unsqueeze(0)) for x, _ in eval_dataset("val")])


def write_assets(torch_logits: np.ndarray) -> None:
    (ASSETS / "images").mkdir(parents=True, exist_ok=True)
    samples = eval_dataset("val").samples
    rng = random.Random(0)
    picks = [i for label in range(2) for i in rng.sample([i for i, s in enumerate(samples) if s[1] == label], 10)]
    entries = []
    for n, i in enumerate(picks):
        path, label = samples[i]
        name = f"{n:02d}_{CLASSES[label]}.png"
        # Drop embedded color profiles: Android applies them when decoding and
        # Pillow does not, which would feed the phone different pixels.
        crop(Image.open(path).convert("RGB")).save(ASSETS / "images" / name, icc_profile=None)
        entries.append({"file": name, "label": label, "pytorch": [float(v) for v in torch_logits[i]]})
    (ASSETS / "expected.json").write_text(json.dumps(entries, indent=1) + "\n")


def main() -> None:
    labels = np.array([y for _, y in eval_dataset("val").samples])
    with ProcessPoolExecutor(4) as pool:
        logits = dict(zip(FILES, pool.map(logits_for, FILES)))
    reference = logits["resnet18.pt"]
    report = {}
    for name in FILES:
        guess = logits[name].argmax(1)
        report[name] = {
            "size_mb": round((MODELS / name).stat().st_size / 1e6, 1),
            "correct": int((guess == labels).sum()),
            "total": len(labels),
            "accuracy_pct": round(100 * float((guess == labels).mean()), 1),
            "same_answer_as_pytorch": int((guess == reference.argmax(1)).sum()),
            "max_logit_diff": round(float(np.abs(logits[name] - reference).max()), 5),
        }
        print(name, report[name])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "desktop_accuracy.json").write_text(json.dumps(report, indent=2) + "\n")
    write_assets(reference)


if __name__ == "__main__":
    main()
