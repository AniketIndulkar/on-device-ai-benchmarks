#!/usr/bin/env python3
"""Runs every vision model on the connected phone and saves the results.

    python3 scripts/bench_vision.py [--serial SERIAL] [--rounds 3] [--cooldown 20]

Results go to results/vision_<phone model>.json, one file per phone. With several
phones connected, pass the serial number shown by `adb devices`.

Each model gets a fresh app process, so memory is not shared between runtimes.
Models run in a different order each round, so none always gets the coolest phone.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "dev.ondeviceai.vision"
REMOTE = f"/sdcard/Android/data/{PACKAGE}/files/models"
APK = ROOT / "vision-app/build/outputs/apk/release/vision-app-release.apk"
VARIANTS = {
    "LITERT_FP32": "resnet18_fp32.tflite",
    "EXECUTORCH_FP32": "resnet18_fp32.pte",
    "ONNX_FP32": "resnet18_fp32.onnx",
    "LITERT_INT8_WEIGHTS": "resnet18_int8_weights.tflite",
    "LITERT_INT8": "resnet18_int8.tflite",
    "EXECUTORCH_INT8": "resnet18_int8.pte",
    "ONNX_INT8": "resnet18_int8.onnx",
}


def adb(*args: str) -> str:
    return subprocess.run(["adb", *args], check=True, capture_output=True, text=True).stdout


def prop(name: str) -> str:
    return adb("shell", "getprop", name).strip()


def battery_temp_c() -> float:
    return int(re.search(r"temperature: (\d+)", adb("shell", "dumpsys", "battery"))[1]) / 10


def run(variant: str) -> dict:
    adb("logcat", "-c")
    adb("shell", "am", "start", "-S", "-n", f"{PACKAGE}/.MainActivity", "--es", "variant", variant)
    # Blocks until the app logs its one line. Polling would steal CPU from the run.
    line = subprocess.run(["adb", "logcat", "-m", "1", "-s", "VisionBench"],
                          check=True, capture_output=True, text=True, timeout=120).stdout
    found = re.search(r"RESULT (\{.*\})", line)
    if not found:
        raise SystemExit(adb("logcat", "-d", "-s", "VisionBench"))
    memory = adb("shell", "dumpsys", "meminfo", PACKAGE)
    result = json.loads(found[1])
    result["memory_pss_mb"] = round(int(re.search(r"TOTAL(?: PSS)?:?\s+(\d+)", memory)[1]) / 1024, 1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cooldown", type=int, default=20, help="seconds between models")
    parser.add_argument("--settle", type=int, default=30, help="seconds to wait after installing")
    parser.add_argument("--serial", help="which phone, when several are connected")
    args = parser.parse_args()
    if args.serial:
        os.environ["ANDROID_SERIAL"] = args.serial  # adb reads this

    adb("install", "-r", str(APK))
    adb("shell", "am", "start", "-S", "-W", "-n", f"{PACKAGE}/.MainActivity", "--es", "variant", "NONE")
    adb("shell", "mkdir", "-p", REMOTE)
    adb("shell", "chmod", "777", REMOTE)  # newer Android hides folders made by adb from the app
    adb("push", "--sync", *[str(ROOT / "models" / f) for f in VARIANTS.values()], REMOTE)

    # Android compiles a newly installed app in the background, which slowed the
    # first models by 2x. Compile it now and let the phone settle.
    adb("shell", "cmd", "package", "compile", "-m", "speed", "-f", PACKAGE)
    adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
    adb("shell", "wm", "dismiss-keyguard")
    time.sleep(args.settle)

    names = list(VARIANTS)
    runs = []
    for round_number in range(args.rounds):
        shift = round_number * 2 % len(names)
        for variant in names[shift:] + names[:shift]:
            time.sleep(args.cooldown)
            before = battery_temp_c()
            result = run(variant) | {"round": round_number + 1, "battery_c_before": before}
            runs.append(result)
            print(f"{result['label']:22} {result['median_ms']:7.1f} ms  p90 {result['p90_ms']:7.1f}  "
                  f"{result['memory_pss_mb']:6.1f} MB  same as PyTorch {result['same_answer_as_pytorch']}/"
                  f"{result['images']}  {before} C", flush=True)
    adb("shell", "am", "force-stop", PACKAGE)

    summary = []
    for variant in names:
        mine = [r for r in runs if r["variant"] == variant]
        summary.append({"variant": variant, "label": mine[0]["label"]} | {
            key: round(statistics.median(r[key] for r in mine), 1)
            for key in ("median_ms", "p90_ms", "memory_pss_mb")
        } | {key: mine[0][key] for key in ("correct", "images", "same_answer_as_pytorch")})
    phone = {"model": prop("ro.product.model"), "android": prop("ro.build.version.release"),
             "chip": prop("ro.soc.model") or prop("ro.board.platform")}
    out = ROOT / "results" / f"vision_{re.sub(r'[^a-z0-9]+', '_', phone['model'].lower())}.json"
    out.write_text(json.dumps({"phone": phone, "warmup": 10, "measured": 100, "rounds": args.rounds,
                               "summary": summary, "runs": runs}, indent=2) + "\n")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
