#!/usr/bin/env python3
"""Compares the 8-bit and 4-bit Gemma files in llama.cpp on a connected phone.

    python3 scripts/bench_llama.py [--serial SERIAL] [--heat-minutes 10]

Speed comes from llama-bench: 128 prompt tokens, 64 answer tokens, 4 threads,
5 repeats. Replies to scripts/emoji_prompts.txt are saved for a person to judge.
The heat test then repeats 64-token answers and logs the speed over time.
"""
import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REMOTE = "/data/local/tmp/ondeviceai"
VERSIONS = {"Q8_0": "gemma-emoji-Q8_0.gguf", "Q4_K_M": "gemma-emoji-Q4_K_M.gguf"}


def adb(*args: str) -> str:
    return subprocess.run(["adb", *args], check=True, capture_output=True, text=True).stdout


def on_phone(command: str) -> str:
    return adb("shell", f"cd {REMOTE} || exit 1; export LD_LIBRARY_PATH=.; {command}")


def pin_to_fast_cores() -> str:
    """Options that give each of the 4 threads its own core, using the 4 fastest.

    llama.cpp threads wait for each other by spinning. Unpinned, Android sometimes put
    two on one core, and a 1-second answer once took 9 minutes.
    """
    speeds = on_phone("cat /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq").split()
    fastest = sorted(range(len(speeds)), key=lambda core: (int(speeds[core]), core))[-4:]
    return f"-C {sum(1 << core for core in fastest):#x} --cpu-strict 1"


def battery_temp_c() -> float:
    return int(re.search(r"temperature: (\d+)", adb("shell", "dumpsys", "battery"))[1]) / 10


def bench(model: str, pin: str, prompt: int, answer: int, repeats: int) -> tuple[dict, float]:
    """Returns llama-bench's rows and the process's peak memory in MB."""
    out = on_phone(
        f"./llama-bench -m {model} -t 4 {pin} -p {prompt} -n {answer} -r {repeats} -o json > out.json 2> err.txt & pid=$!; "
        "peak=0; left=120; while kill -0 $pid 2>/dev/null; do "
        "left=$((left-1)); [ $left -eq 0 ] && echo stalled >> err.txt && kill $pid; "
        "now=$(grep VmHWM /proc/$pid/status 2>/dev/null | tr -dc 0-9); [ -n \"$now\" ] && peak=$now; sleep 1; done; "
        "wait $pid || { cat err.txt; exit 1; }; echo $peak; cat out.json")
    peak_kb, rows = out.split("\n", 1)
    return {("prompt" if row["n_prompt"] else "answer"): row for row in json.loads(rows)}, int(peak_kb) / 1024


def reply(model: str, pin: str, text: str) -> str:
    # The notebook's system message plus the user text, in Gemma's chat format.
    prompt = f"<start_of_turn>user\nTranslate this text to emoji: \n\n{text}<end_of_turn>\n<start_of_turn>model\n"
    return on_phone(f"./llama-completion -m {model} -t 4 {pin} -n 32 --temp 0 -no-cnv --no-display-prompt "
                    f"-p {shlex.quote(prompt)} 2>/dev/null").replace("[end of text]", "").strip()


def heat_test(model: str, pin: str, minutes: float) -> list[dict]:
    start, log = time.time(), []
    while time.time() - start < minutes * 60:
        rows, _ = bench(model, pin, 0, 64, 1)
        log.append({"seconds": round(time.time() - start), "answer_tps": round(rows["answer"]["avg_ts"], 1),
                    "battery_c": battery_temp_c()})
    return log


def cool_down(target_c: float, limit_minutes: float = 10) -> None:
    """Waits for the battery to cool, so the second heat test starts like the first."""
    start = time.time()
    while battery_temp_c() > target_c and time.time() - start < limit_minutes * 60:
        time.sleep(15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="which phone, when several are connected")
    parser.add_argument("--heat-minutes", type=float, default=10, help="0 skips the heat test")
    parser.add_argument("--start-below-c", type=float, help="wait up to 20 minutes for the battery to cool to this")
    args = parser.parse_args()
    if args.serial:
        os.environ["ANDROID_SERIAL"] = args.serial

    adb("shell", "mkdir", "-p", REMOTE)
    # llama.cpp picks the newest CPU build a phone supports. On the S26 Ultra that was
    # ARMv9.2, which read 8-bit prompts about 3x slower than ARMv8.6, so the ARMv9 builds stay out.
    files = [f for f in sorted((ROOT / "build/llama-android/phone").iterdir()) if "armv9" not in f.name]
    adb("shell", "rm", "-f", f"{REMOTE}/libggml-cpu-android_armv9*")
    adb("push", "--sync", *map(str, files),
        *[str(ROOT / "models" / f) for f in VERSIONS.values()], REMOTE)
    adb("shell", "chmod", "+x", f"{REMOTE}/llama-bench", f"{REMOTE}/llama-completion")

    pin = pin_to_fast_cores()
    model_name = adb("shell", "getprop", "ro.product.model").strip()
    prompts = (ROOT / "scripts/emoji_prompts.txt").read_text().splitlines()
    result = {"phone": {"model": model_name, "android": adb("shell", "getprop", "ro.build.version.release").strip(),
                        "chip": (adb("shell", "getprop", "ro.soc.model").strip()
                                 or adb("shell", "getprop", "ro.board.platform").strip())},
              "threads": f"-t 4 {pin}", "versions": {}}
    if args.start_below_c:
        cool_down(args.start_below_c, 20)
    result["battery_c_at_start"] = battery_temp_c()
    for name, file in VERSIONS.items():
        rows, peak_mb = bench(file, pin, 128, 64, 5)
        result["versions"][name] = {
            "file_mb": round((ROOT / "models" / file).stat().st_size / 1e6, 1),
            "prompt_tps": round(rows["prompt"]["avg_ts"], 1),
            "answer_tps": round(rows["answer"]["avg_ts"], 1),
            "peak_memory_mb": round(peak_mb),
            "replies": [{"text": text, "reply": reply(file, pin, text)} for text in prompts],
        }
        print(name, {k: v for k, v in result["versions"][name].items() if k != "replies"}, flush=True)

    result["cpu_build"] = re.search(r"libggml-cpu-(\S+)\.so", on_phone("cat err.txt"))[1]

    heat_start_c = battery_temp_c()
    for name, file in VERSIONS.items() if args.heat_minutes else ():
        cool_down(heat_start_c + 1)
        log = heat_test(file, pin, args.heat_minutes)
        ends = [statistics.mean(e["answer_tps"] for e in part)
                for part in ([e for e in log if e["seconds"] <= 60], [e for e in log if e["seconds"] >= log[-1]["seconds"] - 60])]
        result["versions"][name]["heat"] = {"first_minute_tps": round(ends[0], 1), "last_minute_tps": round(ends[1], 1), "log": log}
        print(name, "heat test", ends, flush=True)

    out = ROOT / "results" / f"llama_{re.sub(r'[^a-z0-9]+', '_', model_name.lower())}.json"
    if not args.heat_minutes and out.exists():  # keep an earlier heat test
        earlier = json.loads(out.read_text())
        for name, version in earlier["versions"].items():
            if "heat" in version:
                result["versions"][name]["heat"] = {"cpu_build": earlier.get("cpu_build")} | version["heat"]
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
