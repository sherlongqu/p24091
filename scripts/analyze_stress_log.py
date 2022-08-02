#!/usr/bin/env python3
"""Analyse a stress test run and write a markdown report.

Inputs are the three artefacts produced by scripts/run_stress_test.sh:
  * tegrastats.log: one line per second from `tegrastats --interval 1000`
  * metrics.csv:     per frame timings written by the application
  * edgevision.log:  the application log

The report answers the questions the release gate cares about: did the process
survive, did the frame rate stay above budget, did memory creep, did the SoC
throttle, and how often did the pipeline drop frames.

Only the standard library is used: the Nano's python3 is 3.6 and installing
numpy or pandas just to average a column is not worth it.
"""

import argparse
import csv
import math
import re
import statistics
import sys
from datetime import datetime, timedelta

# A run passes when all of these hold. They are deliberately conservative: the
# Nano sits in a sealed enclosure in the field and has no active cooling.
MIN_MEAN_FPS = 28.0
MIN_P5_FPS = 25.0
MAX_MEMORY_GROWTH_PCT = 10.0
MAX_THROTTLE_SECONDS = 60

RAM_RE = re.compile(r"RAM (\d+)/(\d+)MB")
CPU_RE = re.compile(r"CPU \[([^\]]+)\]")
GPU_RE = re.compile(r"GR3D_FREQ (\d+)%")
TEMP_RE = re.compile(r"(\w+)@(-?\d+(?:\.\d+)?)C")
POWER_RE = re.compile(r"(POM_5V_IN|VDD_IN) (\d+)/(\d+)")
FPS_RE = re.compile(r"fps=([\d.]+)")
ERROR_RE = re.compile(r"\[ERROR\]|ERROR|failed", re.IGNORECASE)


def percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def parse_tegrastats(path):
    samples = []
    try:
        handle = open(path, "r", errors="replace")
    except OSError as exc:
        print("warning: cannot read %s: %s" % (path, exc), file=sys.stderr)
        return samples

    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            sample = {}
            ram = RAM_RE.search(line)
            if ram:
                sample["ram_used_mb"] = int(ram.group(1))
                sample["ram_total_mb"] = int(ram.group(2))
            cpu = CPU_RE.search(line)
            if cpu:
                loads = [float(part.split("%")[0]) for part in cpu.group(1).split(",") if "%" in part]
                if loads:
                    sample["cpu_mean_pct"] = sum(loads) / len(loads)
            gpu = GPU_RE.search(line)
            if gpu:
                sample["gpu_pct"] = int(gpu.group(1))
            temperatures = TEMP_RE.findall(line)
            for name, value in temperatures:
                sample.setdefault("temps", {})[name] = float(value)
            power = POWER_RE.search(line)
            if power:
                sample["power_mw"] = int(power.group(2))
            if sample:
                samples.append(sample)
    return samples


def parse_metrics(path):
    rows = []
    try:
        handle = open(path, "r", newline="")
    except OSError as exc:
        print("warning: cannot read %s: %s" % (path, exc), file=sys.stderr)
        return rows
    with handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                rows.append(
                    {
                        "frame_id": int(row["frame_id"]),
                        "dropped": int(float(row["dropped"])),
                        "preprocess_us": float(row["preprocess_us"]),
                        "inference_us": float(row["inference_us"]),
                        "postprocess_us": float(row["postprocess_us"]),
                        "tracking_us": float(row["tracking_us"]),
                        "fps": float(row["fps"]),
                    }
                )
            except (KeyError, ValueError, TypeError):
                continue
    return rows


def parse_app_log(path):
    stats = {"errors": 0, "warnings": 0, "reloads": 0, "lines": 0, "last_lines": []}
    try:
        handle = open(path, "r", errors="replace")
    except OSError as exc:
        print("warning: cannot read %s: %s" % (path, exc), file=sys.stderr)
        return stats
    with handle:
        for line in handle:
            stats["lines"] += 1
            if "[ERROR]" in line or " failed" in line:
                stats["errors"] += 1
                stats["last_lines"].append(line.strip())
                stats["last_lines"] = stats["last_lines"][-5:]
            elif "[WARN]" in line:
                stats["warnings"] += 1
            elif "hot reload complete" in line:
                stats["reloads"] += 1
    return stats


def linear_slope_mb_per_hour(values, duration_hours):
    """Least squares slope of memory use over the run, in MB per hour."""
    if len(values) < 2 or duration_hours <= 0.0:
        return 0.0
    n = float(len(values))
    xs = [i * duration_hours / (n - 1.0) for i in range(len(values))]
    mean_x = sum(xs) / n
    mean_y = sum(values) / n
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, values))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def analyse(args):
    samples = parse_tegrastats(args.tegrastats)
    frames = parse_metrics(args.metrics)
    log_stats = parse_app_log(args.app_log)

    duration_hours = max(args.duration, 1) / 3600.0
    fps_values = [row["fps"] for row in frames if 0.0 < row["fps"] <= 120.0]
    inference_ms = [row["inference_us"] / 1000.0 for row in frames]
    preprocess_ms = [row["preprocess_us"] / 1000.0 for row in frames]
    tracking_ms = [row["tracking_us"] / 1000.0 for row in frames]
    dropped_values = [row["dropped"] for row in frames]

    ram_values = [s["ram_used_mb"] for s in samples if "ram_used_mb" in s]
    gpu_values = [s["gpu_pct"] for s in samples if "gpu_pct" in s]
    power_values = [s["power_mw"] for s in samples if "power_mw" in s]
    cpu_values = [s["cpu_mean_pct"] for s in samples if "cpu_mean_pct" in s]

    cpu_temps = [s["temps"]["cpu"] for s in samples if "temps" in s and "cpu" in s["temps"]]
    gpu_temps = [s["temps"].get("gpu") for s in samples if "temps" in s and "gpu" in s["temps"]]
    gpu_temps = [value for value in gpu_temps if value is not None]
    # Throttling on the Nano shows up as a sustained drop of CPU or GPU clock
    # rather than a temperature alarm; a simple proxy is time spent above 85 C.
    hot_seconds = sum(1 for value in cpu_temps if value >= 85.0)

    mean_fps = statistics.mean(fps_values) if fps_values else 0.0
    p5_fps = percentile(fps_values, 0.05)
    memory_growth = 0.0
    if ram_values and ram_values[0] > 0:
        memory_growth = (ram_values[-1] - ram_values[0]) / float(ram_values[0]) * 100.0
    slope = linear_slope_mb_per_hour(ram_values, duration_hours)

    total_frames = len(frames)
    expected_frames = max(args.duration, 1) * 30
    frame_ratio = total_frames / float(expected_frames) if expected_frames else 0.0
    dropped_delta = (dropped_values[-1] - dropped_values[0]) if len(dropped_values) > 1 else 0

    failures = []
    if total_frames == 0:
        failures.append("no frames were recorded")
    if frame_ratio < 0.5:
        failures.append("only %.1f%% of the expected frames were processed" % (frame_ratio * 100.0))
    if mean_fps < MIN_MEAN_FPS:
        failures.append("mean fps %.1f below %.1f" % (mean_fps, MIN_MEAN_FPS))
    if p5_fps < MIN_P5_FPS:
        failures.append("p5 fps %.1f below %.1f" % (p5_fps, MIN_P5_FPS))
    if abs(memory_growth) > MAX_MEMORY_GROWTH_PCT:
        failures.append("RSS changed by %.1f%%" % memory_growth)
    if hot_seconds > MAX_THROTTLE_SECONDS:
        failures.append("%d seconds above 85 C" % hot_seconds)
    if log_stats["errors"] > 0:
        failures.append("%d error lines in the application log" % log_stats["errors"])

    verdict = "PASS" if not failures else "FAIL"
    lines = []
    add = lines.append
    add("# Stability test report")
    add("")
    add("- Generated: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    add("- Requested duration: %.1f h" % duration_hours)
    add("- Tegrastats samples: %d" % len(samples))
    add("- Frames processed: %d (expected about %d at 30 fps)" % (total_frames, expected_frames))
    add("- Frame coverage: %.1f%%" % (frame_ratio * 100.0))
    add("- Verdict: **%s**" % verdict)
    add("")
    add("## Throughput")
    add("")
    if fps_values:
        add("| metric | value |")
        add("| --- | --- |")
        add("| mean fps | %.1f |" % mean_fps)
        add("| p5 fps | %.1f |" % p5_fps)
        add("| p50 fps | %.1f |" % percentile(fps_values, 0.50))
        add("| p95 fps | %.1f |" % percentile(fps_values, 0.95))
        add("| max fps | %.1f |" % max(fps_values))
        add("| dropped frames | %d |" % max(dropped_delta, 0))
    else:
        add("_No frame samples were found._")
    add("")
    add("## Stage latency")
    add("")
    if inference_ms:
        add("| stage | mean ms | p95 ms | max ms |")
        add("| --- | --- | --- | --- |")
        for name, values in (
            ("preprocess", preprocess_ms),
            ("inference", inference_ms),
            ("tracking", tracking_ms),
        ):
            add(
                "| %s | %.2f | %.2f | %.2f |"
                % (name, statistics.mean(values), percentile(values, 0.95), max(values))
            )
    else:
        add("_No timing samples were found._")
    add("")
    add("## Memory")
    add("")
    if ram_values:
        add(
            "RSS started at %d MB, ended at %d MB, peaked at %d MB "
            "(board total %d MB)."
            % (
                ram_values[0],
                ram_values[-1],
                max(ram_values),
                0 if not samples else samples[-1].get("ram_total_mb", 0),
            )
        )
        add("")
        add(
            "Least squares trend: %.2f MB/h, total change %.1f%%."
            % (slope, memory_growth)
        )
    else:
        add("_No memory samples were found._")
    add("")
    add("## Thermal and power")
    add("")
    if cpu_temps:
        add("| sensor | mean C | max C |")
        add("| --- | --- | --- |")
        add("| CPU | %.1f | %.1f |" % (statistics.mean(cpu_temps), max(cpu_temps)))
        if gpu_temps:
            add("| GPU | %.1f | %.1f |" % (statistics.mean(gpu_temps), max(gpu_temps)))
    else:
        add("_No temperature samples were found._")
    if power_values:
        add("")
        add(
            "Board power: mean %.2f W, peak %.2f W."
            % (statistics.mean(power_values) / 1000.0, max(power_values) / 1000.0)
        )
    if gpu_values:
        add("")
        add("GPU utilisation: mean %d%%, p95 %d%%." % (int(statistics.mean(gpu_values)),
                                                       int(percentile(gpu_values, 0.95))))
    add("")
    add("## Application log")
    add("")
    add("- Lines: %d" % log_stats["lines"])
    add("- Errors: %d, warnings: %d" % (log_stats["errors"], log_stats["warnings"]))
    add("- Engine hot reloads: %d" % log_stats["reloads"])
    if log_stats["last_lines"]:
        add("")
        add("Last error lines:")
        add("")
        for line in log_stats["last_lines"]:
            add("- `%s`" % line)
    add("")
    add("## Gate")
    add("")
    add(
        "Thresholds: mean fps >= %.1f, p5 fps >= %.1f, RSS drift <= %.1f%%, "
        "time above 85 C <= %d s, zero error lines."
        % (MIN_MEAN_FPS, MIN_P5_FPS, MAX_MEMORY_GROWTH_PCT, MAX_THROTTLE_SECONDS)
    )
    add("")
    if failures:
        for failure in failures:
            add("- FAIL: %s" % failure)
    else:
        add("- All gates passed.")
    add("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tegrastats", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--app-log", required=True)
    parser.add_argument("--duration", type=int, default=48 * 3600, help="run length in seconds")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = analyse(args)
    with open(args.output, "w") as handle:
        handle.write(report)
    print(report)
    return 0 if "Verdict: **PASS**" in report else 1


if __name__ == "__main__":
    sys.exit(main())
