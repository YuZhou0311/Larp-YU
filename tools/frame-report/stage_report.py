"""Validate short 4K RR runs and extract their marked input segments."""
import argparse
import csv
from pathlib import Path
import re
import sys

import frame_report as report


PROFILE = {
    "LARP_RESOLUTION": "3840x2160", "LARP_UPSCALER": "dlss", "LARP_UPSCALER_SCALE": "performance",
    "LARP_RR_PRESET": "f", "LARP_RR": "on", "LARP_FRAME_GENERATION": "off",
    "LARP_PRESENT_FPS": "38", "LARP_FRAME_RATE": "60", "LARP_REFLEX": "off",
}
FIELDS = ("fps", "low_1pct_fps", "low_0_1pct_fps", "max_ms", "p99_ms",
          "worst_30_frames_fps", "over_30fps_budget", "over_100ms")


def validate(lines, env):
    for key, value in PROFILE.items():
        if env.get(key) != value:
            raise ValueError(f"expected {key}={value}")
    features = [line for line in lines if "DLSS: feature made" in line]
    required = {'preset="F"', 'ray_reconstruction=true', 'perf_quality=0', 'output=3840x2160'}
    if not features or not all(required <= set(line.split()) for line in features):
        raise ValueError("missing or changed DLSS RR feature")
    if not any("render=1920x1080 output=3840x2160" in line for line in lines):
        raise ValueError("effective input size unconfirmed")
    if not any("NVIDIA Image Scaling" in line and re.search(r"\bstrength=0\.2000", line) for line in lines):
        raise ValueError("NIS strength unconfirmed")
    if not any("title: ending (suspended)" in line for line in lines):
        raise ValueError("missing normal shutdown")


def segments(lines, route):
    marks = [(report.timestamp(line.split()[0]).timestamp(), int(line.rsplit("frame=", 1)[1]))
             for line in lines if "live input: new route" in line]
    batches = [part.strip() for part in route.split("# end") if part.strip()]
    if len(batches) != len(marks):
        raise ValueError("route count does not match input log")
    found = []
    for batch, (start, frame) in zip(batches, marks):
        issued = report.timestamp(batch.splitlines()[0].removeprefix("# ")).timestamp()
        if abs(start - issued) >= 0.8:
            raise ValueError("late or mismatched route")
        tags = re.findall(r"^# segment (\w+) (\d+)\s*$", batch, re.M)
        if not tags:
            continue
        tag, length = tags[0]
        if len(tags) != 1 or int(length) < 1 or any(t == tag for t, *_ in found):
            raise ValueError("invalid or duplicate segment")
        found.append((tag, start, start + int(length), frame))
    if not found:
        raise ValueError("no marked segment")
    return found


def measure(folder):
    lines = (folder / "err.log").read_text(encoding="utf-8-sig", errors="replace").splitlines()
    env = dict(line.split(None, 1) for line in (folder / "env.txt").read_text(encoding="utf-8-sig").splitlines()
               if len(line.split(None, 1)) == 2)
    points = segments(lines, (folder / "route.txt").read_text(encoding="utf-8-sig"))
    yield from measure_segments(folder, lines, env, points)


def measure_segments(folder, lines, env, points, fields=FIELDS):
    """Compute Present statistics from one snapshot of a trial's logs."""
    validate(lines, env)
    data = []
    for row in report.windows(lines):
        values = row.get("_intervals", [])
        t = report.timestamp(row["utc"]).timestamp() - sum(values) / 1e6
        for us in values:
            data.append((t, t + us / 1e6, us, row))
            t += us / 1e6
    for tag, start, end, frame in points:
        sample = [entry for entry in data if entry[0] >= start and entry[1] <= end]
        values = [entry[2] for entry in sample]
        sec = sum(values) / 1e6
        if (not sample or abs(sec - (end - start)) >= 0.25 or data[0][0] > start
                or data[-1][1] < end - 0.15):
            raise ValueError(f"{tag} has incomplete time coverage")
        stats = report.summarize([{**sample[0][-1], "frames": len(values), "_intervals": values}])["present"]
        yield dict(run=folder.name, segment=tag, card_times=env.get("LARP_CARD_TIMES", "0"),
                   frame_start=frame, n=len(values), duration_s=round(sec, 3),
                   **{key: stats[key] for key in fields}, first_use=env.get("LARP_PSO_GUIDE", "off"),
                   slots=env.get("LARP_STATIC_SLOTS", "0"), present_queue=env.get("LARP_FG_PRESENT_QUEUE", "0"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    rows = []
    for folder in args.paths:
        try:
            rows.extend(measure(folder))
        except (OSError, ValueError, IndexError, KeyError) as exc:
            parser.error(f"{folder}: {exc}")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
