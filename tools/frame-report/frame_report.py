"""Summarize Larp windows. A median of window P95s is not a global percentile."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics

HOST = {
    "ms": r"fps, ([\d.]+) ms/frame",
    "prep": r"\(([\d.]+) ms preparing",
    "draws": r"(\d+) draws/frame",
    "dropped": r"dropped per frame: ([\d.]+)",
}
CARD = {
    "gpu": r"graphics queue ([\d.]+) ms",
    "unsent": r"a submission not yet sent ([\d.]+)",
    "queued": r"a submission sent and not begun ([\d.]+)",
    "copy_wait": r"behind a wait for the copy queue ([\d.]+)",
    "bvh": r"ray-tracing structure builds ([\d.]+)",
}


def number(line, pattern):
    match = re.search(pattern, line)
    return float(match[1]) if match else None


def timestamp(text):
    """Parse an explicitly zoned log or CLI timestamp at microsecond precision."""
    match = re.fullmatch(
        r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,7}))?(Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
        text,
    )
    if not match:
        raise ValueError(f"expected ISO timestamp with Z or ±HH:MM, got {text!r}")
    clock, fraction, zone = match.groups()
    # Python 3.9 needs a numeric offset and a three- or six-digit fraction.
    if fraction:
        # A PowerShell round-trip date has one extra 100 ns digit.
        clock += "." + fraction[:6].ljust(6, "0")
    try:
        return datetime.fromisoformat(clock + zone.replace("Z", "+00:00")).astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"invalid timestamp {text!r}") from exc


def windows(lines, start=None, end=None):
    row = None
    pending = None
    for lineno, raw in enumerate(lines, 1):
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw)
        if "title present intervals (us): " in line:
            batch = line.split("title present intervals (us): ", 1)[1]
            try:
                values = json.loads(batch)
            except ValueError:
                values = None
            pending = (values if isinstance(values, list)
                       and all(type(v) is int and 0 <= v <= 0xffffffff for v in values) else None)
        elif "times between presents over " in line:
            intervals, pending = pending, None
            if row and row.get("ms"):
                yield row
            row = None
            try:
                instant = timestamp(line.split(maxsplit=1)[0])
            except ValueError as exc:
                raise ValueError(f"line {lineno}: {exc}") from exc
            if (start is not None and instant < start) or (end is not None and instant >= end):
                continue
            count = number(line, r"presents over (\d+)")
            if not count or any(number(line, key + r" ([\d.]+)") is None
                                for key in ("median", "95th percentile", "longest")):
                continue
            row = dict(
                utc=instant.isoformat().replace("+00:00", "Z"),
                frames=int(count),
                p50=number(line, r"median ([\d.]+)"),
                p95=number(line, r"95th percentile ([\d.]+)"),
                worst=number(line, r"longest ([\d.]+)"),
            )
            if intervals and len(intervals) == row["frames"]:
                row["_intervals"] = intervals
        elif row and "dropped per frame:" in line and "ms" not in row:
            row.update({k: number(line, p) for k, p in HOST.items()})
        elif row and "Streamline: reported presentation counts" in line:
            counts = {key: number(line, rf"\b{key}=(\d+)\b")
                      for key in ("presents", "shown", "tagged", "missing", "status")}
            # The proxy is live even in menus and during FG initialization.
            # A partial count cannot describe the entire presentation window.
            if (counts["presents"] == counts["tagged"] == row["frames"]
                    and counts["missing"] == counts["status"] == 0
                    and (counts["shown"] or 0) >= row["frames"]):
                row["streamline_shown"] = int(counts["shown"])
        elif row and "card's time by what ran" in line:
            count = number(line, r"per frame over (\d+) frames")
            if count == row["frames"]:
                row.update({k: number(line, p) for k, p in CARD.items()})
    if row and row.get("ms"):
        yield row


def summarize(rows):
    if not rows:
        raise ValueError("No matching complete windows")

    def average(key):
        # Only the heaviest zones are printed. Missing is different from zero.
        pairs = [(r[key], r["frames"]) for r in rows if r.get(key) is not None]
        if not pairs:
            return None
        return round(sum(x * w for x, w in pairs) / sum(w for _, w in pairs), 3)

    metrics = {k: average(k) for k in (*HOST, *CARD)}
    result = dict(
        start=rows[0]["utc"],
        end=rows[-1]["utc"],
        windows=len(rows),
        frames=sum(r["frames"] for r in rows),
        fps=round(1000 / metrics["ms"], 2),
        median_window_p95=statistics.median(r["p95"] for r in rows),
        worst=max(r["worst"] for r in rows),
        **metrics,
        coverage={k: sum(r.get(k) is not None for r in rows) for k in metrics},
    )
    if all("_intervals" in r for r in rows):
        intervals = [v for r in rows for v in r["_intervals"]]
        samples = sorted(intervals)

        def low_fps(divisor):
            # Invert the mean interval of the slowest ceil(N / divisor) frames.
            count = (len(samples) + divisor - 1) // divisor
            return 1_000_000 * count / sum(samples[-count:])

        late = streak = longest = span = worst_span = 0
        for i, us in enumerate(intervals):
            if us * 30 > 1_000_000:
                late += 1
                streak += 1
                longest = max(longest, streak)
            else:
                streak = 0
            span += us
            if i >= 30:
                span -= intervals[i - 30]
            if i >= 29:
                worst_span = max(worst_span, span)

        # Match Meter::intervals_line's nearest index with ties rounded up.
        def percentile(p):
            return samples[((len(samples) - 1) * p + 50) // 100] / 1000

        total = sum(samples)
        if total:
            low1, low01 = low_fps(100), low_fps(1000)
            result["present"] = dict(
                fps=round(1_000_000 * len(samples) / total, 3),
                seconds=total / 1_000_000,
                p50_ms=percentile(50),
                p95_ms=percentile(95),
                p99_ms=percentile(99),
                low_1pct_fps=round(low1, 3),
                low_0_1pct_fps=round(low01, 3),
                lows_at_least_20fps=min(low1, low01) >= 20,
                over_50ms=sum(v > 50_000 for v in samples),
                over_100ms=sum(v > 100_000 for v in samples),
                over_250ms=sum(v > 250_000 for v in samples),
                over_1000ms=sum(v > 1_000_000 for v in samples),
                worst_30_frames_fps=round(30_000_000 / worst_span, 3) if worst_span else None,
                over_30fps_budget=late,
                longest_over_30fps_streak=longest,
                max_ms=samples[-1] / 1000,
                over_35fps_budget=sum(v * 35 > 1_000_000 for v in samples),
            )
            if all("streamline_shown" in r for r in rows):
                shown = sum(r["streamline_shown"] for r in rows)
                result["streamline"] = dict(reported_frames=shown, reported_fps=round(1_000_000 * shown / total, 3))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("start", help="inclusive ISO timestamp with Z or a numeric offset")
    parser.add_argument("end", help="exclusive ISO timestamp with Z or a numeric offset")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        start, end = timestamp(args.start), timestamp(args.end)
        if start >= end:
            parser.error("start must be earlier than end")
        with args.log.open(encoding="utf-8", errors="replace") as src:
            rows = list(windows(src, start, end))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not rows:
        parser.error("No complete windows in this UTC range")
    result = summarize(rows)
    if any(args.output.with_suffix(ext).exists() for ext in (".csv", ".json")):
        parser.error("Choose a new output name")
    with args.output.with_suffix(".csv").open("x", newline="", encoding="utf-8") as dest:
        for row in rows:
            row.pop("_intervals", None)
        writer = csv.DictWriter(dest, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    out = json.dumps(result, indent=2)
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as dest:
        dest.write(out + "\n")
    print(out)
