"""Join marked 4K trials with complete card reports and optional nvidia-smi samples.

The two host queues are DIRECT. Do not sum their times or interpret gaps as idle.
Missing entries in cardzones' top 40 are unknown, never imputed as zero.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import statistics
import sys

import frame_report
import stage_report

CARD = "the card's time by what ran (LARP_CARD_TIMES)"
PHASE = "the card's time by render phase (LARP_CARD_TIMES)"
WAIT = "the time submissions stood sent and not begun (LARP_CARD_TIMES)"
HEADER = re.compile(r"over (\d+) frames: graphics queue ([\d.]+) ms in \d+ kinds, "
                    r"compute queue ([\d.]+) ms in \d+ kinds, ([\d.]+) marks not taken")
MARK = re.compile(r"(.+) ([\d.]+) \([\d.]+, [\d.]+\)")
SECOND = " (compute queue)"
LABELS = {
    "gap": "between lists",
    "same_batch": "between lists: lists of one submission",
    "unsent": "between lists: a submission not yet sent",
    "sent": "between lists: a submission sent and not begun",
    "probe_est": "between lists: the lists' read-backs of their timestamps, by one in 8 measured",
    "dlss": "layer: DLSS upscaling",
    "as_build": "layer: ray-tracing structure builds",
}
WAITS = {
    "none": "no wait put on the queue",
    "copy": "behind a wait for the copy queue",
    "other": "behind a wait for the other queue",
    "fetch": "behind a wait for the relay's fetch",
    "mixed": "behind waits of several kinds",
}
PHASES = {"g": (1, 11, 15, 67, 76, 77, 78), "c": (17, 58, 78, 82)}
QUEUES = (("g", ""), ("c", SECOND))
METRICS = ["g_ms", "c_ms", "missed_marks_per_frame"]
for prefix, _ in QUEUES:
    METRICS.extend(f"{prefix}_{name}_ms" for name in LABELS if prefix == "g" or name != "dlss")
    METRICS.extend(f"{prefix}_sent_{key}_ms" for key in WAITS)
    METRICS.extend(f"{prefix}_phase{num}_ms" for num in PHASES[prefix])


def items(line):
    for part in line.split("longest stretch in ms): ", 1)[1].split("; "):
        if part.startswith("the draws of all pipelines"):
            break
        match = MARK.fullmatch(part)
        if not match:
            raise ValueError(f"unrecognized card mark {part[:80]}")
        yield match[1], float(match[2])


def card_reports(lines):
    """Bound each complete report by consecutive log flushes, never by a guessed period."""
    last, block = None, None
    for line in lines:
        if CARD in line:
            if block is not None:
                yield block
            end = frame_report.timestamp(line.split()[0]).timestamp()
            head = HEADER.search(line)
            if not head or int(head[1]) == 0 or (last is not None and end <= last):
                raise ValueError("invalid card report header or time")
            block = dict(start=last, end=end, frames=int(head[1]), g_ms=float(head[2]),
                         c_ms=float(head[3]), missed_marks_per_frame=float(head[4]))
            last = end
            top = dict(items(line))
            for q, suffix in QUEUES:
                for name, label in LABELS.items():
                    if label + suffix in top:
                        block[f"{q}_{name}_ms"] = top[label + suffix]
        elif block and (PHASE in line or WAIT in line):
            if f"over {block['frames']} frames" not in line:
                raise ValueError("card report frame counts differ")
            if PHASE in line:
                for name, ms in items(line):
                    phase = re.match(r"phase (\d+)\b", name)
                    if phase:
                        q = "c" if name.endswith(SECOND) else "g"
                        block[f"{q}_phase{phase[1]}_ms"] = ms
            else:
                for q, suffix in QUEUES:
                    for key, label in WAITS.items():
                        match = re.search(re.escape(label + suffix) + r" ([\d.]+) ms in ", line)
                        if match:
                            block[f"{q}_sent_{key}_ms"] = float(match[1])
    if block is not None:
        yield block


def fold(reports, start, end):
    full = [r for r in reports if r["start"] is not None and start <= r["start"] < r["end"] <= end]
    n = sum(r["frames"] for r in full)
    row = dict(card_windows=len(full), card_frames=n)
    for key in METRICS:
        if n and all(key in r for r in full):
            row[key] = round(sum(r[key] * r["frames"] for r in full) / n, 3)
        else:
            row[key] = None
    return row


def copy_reports(lines):
    """COPY logs carry rounded per-frame values but no sample counts."""
    prev = None
    for line in lines:
        if "the copy queue per frame:" not in line:
            continue
        end = frame_report.timestamp(line.split()[0]).timestamp()
        mb = re.findall(r"\(([\d.]+)\)", line)
        counts = re.search(r"([\d.]+) fence signals; host submissions put behind it ([\d.]+), "
                           r"of them ([\d.]+) it had not reached", line)
        if not counts or len(mb) != 4 or (prev is not None and end <= prev):
            raise ValueError("invalid COPY report")
        if prev is not None:
            yield prev, end, (sum(map(float, mb)), *map(float, counts.groups()))
        prev = end


def fold_copies(reports, start, end):
    samples = [row for a, b, row in reports if start <= a < b <= end]
    keys = ("copy_MB", "copy_signals", "copy_behind", "copy_unreached")
    return dict(copy_windows=len(samples), **{
        k: round(statistics.mean(row[i] for row in samples), 3) if samples else None
        for i, k in enumerate(keys)
    })


def diagnostic_reports(lines):
    """Per-frame counts from diagnostics builds, each with its own window bounds."""
    last = {}
    for line in lines:
        if "host queues per frame:" in line:
            kind = "wait"
            parts = line.split("host queues per frame:", 1)[1].split("; compute ", 1)
            fields = {}
            for q, text in zip(("g", "c"), parts, strict=True):
                labels = {
                    "wait": r"([\d.]+) waits for " + ("compute flights" if q == "g" else "the graphics queue"),
                    "title": r"the title's value waits ([\d.]+)",
                    "shared": r"a texture or range both touch ([\d.]+)",
                    "send": (r"a send touching what a flight names ([\d.]+)" if q == "g"
                             else r"the sends ahead of them ([\d.]+)"),
                    "unknown": r"could not tell ([\d.]+)",
                    "setup": r"a title list's wait for earlier work ([\d.]+)",
                }
                if q == "c":
                    labels["fetch"] = r"the relay's fetch of card copies' pieces ([\d.]+)"
                counts = {}
                for name, pattern in labels.items():
                    match = re.search(pattern, text)
                    if not match:
                        raise ValueError(f"unrecognized {q} wait counter {name}")
                    counts[name] = float(match[1])
                # Each value is rounded independently to one decimal place.
                reasons = sum(x for key, x in counts.items() if key != "wait")
                if abs(counts["wait"] - reasons) > 0.05 * len(counts) + 1e-6:
                    raise ValueError(f"inconsistent {q} wait counts")
                fields.update({f"{q}_{key}_count": x for key, x in counts.items()})
        elif "bottom-of-pipe writes of the title per frame:" in line:
            kind = "mark"
            match = re.search(
                r"([\d.]+) at memory a value wait has named: their host list ended there ([\d.]+), "
                r"joined to the host list before with nothing between ([\d.]+), "
                r"left to their flight's end for want of a host list ([\d.]+); .*?"
                r"graphics ([\d.]+), compute ([\d.]+); .*?"
                r"from a mark before the flight's end ([\d.]+), from its end ([\d.]+)", line)
            if not match:
                raise ValueError("unrecognized bottom-of-pipe counters")
            fields = dict(zip(("named_writes", "write_cuts", "joined_writes", "unavailable_lists",
                               "g_extra_groups", "c_extra_groups", "early_matches", "end_matches"),
                              map(float, match.groups()), strict=True))
        elif "title barriers per frame:" in line:
            kind = "barrier"
            match = re.search(r"title barriers per frame: ([\d.]+) calls .*?; entries ([\d.]+) buffer, "
                              r"([\d.]+) texture; of the buffer entries ([\d.]+) kept as global barriers", line)
            if not match:
                raise ValueError("unrecognized title barrier counters")
            fields = dict(zip(("title_calls", "title_buffers", "title_textures", "global_pre_coalesce"),
                              map(float, match.groups()), strict=True))
        else:
            continue
        end = frame_report.timestamp(line.split()[0]).timestamp()
        if kind in last:
            if end <= last[kind]:
                raise ValueError(f"invalid {kind} counter time")
            yield last[kind], end, kind, fields
        last[kind] = end


def fold_diagnostics(reports, start, end):
    result = {}
    for kind in ("wait", "mark", "barrier"):
        samples = [row for a, b, group, row in reports if group == kind and start <= a < b <= end]
        if not samples:
            raise ValueError(f"no complete {kind} counter reports in segment")
        result[f"{kind}_windows"] = len(samples)
        for key in samples[0]:
            result[key] = round(statistics.mean(r[key] for r in samples), 3)
    return result


def meter_samples(path, offset):
    if offset is None:
        return []
    zone = timezone(timedelta(hours=offset))
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for fields in csv.reader(f, skipinitialspace=True):
            if len(fields) != 9:
                raise ValueError("expected a single GPU with nine nvidia-smi columns")
            date = datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f")
            t = date.replace(tzinfo=zone).timestamp()
            if rows and t <= rows[-1][0]:
                raise ValueError("expected one GPU and increasing sample times")
            rows.append((t, float(fields[1]), float(fields[3]), float(fields[5]), float(fields[8])))
    return rows


def routing(env, lines):
    workers = env.get("LARP_SUBRENDER_WORKERS")
    one = env.get("LARP_ONE_QUEUE")
    if "LARP_GPU_TIMING" in env:
        raise ValueError("LARP_GPU_TIMING can change queue routing")
    if one not in ("0", "1") or workers not in ("5", "6", "7", "8"):
        raise ValueError("provide explicit queue routing and subrender worker settings")
    if env.get("LARP_FG_PRESENT_QUEUE") != "0":
        raise ValueError("these trials require an explicit shared presentation queue")
    actual = re.findall(r"recording threads: (\d+) \(.*async compute off", "\n".join(lines))
    if (workers == "5" and actual) or (workers != "5" and set(actual) != {workers}):
        raise ValueError("expanded recording worker count not confirmed")
    merged = any("host queues: one (LARP_ONE_QUEUE=1)" in line for line in lines)
    if merged != (one == "1"):
        raise ValueError("merged queue setting does not match log")
    return workers, one


def validate_guides(lines):
    """Require the baseline RR setup. The hit-distance binding is logged only once."""
    expected = {
        "G-buffer pass matched": "pass=pass:29/28/28/28/34/28 size=[1920, 1088]",
        "bound real SpecularHitDistance buffer": "width=1920 height=1088 format=10 signed_full=true",
        "created guide targets": "size=[1920, 1080] hit=true reactive=false",
    }
    seen = set()
    for line in lines:
        if "Ray Reconstruction:" not in line:
            continue
        if "DLSS SR upscales this frame" in line or "falling back to DLSS SR" in line:
            raise ValueError("Ray Reconstruction reported an SR fallback")
        for event, settings in expected.items():
            if f"Ray Reconstruction: {event}" in line:
                if settings not in line:
                    raise ValueError(f"changed RR settings for {event}")
                seen.add(event)
    if seen != expected.keys():
        raise ValueError("missing RR setup: " + ", ".join(sorted(expected.keys() - seen)))


def measure(folder, offset, diagnostic_counts=False):
    lines = (folder / "err.log").read_text(encoding="utf-8-sig", errors="replace").splitlines()
    validate_guides(lines)
    route = (folder / "route.txt").read_text(encoding="utf-8-sig")
    env = dict(line.split(None, 1) for line in (folder / "env.txt").read_text(encoding="utf-8-sig").splitlines()
               if len(line.split(None, 1)) == 2)
    windows = stage_report.segments(lines, route)
    cards = list(card_reports(lines))
    copies = list(copy_reports(lines))
    counts = list(diagnostic_reports(lines)) if diagnostic_counts else None
    gpu = meter_samples(folder / "gpu.csv", offset)
    workers, one = routing(env, lines)
    fields = stage_report.FIELDS + ("seconds", "over_50ms", "p50_ms", "p95_ms")
    data = stage_report.measure_segments(folder, lines, env, windows, fields)
    for row, (name, start, end, _) in zip(data, windows, strict=True):
        if row["segment"] != name:
            raise ValueError("segment mismatch")
        summary = fold(cards, start, end)
        if (row["card_times"] == "1") != bool(summary["card_frames"]):
            raise ValueError(f"{name} missing full card windows, or unexpected timing")
        if one == "1" and summary["c_ms"]:
            raise ValueError("work measured on second queue despite forced merge")
        samples = [v for v in gpu if start <= v[0] < end]
        if offset is not None and (not samples or samples[0][0] - start > 1.5 or end - samples[-1][0] > 1.5
                                   or any(b[0] - a[0] > 1.5 for a, b in zip(samples, samples[1:]))):
            raise ValueError(f"{name} lacks GPU sample coverage, check UTC offset")
        meter = {k: round(statistics.mean(v[i] for v in samples), 2) if samples else None
                 for i, k in enumerate(("watts", "gpu_util_pct", "graphics_mhz", "memory_mib"), 1)}
        total_us = round(row.pop("seconds") * 1_000_000)
        yield dict(**row, total_us=total_us, mean_ms=round(total_us / row["n"] / 1000, 6),
                   workers=workers, one_queue=one,
                   gpu_samples=len(samples), **meter, **fold_copies(copies, start, end), **summary,
                   **(fold_diagnostics(counts, start, end) if counts is not None else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--gpu-utc-offset", type=float, help="read gpu.csv with this time zone offset in hours")
    parser.add_argument("--diagnostic-counts", action="store_true",
                        help="require debug queue and barrier reports and append counts per frame")
    args = parser.parse_args()
    rows = []
    for folder in args.paths:
        try:
            rows.extend(measure(folder, args.gpu_utc_offset, args.diagnostic_counts))
        except (OSError, ValueError, IndexError, KeyError) as exc:
            parser.error(f"{folder}: {exc}")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
