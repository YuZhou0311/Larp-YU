"""Align marked queue intervals with the CPU trace. Never infer engine utilization."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import stage_report


def union_us(spans, start, end):
    cursor = start
    total = 0
    for left, right in sorted(spans):
        if right < left:
            raise ValueError("reversed interval")
        if left >= end:
            break
        total += max(0, min(right, end) - max(cursor, left))
        cursor = max(cursor, right)
    return total


def map_spans(clocks, spans, start, end):
    """Interpolate between nearby clock samples. Subtract before converting to float."""
    if not spans:
        return []
    clocks = sorted(clocks)
    ticks = [sample[0] for sample in clocks]
    if len(ticks) < 2 or clocks[0][1] > start or clocks[-1][1] < end:
        raise ValueError("missing clock coverage")
    for (a, u, f), (b, v, g) in zip(clocks, clocks[1:]):
        if b <= a or v <= u or not f or f != g or abs((b - a) * 1e6 / f - (v - u)) > 500:
            raise ValueError("clock discontinuity")

    def convert(tick):
        i = max(0, min(len(ticks) - 2, bisect_right(ticks, tick) - 1))
        a, u, _ = clocks[i]
        b, v, _ = clocks[i + 1]
        return u + (tick - a) * (v - u) / (b - a)

    return [(convert(a), convert(b)) for a, b in spans if b >= ticks[0] and a <= ticks[-1]]

def read_flow(path):
    points, pending, clocks, gpu = {}, {}, defaultdict(list), defaultdict(list)
    events = []
    with path.open(newline="", encoding="utf-8") as src:
        reader = csv.reader(src)
        if next(reader, None) != "cpu_us,event,queue,a,b,c,d,dropped".split(","):
            raise ValueError("bad flow schema")
        for raw, event, q, a, b, c, d, lost in reader:
            us, q, a, b, c, d = map(int, (raw, q, a, b, c, d))
            if int(lost):
                raise ValueError("trace has dropped events")
            if event == "present":
                if a in points:
                    raise ValueError("duplicate frame")
                points[a] = us
            elif event == "calibrating":
                pending[q, a] = us
            elif event == "clock":
                before = pending.pop((q, a))
                if 0 <= us - before <= 100:
                    clocks[q].append((b, (before + us) / 2, c))
            elif event == "gpu":
                gpu[q].append((b, c))
            elif event not in ("execute", "sent", "signal"):
                events.append((us, event, q, a, b, c, d))
    return points, clocks, gpu, events


def fifo_metrics(events):
    """Per-operation dispatch delay only. A queued Present can legitimately be paced."""
    issued = {a: us for us, name, _, a, *_ in events if name == "issued"}
    seen = [(us, a, remaining) for us, name, _, a, remaining, *_ in events if name == "picked"]
    if not issued and not seen:
        return {}
    if any(b != a + 1 for (_, a, _), (_, b, _) in zip(seen, seen[1:])):
        raise ValueError("non-contiguous FIFO")
    delays = sorted(us - issued[seq] for us, seq, _ in seen if seq in issued)
    if not delays or delays[0] < 0:
        raise ValueError("invalid FIFO sample")
    return dict(fifo=len(delays), local_ops=sum(bool(left) for _, _, left in seen),
                fifo_p99_us=delays[(99 * len(delays) - 1) // 100], fifo_max_us=delays[-1])


def measure(folder):
    # Check the same title, settings, duration, route and suspension as stage_report.
    segments = list(stage_report.measure(folder))
    points, clocks, gpu, events = read_flow(folder / "flow.csv")
    lines = (folder / "err.log").read_text(encoding="utf-8-sig", errors="replace").splitlines()
    route = (folder / "route.txt").read_text(encoding="utf-8-sig")
    for row, (tag, t, u, frame) in zip(segments, stage_report.segments(lines, route), strict=True):
        start = points[frame]
        end = start + round((u - t) * 1e6)
        if max(points.values()) < end:
            raise ValueError("missing end of trace")
        sample = [e for e in events if start <= e[0] < end]
        counts = Counter(e[1] for e in sample)
        flips = [e for e in sample if e[1] == "flip"]
        n = len(flips)
        if not n or abs(n - row["n"]) > 5:
            raise ValueError("flip count disagrees with time window")
        mapped = [map_spans(clocks[q], gpu[q], start, end) for q in (0, 1)]
        g, c, both = [union_us(x, start, end) for x in (*mapped, mapped[0] + mapped[1])]
        waits = [e for e in sample if e[1] == "wait"]
        worst = max(flips, key=lambda e: e[4])

        def ms(value):
            return round(value / n / 1000, 4)

        fifo = fifo_metrics(sample)
        yield dict(run=folder.name, segment=tag, flips=n, slow=sum(e[4] > 50000 for e in flips),
                   **{name: fifo.get(name) for name in ("fifo", "local_ops", "fifo_p99_us", "fifo_max_us")},
                   worst_frame=worst[3], worst_ms=worst[4] / 1000, dispatch_ms=worst[5] / 1000,
                   fence_ms=worst[6] / 1000, g_ms=ms(g) if g else None, c_ms=ms(c) if c else None,
                   overlap_ms=ms(g + c - both) if g and c else None,
                   unmarked_ms=ms(end - start - both) if both else None,
                   lock_ms=ms(sum(e[5] for e in sample if e[1] == "submit")),
                   copy_waits=sum(e[3] == 2 for e in waits),
                   cross_waits=sum(e[3] != 2 for e in waits),
                   earlier_no_flags=sum(e[1] == "earlier" and not e[6] for e in sample),
                   **{name: counts[name] for name in
                      ("earlier", "covered", "last_group", "unknown_group", "untracked", "index_mismatch")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    rows = [row for folder in args.runs for row in measure(folder)]
    output = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    output.writeheader()
    output.writerows(rows)
