"""Summarize the continuous recorded portion of a test, including unstamped motion and captures."""
import argparse
import csv
import sys
from pathlib import Path

import frame_report as frames
import stage_report


def session(folder):
    lines = (folder / "err.log").read_text(encoding="utf-8-sig", errors="replace").splitlines()
    settings = (folder / "env.txt").read_text(encoding="utf-8-sig").splitlines()
    env = dict(parts for s in settings if len(parts := s.split(None, 1)) == 2)
    stage_report.validate(lines, env)
    failures = ("DLSS SR upscales", "falling back to DLSS SR", 'to="DLSS SR"', "DLSS: a call failed")
    if any(reason in line for line in lines for reason in failures):
        raise ValueError(f"RR fallback or failed evaluation for {folder.name}")
    if env.get("LARP_RENDER_GRAPH") == "1":
        required = ("render graph: compiled native passes guides=4 nis=true batches=3",
                    'shader replaced hash="34fb51b8a0312e82" stage="compute"')
        for marker in required:
            if not any(marker in line for line in lines):
                raise ValueError(f"unconfirmed graph profile for {folder.name}: {marker}")
    # Use the same fixed warm-up for both versions and all routes.
    started = next(frames.timestamp(s.split()[0]).timestamp()
                   for s in lines if "DLSS: feature made" in s)
    begin = started + 21
    last = reference = None
    data = []
    gaps = 0
    for row in frames.windows(lines):
        us = row.get("_intervals")
        if not us:
            if frames.timestamp(row["utc"]).timestamp() >= begin:
                raise ValueError(f"incomplete Present batch for {folder.name}")
            continue
        reference = row
        end = frames.timestamp(row["utc"]).timestamp()
        t = end - sum(us) / 1e6
        if last is not None and abs(t - last) > .1 and t > begin:
            gaps += 1
        for dt in us:
            if t >= begin:
                data.append(dt)
            t += dt / 1e6
        last = end
    if not data:
        raise ValueError(f"no complete Present samples for {folder.name}")
    stats = frames.summarize([{**reference, "frames": len(data), "_intervals": data}])["present"]
    return dict(run=folder.name, start_after_feature_s=21, n=len(data), report_gaps_over_100ms=gaps, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    rows = [session(path) for path in parser.parse_args().runs]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
