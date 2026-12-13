# Compare frame timing windows

Run with Python 3.9 or newer. Give the log, a start (inclusive), an end
(exclusive) and a new output stem. Use the same scene and settings for each run.

    python frame_report.py run.log 2026-01-01T09:00:00-03:00 2026-01-01T12:02:00Z sample
    python -m unittest

This example selects two minutes starting at noon UTC. Both boundaries and
the presentation summary timestamps must include `Z` or a numeric offset
such as `+05:30`. Fractions of a second may contain up to seven digits.
PowerShell round-trip dates are truncated to microseconds. The tool
compares instants in UTC and writes UTC timestamps ending in `Z`.
It rejects missing offsets, invalid timestamps and empty or reversed intervals.

The CSV keeps individual reports, selected by the timestamp of the presentation
summary. The JSON gives FPS from frame-weighted milliseconds, the median of
window P95 values and the largest reported interval. A full-run P95 cannot be
reconstructed from window percentiles. Boundaries select whole reports.

Set `LARP_PRESENT_INTERVALS=1` and enable info logging to record each
title present interval in microseconds, batched with the five-second report.
If every selected window has a matching batch, the JSON also includes
`present` with FPS from total elapsed time, global P50/P95/P99 and maximum
in milliseconds, and counts above the 30 and 35 FPS frame budgets.
The 1% and 0.1% lows are 1000 divided by the average milliseconds of the
slowest 1% and 0.1% of frames (sample count rounded up). A single hitch
can dominate the 0.1% low in short runs. The report also records the
longest streak over 1000/30 ms and the lowest rate over any 30 consecutive
intervals. Use contiguous gameplay windows for these two statistics.
`lows_at_least_20fps` checks both lows before rounding. Counts above
50, 100, 250 and 1000 ms use strict comparisons. Inspect the full timeline
as well as each timed route, since a stall between routes still affects play.
These are intervals between title present returns. Generated frames are
excluded. The separate `streamline` field uses the plugin's reported
presentation counts, including generated frames, only when every window
has matching counts, fully tagged inputs and zero status. It cannot measure screen refresh
timing. Keep `LARP_CARD_TIMES` off when measuring normal gameplay.

Optional GPU columns need LARP_CARD_TIMES=1 and a matching frame count.
The logger lists only the heaviest zones. A missing zone stays unknown and
coverage counts reports containing each metric. Queue waits may overlap.

## Check 30 FPS at 4K with DLSS Performance

For a native Windows Series X run on the tested RTX 5070 and Ryzen 5 7500F, the following
process settings keep the title clock at 60, pace ordinary presents at up
to 32 per second, and leave ray reconstruction on. Use these variables in
the launcher after it clears inherited overrides, or before launching the
executable directly.

~~~powershell
$env:LARP_RESOLUTION = "3840x2160"
$env:LARP_DISPLAY_MODE = "borderless"
$env:LARP_BORDERLESS_EXACT = "1"
$env:LARP_SUBRENDER_WORKERS = "6"
$env:LARP_UPSCALER = "dlss"
$env:LARP_UPSCALER_SCALE = "performance"
$env:LARP_RR = "on"
$env:LARP_FRAME_GENERATION = "off"
$env:LARP_FRAME_GENERATOR = "dlss"
$env:LARP_FRAME_RATE = "60"
$env:LARP_REFLEX = "off"
$env:LARP_PRESENT_FPS = "32"
$env:LARP_ASYNC_PRESENT = "1"
$env:LARP_PRESENT_INTERVALS = "1"
$env:LARP_LOG = "info"
~~~

The recording thread count and exact borderless window are machine-specific
tuning choices. Omit them to use the normal defaults on other hardware.
Check the log for the active 1920×1080 input, the 3840×2160 output and
ray reconstruction. The title allocates a padded 1920×1088 grid. Disabling
Reflex and pacing presents can add input latency. Both settings are
optional. A cap cannot speed up frames that already exceed the budget.
Compare the same route, cache state and input script. Report the time
range, both lows, the longest over-budget streak and the lowest 30-frame
rate alongside the mean. Record loading transitions separately.

On native Windows the optional worker can hold one finished picture while
graphics work continues on the following frame. This configuration uses
three swap chain buffers. The recorded intervals still use the timestamps
of actual Present returns. They do not measure display scanout. Compare
with `LARP_ASYNC_PRESENT=0` to test synchronous pacing. Keep the cap fixed
when isolating the cost of the worker. Inspect `ready_wait_us` to estimate
how long the worker holds a picture after observing the GPU fence.
The four entries in `late_mean_us` give mean delays from late submission,
the remaining fence or worker wakeup, timer overshoot and DXGI Present.
Each peak in `late_peak_us` may come from a different frame.

### Visually verify a route

For an interactive benchmark, set `LARP_INPUT_SCRIPT` to a valid initial
script (an empty file also works) and `LARP_INPUT_LIVE` to a separate
local file. Set `LARP_CAPTURE` to an existing output directory and
`LARP_CAPTURE_MANUAL=1` to suppress periodic readbacks. Leave
`LARP_CAPTURE_WORLD` and `LARP_CAPTURE_FRAMES` unset. Use a separate
save copy via `LARP_DATA_DIR`.

While the game runs, write a complete batch to the live file. The game
logs the acceptance time as `live input: new route`. Times in seconds are
relative to that event. A new batch cancels pending actions and resets
the scripted controls. Change the comment to replay a batch.

~~~text
# walking run 1
0s stick l 0 1
0s down A
30s up A
30s stick l 0 0
# end
~~~

Before and after each timed section, create an empty file named `now`
in the capture directory and wait for the next PNG. Verify the location
and camera before attributing a result to movement. Exclude capture
readbacks and menus from active sections. Report collisions, interrupted
routes and changes in viewpoint. Avoid combining unrelated sections
when calculating the slowest continuous interval.

### Short 4K RR comparisons

Run `python stage_report.py path/to/first path/to/second > comparison.csv`.
Each folder holds the full `err.log`, a whitespace-separated environment
snapshot in `env.txt`, and `route.txt` with the issued batches from the live
input script in order. Begin each batch with `# <timestamp>` using a zoned
ISO timestamp and end it with `# end`. Add one `# segment still 12` line to
measure 12 seconds from receipt. Give each measured segment its own name.
Keep at least one full reporting window after the final segment.

The tool checks the Series X test profile's rendering settings, route
receipt, coverage and clean shutdown. Verify the console choice separately
in the run command. The timestamps of individual intervals are reconstructed
from each batch's end time. Treat sub-frame alignment as approximate.
Hardware counters, script inputs and screenshots must still be inspected
before treating two samples as comparable. A test that misses its frame
target stays in the CSV.

### Comparing host queue routing

`queue_report.py` adds queue observations to each validated segment. Use
Python 3.10 or later. Explicitly set `LARP_SUBRENDER_WORKERS`, `LARP_ONE_QUEUE`
and `LARP_FG_PRESENT_QUEUE=0`. Leave `LARP_GPU_TIMING` unset, including for
the detailed runs. For the first pass set `LARP_CARD_TIMES=1` and allow at
least two complete five-second reports. Repeat without it for performance.
The tool checks the 4K branch's G-buffer signature, initial real hit-distance
binding and guide target configuration and rejects logged SR fallbacks.
One startup message cannot verify every frame's guide contents.

```powershell
python -B tools/frame-report/queue_report.py --gpu-utc-offset 8 .\Q7 .\Q5 .\Q5S
```

Omit the offset for runs without GPU samples. With it, place a single
GPU's unmodified `nvidia-smi` output in each run's `gpu.csv`. Use
`--format=csv,noheader,nounits -lms 500` and the following query order.

```text
timestamp,power.draw,power.limit,utilization.gpu,utilization.memory,clocks.current.graphics,clocks.current.memory,temperature.gpu,memory.used
```

`g_` and `c_` refer to two DIRECT queues. The latter carries guest compute
submissions. Only consecutive report boundaries inside the input segment
are used. Card windows are frame weighted. COPY summaries have no frame
count and are averaged per report. Empty fields have insufficient evidence.
The tag on a sent gap names a preceding wait and does not assign a cause.
The probe estimate overlaps other gap fields. See the
[experiment notes](../../docs/4k-queue-experiments.zh-CN.md) for limits.

For a build with the diagnostics feature, add `--diagnostic-counts` when
both `larp_gpu::queues` and `larp_gpu::barriers` have debug logging enabled.
Queue waits, bottom-of-pipe writes, and title barriers are sampled separately.
Each must have at least one complete window per segment. The extra fields are
averages of per-frame counts, weighted equally per complete report. The
global count precedes coalescing. A wait attributed to one reason can
also enforce other dependencies. Early and end matches refer to guest
value waits resolved by an in-flight write. They are not additional GPU
wait commands and do not say how much time a signal saved.
