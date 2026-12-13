import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import frame_report


class FrameTests(unittest.TestCase):
    def test_power_shell_round_trip_time(self):
        self.assertEqual(frame_report.timestamp("2026-12-13T17:11:01.3479579+08:00"),
                         frame_report.timestamp("2026-12-13T09:11:01.347957Z"))
        with self.assertRaises(ValueError):
            frame_report.timestamp("2026-12-13T09:11:01.34795799Z")

    def test_low_threshold_before_rounding_and_strict_hitch_counts(self):
        def measure(samples):
            row = dict(utc="t", ms=30, frames=len(samples), p95=30, worst=50, _intervals=samples)
            return frame_report.summarize([row])["present"]

        self.assertTrue(measure([50_000])["lows_at_least_20fps"])
        edge = measure([50_001])
        self.assertEqual(edge["low_0_1pct_fps"], 20.0)
        self.assertFalse(edge["lows_at_least_20fps"])
        stats = measure([50_000, 100_000, 250_000, 1_000_000, 6_258_606])
        self.assertEqual([stats[f"over_{ms}ms"] for ms in [50, 100, 250, 1000]], [4, 3, 2, 1])

    def test_lows_use_slowest_intervals_and_streaks_keep_their_order(self):
        def row(samples):
            return dict(frames=len(samples), ms=30, p95=30, worst=60, utc="t", _intervals=samples)

        rows = [row([30000] * 98 + [33333, 40000]), row([60000, 33334, 30000])]
        stats = frame_report.summarize(rows)["present"]
        self.assertEqual(stats["low_1pct_fps"], 20)
        self.assertEqual(stats["low_0_1pct_fps"], 16.667)
        self.assertEqual(stats["over_30fps_budget"], 3)
        self.assertEqual(stats["longest_over_30fps_streak"], 3)
        self.assertEqual(stats["worst_30_frames_fps"], round(30_000_000 / 946667, 3))
        short = frame_report.summarize([row([40000, 10000, 40000])])["present"]
        self.assertIsNone(short["worst_30_frames_fps"])
        self.assertEqual(short["longest_over_30fps_streak"], 1)

    def test_streamline_counts_do_not_inflate_render_rate(self):
        lines = [
            "title present intervals (us): [40000, 40000]",
            "2026-01-01T00:00:01Z times between presents over 2 frames: median 40, 95th percentile 40, longest 40",
            "25 fps, 40 ms/frame, 100 draws/frame; dropped per frame: 0",
        ]
        for count, status, tagged, shown in [
            (2, 0, 2, 4), (1, 0, 2, 4), (2, 1, 2, 4), (2, 0, 1, 2), (2, 0, 2, 0)
        ]:
            note = (f"Streamline: reported presentation counts presents={count} shown={shown} "
                    f"tagged={tagged} missing={2-tagged} status={status}")
            result = frame_report.summarize(list(frame_report.windows(lines + [note])))
            self.assertEqual(result["present"]["fps"], 25.0)
            if (count, status, tagged, shown) == (2, 0, 2, 4):
                self.assertEqual(result["streamline"]["reported_fps"], 50.0)
            else:
                self.assertNotIn("streamline", result)

    def test_raw_present_statistics_require_every_selected_window(self):
        def report(second, samples):
            return [
                f"title present intervals (us): {samples}",
                f"2026-01-01T00:00:0{second}Z times between presents over 2 frames: median 1, 95th percentile 2, longest 2",
                "30 fps, 33.3 ms/frame, 100 draws/frame; dropped per frame: 0",
            ]

        first = report(1, "[20000, 28571]")
        second = report(2, "[28572, 40000]")
        rows = list(frame_report.windows(first + second))
        stats = frame_report.summarize(rows)["present"]
        self.assertEqual(stats["fps"], round(4_000_000 / 117143, 3))
        self.assertEqual(stats["p50_ms"], 28.572)
        self.assertEqual(stats["p99_ms"], 40)
        self.assertEqual(stats["over_35fps_budget"], 2)
        for bad in ("[100]", "[1, -1]", "[1, true]", "[1, 2", "null"):
            rows = list(frame_report.windows(first + report(2, bad)))
            self.assertNotIn("present", frame_report.summarize(rows))
        start = frame_report.timestamp("2026-01-01T00:00:02Z")
        rows = list(frame_report.windows(first + second[1:], start))
        self.assertNotIn("present", frame_report.summarize(rows))

    def test_weight_time_by_frames_and_keep_missing_zones_unknown(self):
        lines = [
            "2026-01-01T00:00:00Z times between presents over 10 frames: median 90, 95th percentile 120, longest 150",
            "10 fps, 100 ms/frame, 10 draws/frame; dropped per frame: 0",
            "card's time by what ran, per frame over 10 frames: graphics queue 23 ms",
            "2026-01-01T00:00:01Z times between presents over 30 frames: median 48, 95th percentile 60, longest 80",
            "20 fps, 50 ms/frame, 12 draws/frame; dropped per frame: 0",
            "card's time by what ran, per frame over 29 frames: graphics queue 40 ms",
            "2026-01-01T00:00:02Z times between presents over 2 frames: median 1, 95th percentile 2, longest 2",
        ]
        result = frame_report.summarize(list(frame_report.windows(lines)))
        self.assertEqual(result["frames"], 40)
        self.assertEqual(result["fps"], 16)
        self.assertEqual(result["median_window_p95"], 90)
        self.assertEqual(result["worst"], 150)
        self.assertEqual(result["gpu"], 23)
        self.assertEqual(result["coverage"]["gpu"], 1)
        self.assertIsNone(result["bvh"])
        self.assertEqual(result["dropped"], 0)

    def test_color_missing_and_mismatched_windows(self):
        header = "times between presents over 3 frames: median 22, 95th percentile 23, longest 24"
        lines = [
            "\x1b[2m2026-01-01T00:00:01Z\x1b[0m " + header,
            "40 fps, 25 ms/frame, 100 draws/frame; dropped per frame: 1",
            "card's time by what ran, per frame over 2 frames: graphics queue 21 ms",
            "2026-01-01T00:00:02Z " + header,
            "2026-01-01T00:00:03Z times between presents over 0 frames:",
        ]
        rows = list(frame_report.windows(lines))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["utc"], "2026-01-01T00:00:01Z")
        self.assertIsNone(frame_report.summarize(rows)["gpu"])
        with self.assertRaises(ValueError):
            frame_report.summarize([])

    def test_offsets_midnight_fraction_and_exclusive_end(self):
        lines = []
        for stamp in [
            "2025-12-31T23:59:59.999999Z",
            "2025-12-31T21:00:00-03:00",
            "2026-01-01T05:30:00.249999+05:30",
            "2026-01-01T00:00:00.250Z",
        ]:
            lines.extend([
                stamp + " times between presents over 2 frames: median 1, 95th percentile 2, longest 2",
                "20 fps, 50 ms/frame, 12 draws/frame; dropped per frame: 0",
            ])
        start = frame_report.timestamp("2026-01-01T01:00:00+01:00")
        end = frame_report.timestamp("2025-12-31T21:00:00.25-03:00")
        rows = list(frame_report.windows(lines, start, end))
        self.assertEqual([r["utc"] for r in rows], [
            "2026-01-01T00:00:00Z", "2026-01-01T00:00:00.249999Z",
        ])
        self.assertEqual(frame_report.summarize(rows)["end"], rows[-1]["utc"])

    def test_reject_bad_log_timestamp(self):
        for stamp in ["2026-01-01T00:00:00", "bad", "2026-01-01T00:00:00+03:60"]:
            line = stamp + " times between presents over 2 frames: median 1, 95th percentile 2, longest 2"
            with self.subTest(stamp=stamp), self.assertRaisesRegex(ValueError, "line 1"):
                list(frame_report.windows([line]))

    def test_cli_rejects_invalid_intervals_before_writing(self):
        start = "2026-01-01T00:00:00Z"
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "run.log"
            log.write_text("", encoding="utf-8")
            for end, message in [
                ("2026-01-01T01:00:00", "timestamp"),
                ("2026-02-30T01:00:00Z", "timestamp"),
                ("2026-01-01T01:00:00+01:00", "earlier"),
                ("2026-01-01T01:00:00+02:00", "earlier"),
            ]:
                with self.subTest(end=end):
                    result = subprocess.run(
                        [sys.executable, frame_report.__file__, log, start, end, Path(folder) / "out"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(message, result.stderr)
            self.assertEqual(list(Path(folder).iterdir()), [log])


if __name__ == "__main__":
    unittest.main()
