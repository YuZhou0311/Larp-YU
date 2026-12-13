import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import queue_report as qr


GUIDES = (
    "Ray Reconstruction: G-buffer pass matched pass=pass:29/28/28/28/34/28 size=[1920, 1088]\n"
    "Ray Reconstruction: bound real SpecularHitDistance buffer width=1920 height=1088 format=10 signed_full=true\n"
    "Ray Reconstruction: created guide targets size=[1920, 1080] hit=true reactive=false\n"
)


def sample(time, frames, ms, item="between lists 1.0 (3.0, 1.0)"):
    return (f"2026-12-13T19:00:{time:02d}Z INFO {qr.CARD}, per frame over {frames} frames: "
            f"graphics queue {ms} ms in 120 kinds, compute queue 1.23 ms in 4 kinds, "
            f"0.0 marks not taken (list full); the heaviest as ms a frame "
            f"(stretches a frame, the longest stretch in ms): {item}; "
            "the draws of all pipelines by their last stage's program: pixel a 1.00")


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.base = qr.frame_report.timestamp("2026-12-13T19:00:00Z").timestamp()
        self.env = dict(LARP_SUBRENDER_WORKERS="5", LARP_ONE_QUEUE="0", LARP_FG_PRESENT_QUEUE="0")

    def test_only_whole_windows_and_frame_weighted_means(self):
        reports = list(qr.card_reports([sample(3, 500, 50), sample(8, 90, 35), sample(13, 150, 27),
                                       sample(18, 500, 20)]))
        row = qr.fold(reports, self.base + 3, self.base + 17)
        self.assertEqual((row["card_windows"], row["card_frames"], row["g_ms"]), (2, 240, 30.0))
        self.assertEqual(row["c_ms"], 1.23)
        self.assertEqual(qr.fold(reports, self.base, self.base + 3)["card_frames"], 0)
        self.assertIsNone(qr.fold(reports, self.base + 4, self.base + 9)["g_ms"])

    def test_queue_suffixes_wait_and_phase_breakdown(self):
        lines = [
            sample(1, 100, 30),
            sample(6, 105, 29, "between lists (compute queue) 9.6 (2.0, 6.5); between lists 0.5 (1.0, 0.5)"),
            f"{qr.PHASE}, per frame over 105 frames (stretches a frame, the longest stretch in ms): "
            "phase 1: lighting 7.4 (1.0, 7.5); phase 78: g-buffer, ray-tracing structures (compute queue) "
            "0.55 (1.0, 0.6)",
            f"{qr.WAIT}, per frame over 105 frames, by the waits put on their queue ahead of them: "
            "behind a wait for the other queue 0.2 ms in 1.0 stretches; "
            "behind a wait for the other queue (compute queue) 1.3 ms in 2.0 stretches",
        ]
        row = qr.fold(qr.card_reports(lines), self.base, self.base + 10)
        self.assertEqual((row["g_gap_ms"], row["c_gap_ms"]), (0.5, 9.6))
        self.assertEqual((row["g_phase1_ms"], row["c_phase78_ms"]), (7.4, 0.55))
        self.assertEqual((row["g_sent_other_ms"], row["c_sent_other_ms"]), (0.2, 1.3))
        with self.assertRaises(ValueError):
            list(qr.card_reports(lines[:-1] + [lines[-1].replace("105 frames", "101 frames")]))

    def test_truncated_top_list_never_imputes_missing_entries(self):
        reports = qr.card_reports([sample(1, 100, 30), sample(6, 100, 32),
                                   sample(11, 100, 27, "compute abc 1.0 (3.0, 1.0)")])
        row = qr.fold(reports, self.base, self.base + 12)
        self.assertIsNone(row["g_gap_ms"])
        self.assertIsNone(row["g_unsent_ms"])

    def test_copy_volume_is_in_mb_and_separate_from_wait_count(self):
        line = (" the copy queue per frame: copies sent (MB) of the fed graphics heap 1.0 (0.01), "
                "of buffer objects 69.9 (17.36), of taken buffers 11.1 (8.54), of pieces 8.4 (0.37); "
                "4.3 lists, 4.3 fence signals; host submissions put behind it 4.0, of them 3.4 it had not reached")
        rows = qr.copy_reports([f"2026-12-13T19:00:0{n}Z" + line for n in range(4)])
        result = qr.fold_copies(rows, self.base + 1, self.base + 3)
        self.assertEqual((result["copy_MB"], result["copy_windows"], result["copy_unreached"]), (26.28, 2, 3.4))

    def test_diagnostic_counts_have_independent_windows_and_check_reasons(self):
        waits = (" host queues per frame: graphics 3.0 submissions prepared; 2.0 waits for compute flights "
                 "(the title's value waits 1.4, a texture or range both touch 0.5, "
                 "a send touching what a flight names 0.0, could not tell 0.1 (omitted), "
                 "a title list's wait for earlier work 0.0); compute 9.0 prepared; "
                 "7.0 waits for the graphics queue, each by what asked the furthest "
                 "(the title's value waits 5.0, the sends ahead of them 0.3, "
                 "a texture or range both touch 1.7, could not tell 0.0 (omitted), "
                 "a title list's wait for earlier work 0.0, the relay's fetch of card copies' pieces 0.0)")
        barriers = (" title barriers per frame: 700.0 calls (0.0 empty); entries 1500.0 buffer, "
                    "2000.0 texture; of the buffer entries 1350.0 kept as global barriers")
        marks = (" bottom-of-pipe writes of the title per frame: of the values, "
                 "29.9 at memory a value wait has named: their host list ended there 24.0, "
                 "joined to the host list before with nothing between 5.9, "
                 "left to their flight's end for want of a host list 0.0; "
                 "groups: graphics 5.0, compute 3.1; waits: "
                 "from a mark before the flight's end 5.3, from its end 13.9")

        def at(sec, line):
            return f"2026-12-13T19:00:{sec:02d}Z" + line

        lines = [at(1, waits), at(1, barriers), at(2, marks), at(2, waits), at(3, waits),
                 at(4, marks), at(6, barriers)]
        reports = list(qr.diagnostic_reports(lines))
        data = qr.fold_diagnostics(reports, self.base + 1, self.base + 6)
        self.assertEqual((data["wait_windows"], data["barrier_windows"]), (2, 1))
        self.assertEqual((data["g_wait_count"], data["g_unknown_count"]), (2.0, 0.1))
        self.assertEqual((data["c_send_count"], data["global_pre_coalesce"]), (0.3, 1350.0))
        self.assertEqual((data["write_cuts"], data["c_extra_groups"], data["early_matches"]), (24.0, 3.1, 5.3))
        with self.assertRaises(ValueError):
            qr.fold_diagnostics(reports, self.base + 1.5, self.base + 7)
        for bad in (waits.replace("1.4", "6.4"), waits.replace("could not tell", "unknown"),
                    marks.replace("from its end", "at the end"),
                    barriers.replace("entries 1500.0 buffer", "entries 1 texture")):
            with self.assertRaises(ValueError):
                list(qr.diagnostic_reports([at(1, bad)]))

    def test_meter_utc_offset_and_duplicate_samples(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "gpu.csv"
            line = "2026/12/14 03:00:00.500, 166.10, 250, 98, 20, 3000, 14111, 60, 9973\n"
            path.write_text(line, encoding="utf-8")
            self.assertEqual(qr.meter_samples(path, 8), [(self.base + 0.5, 166.1, 98, 3000, 9973)])
            path.write_text(line * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                qr.meter_samples(path, 8)

    def test_recording_settings_must_match_the_run(self):
        seven = "recording threads: 7 (index bytes [21, 22] for the added ones), 100 setters reach each; async compute off"
        self.assertEqual(qr.routing(dict(self.env, LARP_SUBRENDER_WORKERS="7"), [seven]), ("7", "0"))
        for extra in [dict(LARP_GPU_TIMING="0"), dict(LARP_ONE_QUEUE="1"), dict(LARP_SUBRENDER_WORKERS="7"),
                      dict(LARP_FG_PRESENT_QUEUE="1")]:
            with self.assertRaises(ValueError):
                qr.routing(dict(self.env, **extra), [])
        with self.assertRaises(ValueError):
            qr.routing(self.env, [seven])

    def test_guide_mismatch_missing_bind_and_later_fallback(self):
        lines = GUIDES.splitlines()
        qr.validate_guides(lines)
        for changed in (lines[1:], lines[:1] + lines[2:], lines + [lines[2].replace("hit=true", "hit=false")],
                        lines + ["Ray Reconstruction: G-buffer not bound; DLSS SR upscales this frame"]):
            with self.assertRaises(ValueError):
                qr.validate_guides(changed)

    def test_shared_present_stats_and_unrounded_time(self):
        # Two intervals straddle the input boundaries and must be excluded.
        values = [20_000] + [49_000] * 18 + [48_000, 50_001, 20_000]
        span = dict(utc="2026-12-13T19:00:01.010001Z", frames=len(values), _intervals=values,
                    ms=49, p95=49, worst=50.001)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            env = dict(qr.stage_report.PROFILE, **self.env)
            (p / "env.txt").write_text("".join(f"{k} {v}\n" for k, v in env.items()), encoding="utf-8")
            (p / "err.log").write_text(GUIDES +
                'DLSS: feature made preset="F" ray_reconstruction=true perf_quality=0 output=3840x2160\n'
                'render=1920x1080 output=3840x2160\nNVIDIA Image Scaling strength=0.20000000298\n'
                '2026-12-13T19:00:00Z live input: new route steps=1 frame=40\ntitle: ending (suspended)\n',
                encoding="utf-8")
            (p / "route.txt").write_text("# 2026-12-13T19:00:00Z\n# segment still 1\n# end\n", encoding="utf-8")
            with patch.object(qr.frame_report, "windows", return_value=[span]):
                [stage] = qr.stage_report.measure(p)
                [row] = qr.measure(p, None)
            self.assertEqual(stage, {k: row[k] for k in stage})
            self.assertEqual((row["n"], row["total_us"], row["over_50ms"]), (20, 980001, 1))
            self.assertEqual(row["mean_ms"], 49.00005)
            self.assertIsNone(row["g_ms"])
            with patch.object(qr.frame_report, "windows", return_value=[span]), self.assertRaises(ValueError):
                (p / "gpu.csv").write_text("2026/12/14 08:00:00.500, 166, 250, 98, 20, 3000, 14111, 60, 9973\n",
                                           encoding="utf-8")
                list(qr.measure(p, 8))
