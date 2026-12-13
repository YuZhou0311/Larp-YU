import unittest

import stage_report as sr


class StageTests(unittest.TestCase):
    def setUp(self):
        self.lines = [
            'DLSS: feature made preset="F" ray_reconstruction=true perf_quality=0 output=3840x2160',
            'render=1920x1080 output=3840x2160',
            'NVIDIA Image Scaling strength=0.20000000298',
            '2026-12-13T23:00:01.020Z live input: new route steps=2 frame=37',
            'title: ending (suspended)',
        ]
        self.route = '# 2026-12-13T23:00:01Z\n# segment moving 12\n0s stick l 0 1\n# end\n'

    def test_markers_follow_received_input(self):
        sr.validate(self.lines, sr.PROFILE)
        [(name, start, end, frame)] = sr.segments(self.lines, self.route)
        self.assertEqual((name, end - start, frame), ('moving', 12, 37))
        self.assertEqual(start, sr.report.timestamp('2026-12-13T23:00:01.020Z').timestamp())

    def test_fallback_or_incomplete_run_rejected(self):
        for bad in [self.lines[:-1], self.lines[1:], self.lines + [self.lines[0].replace('"F"', '"E"')],
                    self.lines + [self.lines[0].replace('perf_quality=0', 'perf_quality=1')]]:
            with self.assertRaises(ValueError):
                sr.validate(bad, sr.PROFILE)
        with self.assertRaises(ValueError):
            sr.validate(self.lines, dict(sr.PROFILE, LARP_FRAME_GENERATION='on'))

    def test_missing_input_or_mismatched_clock_rejected(self):
        for batch in [self.route * 2, self.route.replace('23:00:01', '23:00:00'), self.route.replace('12\n', '0\n')]:
            with self.assertRaises(ValueError):
                sr.segments(self.lines, batch)
