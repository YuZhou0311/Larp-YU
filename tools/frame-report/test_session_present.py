import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import session_present as full


class ContinuousSamples(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / 'env.txt').write_text(
            '\n'.join(f'{k} {v}' for k, v in full.stage_report.PROFILE.items()), encoding='utf-8')
        (self.folder / 'err.log').write_text(
            '2026-12-14T00:00:00Z DLSS: feature made preset="F" ray_reconstruction=true perf_quality=0 output=3840x2160\n'
            'render=1920x1080 output=3840x2160\nNVIDIA Image Scaling strength=0.20000000298\n'
            'title: ending (suspended)\n', encoding='utf-8')

    def test_includes_pause_outside_any_input_segment(self):
        base = dict(ms=30, p95=31, worst=7000)
        rows = [dict(base, utc='2026-12-14T00:00:22Z', _intervals=[3000000, 500000, 500000]),
                dict(base, utc='2026-12-14T00:00:29Z', _intervals=[7000000])]
        with patch.object(full.frames, 'windows', return_value=rows):
            result = full.session(self.folder)
        self.assertEqual((result['n'], result['max_ms'], result['over_1000ms']), (3, 7000, 1))
        self.assertEqual(result['report_gaps_over_100ms'], 0)

    def test_does_not_hide_an_incomplete_batch(self):
        with patch.object(full.frames, 'windows', return_value=[dict(utc='2026-12-14T00:00:26Z')]):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                full.session(self.folder)

    def test_rr_fallback_after_valid_start_is_excluded(self):
        with (self.folder / 'err.log').open('a', encoding='utf-8') as stream:
            stream.write('Ray Reconstruction: missing input; DLSS SR upscales this frame\n')
        with self.assertRaisesRegex(ValueError, 'RR fallback'):
            full.session(self.folder)

    def test_graph_flag_alone_cannot_certify_active_graph_and_lighting(self):
        with (self.folder / 'env.txt').open('a', encoding='utf-8') as stream:
            stream.write('\nLARP_RENDER_GRAPH 1\n')
        with self.assertRaisesRegex(ValueError, 'compiled native passes'):
            full.session(self.folder)
        with (self.folder / 'err.log').open('a', encoding='utf-8') as stream:
            stream.write('render graph: compiled native passes guides=4 nis=true batches=3\n')
        with self.assertRaisesRegex(ValueError, 'shader replaced'):
            full.session(self.folder)
