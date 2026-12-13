import tempfile
from pathlib import Path
import unittest

import flow_report as flow


class FlowTests(unittest.TestCase):
    def test_fifo_boundary_and_order(self):
        sample = [(1, "picked", 3, 1, 1), (10, "issued", 3, 2, 0), (15, "picked", 3, 2, 0)]
        self.assertEqual(flow.fifo_metrics(sample)["fifo_p99_us"], 5)
        with self.assertRaises(ValueError):
            flow.fifo_metrics(sample + [(20, "picked", 3, 4, 0)])

    def test_union_clips_nested_and_separate_intervals(self):
        spans = [(1, 10), (3, 7), (12, 20), (19, 25), (25, 30)]
        self.assertEqual(flow.union_us(spans, 5, 26), 19)
        self.assertEqual(flow.union_us(spans, 10, 12), 0)
        self.assertRaises(ValueError, flow.union_us, [(5, 2)], 1, 7)

    def test_separate_origins_and_frequency(self):
        us = 1800000000000000000
        a = flow.map_spans([(us, 0, 10**9), (us+1000000, 1000, 10**9)],
                           [(us+5, us+500000)], 0, 1000)
        b = flow.map_spans([(50, 0, 10**6), (1050, 1000, 10**6)], [(300, 800)], 0, 1000)
        self.assertAlmostEqual(a[0][0], 0.005)
        self.assertAlmostEqual(flow.union_us(a + b, 0, 1000), 749.995)

    def test_clock_quality(self):
        with self.assertRaises(ValueError):
            flow.map_spans([(0, 0, 10**6), (99, 90, 10**6)], [(1, 2)], 0, 100)
        with self.assertRaises(ValueError):
            flow.map_spans([(0, 0, 10**6), (5, 999, 10**6)], [(1, 2)], 0, 100)

    def test_drop_detection(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "flow.csv"
            path.write_text("cpu_us,event,queue,a,b,c,d,dropped\n1,flip,3,42,2,0,0,1\n")
            self.assertRaises(ValueError, flow.read_flow, path)
