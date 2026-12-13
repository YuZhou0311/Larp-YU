"""Scalar equivalence oracle for LARP_FOLIAGE_PACK_ROWS, including adjacent-word loads."""
import unittest


class FoliageRows(unittest.TestCase):
    def test_three_samples_in_every_lane(self):
        for lane in range(32):
            for valid in (2, 3, 6, 7):
                for bits in range(8):
                    # Two words of nonzero padding expose accidental extra bits.
                    source = (0xF7E8D69B65D4C32BFAADBAAD & ~(7 << (31 + lane))) | (bits << (31 + lane))
                    accessed = {1}

                    def load(index):
                        accessed.add(index)
                        return (source >> (32 * index)) & 0xffffffff

                    word = load(1)
                    row = word << 1 if not lane else word >> (lane - 1)
                    if not lane and valid & 1:
                        row |= load(0) >> 31
                    if lane == 31 and valid & 4:
                        row |= (load(2) & 1) << 2
                    packed = ((row & valid) * 0x10101) & 0x40201
                    expected = 0
                    reads = set()
                    for x in range(3):
                        if valid & (1 << x):
                            index = 31 + lane + x
                            reads.add(index // 32)
                            expected |= ((source >> index) & 1) << (9 * x)
                    self.assertEqual(accessed, reads)
                    for yz in range(9):
                        self.assertEqual(packed << yz, expected << yz)
