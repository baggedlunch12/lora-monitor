#!/usr/bin/env python3
"""KrakenSDR receiver, with a stand-in for librtlsdr (no radio needed)."""
import ctypes
import threading
import unittest
import numpy as np
from kraken import CALLBACK, Kraken
from monitor import limits
from survey import parse_range, rate_for, steps


class FakeLib:
    """Hands out bytes 0, 1, 2, ... (mod 256) as fast as asked, like read_async does."""

    def __init__(self):
        self.rate = self.freq = None
        self.stop = threading.Event()
        self.gain = None

    def rtlsdr_set_sample_rate(self, dev, fs):
        self.rate = fs

    def rtlsdr_get_sample_rate(self, dev):
        return self.rate

    def rtlsdr_set_center_freq(self, dev, f):
        self.freq = f

    def rtlsdr_reset_buffer(self, dev):
        pass

    def rtlsdr_set_tuner_gain(self, dev, tenths):
        self.gain = tenths

    def rtlsdr_cancel_async(self, dev):
        self.stop.set()

    def rtlsdr_read_async(self, dev, callback, ctx, count, length):
        length = 1000           # not a multiple of 256, so a lost buffer would break the count
        self.stop.clear()
        n = 0
        while not self.stop.is_set():
            data = (np.arange(n, n + length) % 256).astype(np.uint8)
            n += length
            callback(data.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), length, None)
        return 0


def fake_kraken():
    k = Kraken.__new__(Kraken)
    k.lib, k.dev, k.gains = FakeLib(), None, [0, 9, 14, 27, 297, 402, 496]
    k.gain = 0
    return k


class TestKraken(unittest.TestCase):
    def test_blocks_in_order(self):          # the ramp hits 0 and 255, so it warns of clipping
        k, fs = fake_kraken(), 1_000_000
        got = list(k.blocks(906_875_000, fs, seconds=0.3, hop_s=0.1))
        self.assertEqual(len(got), 3)
        self.assertEqual(k.lib.freq, 906_875_000)
        x = np.concatenate(got)
        raw = np.empty(2 * len(x), np.float32)
        raw[0::2], raw[1::2] = x.real, x.imag
        n = np.round(raw * 128 + 127.4).astype(int)
        start = n[0]
        self.assertTrue((n == (start + np.arange(len(n))) % 256).all(), "samples lost or out of order")
        self.assertEqual(start, 2 * int(0.1 * fs) % 256, "the first 0.1 s after tuning is skipped")

    def test_stops_when_left(self):
        k = fake_kraken()
        for i, block in enumerate(k.blocks(906_875_000, 1_000_000, hop_s=0.05)):
            if i == 4:
                break
        self.assertTrue(k.lib.stop.is_set())
        self.assertEqual(len(list(k.blocks(904_600_000, 2_000_000, seconds=0.1, hop_s=0.05))), 2)

    def test_limits(self):
        k = fake_kraken()
        with self.assertRaises(SystemExit):
            next(k.blocks(906_875_000, 4_000_000))
        with self.assertRaises(SystemExit):
            next(k.blocks(2_440_000_000, 1_000_000))
        self.assertEqual(k.set_gain(40), 40.2)
        self.assertEqual(k.set_gain(76), 49.6)
        self.assertEqual(limits("kraken")[0], (24, 1766))

    def test_survey(self):
        self.assertEqual(rate_for(915, limits("kraken")[1]), 2_000_000)
        self.assertEqual(rate_for(915), 4_000_000)
        c = steps(902, 928, limits("kraken")[1])
        self.assertTrue(len(c) > len(steps(902, 928)))
        self.assertLessEqual(c[0] / 1e6 - 0.8, 902)
        self.assertGreaterEqual(c[-1] / 1e6 + 0.8, 928)
        self.assertEqual(parse_range("433", "kraken"), (433.05, 434.79))
        with self.assertRaises(Exception):
            parse_range("2.4g", "kraken")
        parse_range("2.4g", "b205")

    def test_callback_type(self):
        self.assertTrue(issubclass(CALLBACK, ctypes._CFuncPtr))


if __name__ == "__main__":
    unittest.main()
