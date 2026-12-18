#!/usr/bin/env python3
"""Direction finding with the KrakenSDR's five channels, against a simulated KrakenSDR (no radio needed)."""
import ctypes
import threading
import time
import unittest
import numpy as np
from doa import ambiguous, bearing, combine, covariance, positions, steering
from kraken import NFFT, KrakenArray

FREQ = 906_875_000
FS = 1_000_000
ARRAY_FS = 250_000       # the simulated KrakenSDR keeps up with real time at this rate on a Pi 4
CHUNK = 16_384
POOL = 61               # chunks of random numbers, about a second, reused


class FakeKraken:
    """Five channels that started at different moments, each with its own phase and drift, in 8 bits.

    While the noise source is on, every channel hears the same noise; otherwise a signal from
    `towards` degrees (relative to the array's heading), plus each channel's own noise.
    """

    def __init__(self, towards, shape="circle", size=0.1):
        rng = np.random.default_rng(7)
        self.start = [0, 6020, 4545, 6716, 3907]                # samples each channel began late by
        self.phase = rng.uniform(-np.pi, np.pi, 5)
        self.rate = 2 * np.pi * 0.0715 / ARRAY_FS * np.array([0, -1, -2, -1, -1])
        self.gain = np.array([1, 0.9, 1.1, 1.05, 0.95])
        self.a = steering(positions(shape, size), FREQ, [towards])[0]
        self.switches, self.t0 = [(0, False)], None
        self.made = [0] * 5                  # the newest moment each channel has produced
        self.stop = threading.Event()
        pool = np.random.default_rng(1).standard_normal((POOL, 7, 2, CHUNK)).astype(np.float32)
        self.pool = (pool[..., 0, :] + 1j * pool[..., 1, :]).astype(np.complex64)    # made once: quick enough for real time

    def rtlsdr_set_bias_tee_gpio(self, dev, gpio, on):
        self.switches.append((max(self.made), bool(on)))      # from the newest moment on

    def rtlsdr_set_sample_rate(self, dev, fs): pass
    def rtlsdr_set_center_freq(self, dev, f): pass
    def rtlsdr_reset_buffer(self, dev): pass
    def rtlsdr_set_tuner_gain(self, dev, g): pass

    def rtlsdr_cancel_async(self, dev):
        self.stop.set()

    def noise_on(self, n):
        on = np.zeros(len(n), bool)
        for at, state in self.switches:
            on[n >= at] = state
        return on

    def rtlsdr_read_async(self, k, callback, ctx, count, length):
        i = 0
        while not self.stop.is_set():
            n = self.start[k] + i + np.arange(CHUNK)                  # moments, counted from the first channel's start
            # the same moment gets the same source and signal on every channel
            j = (n[0] // CHUNK) % POOL
            src, sig, own = self.pool[j, 5], self.pool[j, 6], self.pool[j, k]
            if n[0] % CHUNK:                    # this channel's chunks straddle the shared ones
                nxt = (j + 1) % POOL
                cut = n[0] % CHUNK
                src = np.concatenate([src[cut:], self.pool[nxt, 5, :cut]])
                sig = np.concatenate([sig[cut:], self.pool[nxt, 6, :cut]])
            x = np.where(self.noise_on(n), 0.3 * src, 0.12 * self.a[k] * sig + 0.04 * own)
            x = x * self.gain[k] * np.exp(1j * (self.phase[k] + self.rate[k] * n))
            raw = np.empty(2 * CHUNK, np.float64)
            raw[0::2], raw[1::2] = x.real, x.imag
            data = np.clip(np.round(raw * 128 + 127.4), 0, 255).astype(np.uint8)
            callback(data.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), len(data), None)
            i += CHUNK
            self.made[k] = n[-1] + 1
            ahead = i / ARRAY_FS - (time.monotonic() - self.t0)      # keep to real time
            if ahead > 0:
                time.sleep(ahead)
        return 0


def fake_array(towards, **kw):
    a = KrakenArray.__new__(KrakenArray)
    a.lib, a.devs, a.gains = FakeKraken(towards, **kw), [0, 1, 2, 3, 4], [0, 297, 402, 496]
    a.cal = a.coherence = a.rate = None
    a.recal = a.regain = False
    a.gain = 40.2
    a.lib.t0 = time.monotonic()
    return a


class Bearings(unittest.TestCase):
    def test_plane_waves(self):
        rng = np.random.default_rng(1)
        for shape, size, directions in (("circle", 0.1, (0, 70, 200, 315)), ("line", 0.11, (300, 0, 30, 80))):
            pos = positions(shape, size)
            st = steering(pos, FREQ)
            for true in directions:
                a = steering(pos, FREQ, [true])[0]
                n = 50_000
                s = np.exp(2j * np.pi * (150_000 * np.arange(n) / FS + 0.3 * np.sin(np.arange(n) / 50)))
                x = (a[:, None] * s * 0.05 + 0.02 * (rng.standard_normal((5, n)) + 1j * rng.standard_normal((5, n))))
                r, snr = covariance(x.astype(np.complex64), np.ones((5, NFFT), np.complex64), FS, 150_000, 250_000)
                found = bearing(r, st, shape)[0]
                self.assertLess(abs((found - true + 180) % 360 - 180), 1, (shape, true))

    def test_noise_has_no_quality(self):
        rng = np.random.default_rng(3)
        x = (rng.standard_normal((5, 20_000)) + 1j * rng.standard_normal((5, 20_000))).astype(np.complex64)
        r, _ = covariance(x, np.ones((5, NFFT), np.complex64), FS, 207_500, 250_000)
        self.assertLess(bearing(r, steering(positions("circle", 0.1), FREQ))[1], 2.0)

    def test_combine(self):
        got = combine([56, 328, 328, 330, 328, 320, 322, 322, 327, 324, 326, 324, 326])
        self.assertAlmostEqual(got["bearing"], 325.4, delta=0.5)
        self.assertEqual((got["count"], got["left_out"]), (12, 1))
        self.assertEqual(combine([359, 1, 3, 357])["bearing"], 0)
        self.assertIn("reason", combine([1, 2]))
        self.assertIn("reason", combine([0, 90, 180, 270, 45, 135]))

    def test_spacing(self):
        self.assertIsNone(ambiguous("circle", 0.1, FREQ))
        self.assertIn("ambiguous", ambiguous("circle", 0.2, FREQ))
        self.assertIn("ambiguous", ambiguous("line", 0.2, FREQ))


class Array(unittest.TestCase):
    def test_calibrated_bearing(self):
        """Lined up, phases and drift measured on the noise source: then the right bearing, held over time."""
        for towards in (40, 250):
            a = fake_array(towards)
            st = steering(positions("circle", 0.1), FREQ)
            found = []
            try:
                for block in a.blocks(FREQ, ARRAY_FS, hop_s=0.25):
                    if block is None:
                        continue
                    r, snr = covariance(block, a.cal, ARRAY_FS, 0, 150_000, a.rate, a.position - a.middle)
                    found.append(bearing(r, st)[0])
                    if len(found) == 12:
                        break
            finally:
                a.lib.stop.set()
            self.assertGreater(a.coherence[1:].min(), 0.9)
            np.testing.assert_allclose(a.rate, a.lib.rate, atol=2 * np.pi * 0.01 / ARRAY_FS)
            off = [abs((f - towards + 180) % 360 - 180) for f in found]
            self.assertLess(max(off), 3, found)


if __name__ == "__main__":
    unittest.main()
