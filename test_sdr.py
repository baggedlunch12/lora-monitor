"""The HackRF driver against a stand-in for SoapySDR: rates, thinning, lost samples, gain."""
import sys
import types
import unittest
import numpy as np

OVERFLOW, TIMEOUT = -4, -1


class FakeDevice:
    def __init__(self, tone_hz=300e3, overflow_at=None, chunk=40_000):
        self.tone, self.overflow_at, self.chunk = tone_hz, overflow_at, chunk
        self.gains, self.rate, self.freq, self.reads, self.sent = {}, None, None, 0, 0

    def setGainMode(self, *a):
        pass

    def setGain(self, _dir, _ch, *a):
        self.gains[a[0] if len(a) == 2 else ""] = a[-1]

    def setSampleRate(self, _d, _c, rate):
        self.rate = rate

    def setFrequency(self, _d, _c, freq):
        self.freq = freq

    def setupStream(self, *a):
        return "stream"

    def activateStream(self, s):
        pass

    def deactivateStream(self, s):
        pass

    def closeStream(self, s):
        pass

    def readStream(self, _s, bufs, n, timeoutUs=0):
        self.reads += 1
        if self.reads == self.overflow_at:
            return types.SimpleNamespace(ret=OVERFLOW)
        n = min(n, self.chunk)
        t = (self.sent + np.arange(n)) / self.rate
        bufs[0][:n] = 0.5 * np.exp(2j * np.pi * self.tone * t)
        self.sent += n
        return types.SimpleNamespace(ret=n)


def fake_soapy(device):
    m = types.ModuleType("SoapySDR")
    m.SOAPY_SDR_RX, m.SOAPY_SDR_CF32 = 1, "CF32"
    m.SOAPY_SDR_OVERFLOW, m.SOAPY_SDR_TIMEOUT = OVERFLOW, TIMEOUT
    m.Device = lambda args: device
    m.Device.enumerate = lambda args: [{"driver": "hackrf"}]
    return m


class HackRFTest(unittest.TestCase):
    def open(self, **kw):
        self.dev = FakeDevice(**kw)
        sys.modules["SoapySDR"] = fake_soapy(self.dev)
        from sdr import HackRF
        return HackRF(40)

    def tearDown(self):
        sys.modules.pop("SoapySDR", None)

    def test_slow_rates_are_thinned_from_a_faster_one(self):
        radio = self.open()
        blocks = list(radio.blocks(906_875_000, 1_000_000, seconds=3, hop_s=0.5))
        self.assertEqual(self.dev.rate, 4_000_000)         # HackRF runs at 4 MS/s for 1 MS/s
        self.assertEqual(self.dev.freq, 906_875_000)
        self.assertEqual(len(blocks), 6)
        self.assertTrue(all(len(b) == 500_000 and b.dtype == np.complex64 for b in blocks))
        b = blocks[-1]
        peak = np.argmax(np.abs(np.fft.fft(b))) / len(b) * 1_000_000
        self.assertAlmostEqual(peak, 300e3, delta=10)       # the tone is where it was
        self.assertAlmostEqual(float(np.abs(b).mean()), 0.5, delta=0.01)

    def test_fast_rates_are_passed_through(self):
        radio = self.open()
        blocks = list(radio.blocks(915e6, 6_500_000, seconds=1, hop_s=0.5))
        self.assertEqual(self.dev.rate, 6_500_000)
        self.assertEqual([len(b) for b in blocks], [3_250_000] * 2)

    def test_lost_samples_lose_a_block(self):
        radio = self.open(overflow_at=60)                  # after the tuner settles, in the second block
        blocks = list(radio.blocks(915e6, 2_000_000, seconds=2, hop_s=0.5))
        self.assertEqual(len(blocks), 4)
        self.assertEqual(sum(b is None for b in blocks), 1)

    def test_gain_goes_to_the_lna_first_and_never_the_amp(self):
        radio = self.open()
        self.assertEqual(self.dev.gains, {"AMP": 0, "LNA": 16, "VGA": 24})
        self.assertEqual(radio.gain, 40)
        self.assertEqual(radio.set_gain(102), 102)
        self.assertEqual(self.dev.gains, {"AMP": 0, "LNA": 40, "VGA": 62})
        self.assertEqual(radio.set_gain(500), 102)          # clamped
        self.assertEqual(radio.set_gain(0), 0)

    def test_every_radio_has_limits(self):
        from monitor import RADIOS, limits
        for r in RADIOS:
            (low, high), rate, gain = limits(r)
            self.assertLess(low, 915)
            self.assertGreater(high, 928)
            self.assertGreaterEqual(rate, 2_000_000)


if __name__ == "__main__":
    unittest.main()
