import contextlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import synth
from bursts import blind_lora, find_bursts
from survey import Survey, rate_for, steps
from synth import frame, noise, place

FS = 4_000_000


def fsk(n, dev, baud, rng):
    return synth.fsk(n, dev, baud, FS, rng)


class Bursts(unittest.TestCase):
    def test_boxes_match_what_was_sent(self):
        rng = np.random.default_rng(1)
        x = noise(2 * FS, rng)
        place(x, fsk(80_000, 25_000, 50_000, rng), 1_000_000, -900_000, 15, 100_000, FS)     # FSK, 20 ms
        key = np.repeat(rng.choice([0, 1], 60), 2000)                                         # OOK, 30 ms
        key[:2000] = key[-2000:] = 1
        place(x, key.astype(complex), 3_000_000, 500_000, 25, 10_000, FS)
        wide = noise(12_000, rng)                                                             # 3 ms, wide
        place(x, np.convolve(wide, np.ones(4) / 2, "same"), 5_000_000, 0, 10, 1e6, FS)
        place(x, np.ones(len(x)), 0, 1_200_000, 20, 5_000, FS)                                # always on
        got = {round(b.offset_hz / 1e5): b for b in find_bursts(x, FS)}
        self.assertEqual(sorted(got), [-9, 0, 5, 12])
        for k, ms, bw in ((-9, 20, 100e3), (5, 30, 25e3), (0, 3, 1e6)):
            self.assertAlmostEqual((got[k].stop - got[k].start) / FS * 1e3, ms, delta=1.5)
            self.assertTrue(0.4 < got[k].bw / bw < 2.5, (k, got[k].bw))
        self.assertEqual([k for k, b in got.items() if b.continuous], [12])

    def test_noise_is_quiet(self):
        rng = np.random.default_rng(2)
        self.assertLessEqual(sum(len(find_bursts(noise(2 * FS, rng), FS)) for _ in range(5)), 1)

    def test_blind_lora_settings(self):
        rng = np.random.default_rng(3)
        for sf, bw in ((8, 100_000), (7, 400_000), (9, 80_000), (10, 160_000), (7, 31_250),
                       (11, 250_000), (6, 125_000), (12, 500_000)):
            with self.subTest(sf=sf, bw=bw):
                f = frame(sf, bw, FS, 0x12, preamble=10, rng=rng)
                x = noise(len(f) + 1_000_000, rng)
                off = rng.uniform(-1e6, 1e6)
                place(x, f, 400_000, off, 10, bw, FS)
                found = [d for b in find_bursts(x, FS) if (d := blind_lora(x, b, FS))]
                self.assertEqual([(d.sf, d.sync) for d in found], [(sf, 0x12)])
                self.assertLess(abs(found[0].bw / bw - 1), 0.005)
                self.assertLess(abs(found[0].offset_hz - off), 0.03 * bw)

    def test_other_signals_are_not_lora(self):
        rng = np.random.default_rng(4)
        x = noise(2 * FS, rng)
        for i in range(12):
            place(x, fsk(200_000, 20_000 + 5000 * i, 20_000, rng), 100_000 + 600_000 * i,
                  rng.uniform(-1e6, 1e6), 20, 100_000, FS)
        alternating = np.exp(2j * np.pi * np.cumsum(np.tile(np.repeat([1, -1], 200), 1000)) * 25e3 / FS)
        place(x, alternating, 3_000_000, 1_400_000, 20, 100_000, FS)
        self.assertEqual([d for b in find_bursts(x, FS) if (d := blind_lora(x, b, FS))], [])

    def test_capture_end_to_end(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
            s = Survey(Path(tmp), 100, pool)
            for fs, centre, sent in ((4_000_000, 915_000_000, [(11, 250_000, -9, 0x2B), (8, 100_000, 10, 0x12),
                                                               (7, 500_000, 5, 0x34)]),
                                     (6_500_000, 2_440_000_000, [(8, 812_500, 0, 0x12), (10, 203_125, 5, 0x12)])):
                x = noise(2 * fs, rng)
                for i, (sf, bw, snr, sync) in enumerate(sent):
                    place(x, frame(sf, bw, fs, sync, preamble=12, rng=rng), (300 + 500 * i) * fs // 1000,
                          (-1 + i) * 1e6, snr, bw, fs)
                with contextlib.redirect_stdout(None):
                    s.capture(x, centre, fs, 0)
                got = s.db.execute("SELECT sf, bw, sync FROM detections ORDER BY time").fetchall()
                self.assertEqual([(a, round(b, -3), c) for a, b, c in got],
                                 [(a, round(b, -3), c) for a, b, _, c in sent])
                s.db.execute("DELETE FROM detections")
            self.assertEqual(s.db.execute("SELECT count(*) FROM bursts WHERE label IS NULL").fetchone(), (0,))
            s.db.close()

    def test_fast_finds_visible_lora(self):
        rng = np.random.default_rng(6)
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
            s = Survey(Path(tmp), 100, pool, fast=True)
            x = noise(2 * FS, rng)
            sent = [(11, 250_000), (7, 125_000), (9, 125_000), (8, 500_000), (7, 62_500)]
            for i, (sf, bw) in enumerate(sent):
                place(x, frame(sf, bw, FS, 0x2B, rng=rng), (100 + 350 * i) * FS // 1000,
                      (i - 2) * 4e5, 12, bw, FS)
            with contextlib.redirect_stdout(None):
                s.capture(x, 915_000_000, FS, 0)
            self.assertEqual(s.db.execute("SELECT sf, bw FROM detections ORDER BY time").fetchall(), sent)
            s.db.close()

    def test_steps_cover_range(self):
        for low, high in ((902, 928), (433.05, 434.79), (863, 870), (2400, 2483.5)):
            half = rate_for(low) * 0.4 / 1e6
            c = [f / 1e6 for f in steps(low, high)]
            self.assertTrue(c[0] - half <= low and c[-1] + half >= high)
            self.assertTrue(all(b - a < 2 * half for a, b in zip(c, c[1:])))


if __name__ == "__main__":
    unittest.main()
