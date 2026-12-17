import contextlib
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np
from lora_dsp import scan
from monitor import BANDS, Store, process, read_file
from synth import frame, noise, place

FS = 2_000_000
ALL = sorted({p for b in BANDS.values() for p in b["presets"]})


class Dsp(unittest.TestCase):
    def test_each_preset_identified(self):
        rng = np.random.default_rng(1)
        for sf, bw in ALL:
            for sync in (0x2B, 0x34, 0x12):
                with self.subTest(sf=sf, bw=bw, sync=hex(sync)):
                    f = frame(sf, bw, FS, sync, rng=rng)
                    x = noise(len(f) + 400_000, rng)
                    off, start = rng.uniform(-6e5, 6e5), int(rng.integers(50_000, 300_000))
                    place(x, f, start, off, 5, bw, FS)
                    d = scan(x, ALL, FS)
                    self.assertEqual([(i.sf, i.bw, i.sync) for i in d], [(sf, bw, sync)])
                    self.assertLess(abs(d[0].offset_hz - off), bw * 0.02)
                    self.assertAlmostEqual(d[0].snr_db, 5, delta=2)

    def test_below_noise(self):
        rng = np.random.default_rng(2)
        hits = 0
        for _ in range(10):
            f = frame(11, 250_000, FS, 0x2B, preamble=16, rng=rng)
            x = noise(len(f) + 200_000, rng)
            place(x, f, int(rng.integers(0, 190_000)), 1e5, -13, 250_000, FS)
            d = scan(x, [(11, 250_000)], FS)
            hits += any(i.sync == 0x2B for i in d)
        self.assertGreaterEqual(hits, 9)

    def test_simultaneous_channels(self):
        rng = np.random.default_rng(3)
        x = noise(2_000_000, rng)
        for k, sf in enumerate((7, 9, 10)):
            place(x, frame(sf, 125_000, FS, 0x34, rng=rng), 100_000 + 5000 * k,
                  -4e5 + 4e5 * k, 3, 125_000, FS)
        d = scan(x, ALL, FS)
        self.assertEqual(sorted((i.sf, i.sync) for i in d), [(7, 0x34), (9, 0x34), (10, 0x34)])

    def test_no_false_alarms(self):
        rng = np.random.default_rng(4)
        for _ in range(5):
            x = noise(4_000_000, rng)
            t = np.arange(len(x)) / FS
            x += 0.5 * np.exp(2j * np.pi * 2e5 * t)                       # carrier
            x += 0.5 * np.exp(2j * np.pi * (-3e5 * t) + 1j * np.cumsum(    # FSK
                np.repeat(rng.choice([-1, 1], len(x) // 40), 40)) * 2 * np.pi * 25e3 / FS)
            self.assertEqual(scan(x, ALL, FS), [])

    def test_keeps_up_when_busy(self):
        """Every second of signal holds several packets, most of them weak."""
        rng = np.random.default_rng(6)
        fs = BANDS["lorawan"]["rate"]
        x = noise(8 * fs, rng)
        sent = 0
        for i in range(14):
            sf = 7 + i % 4
            place(x, frame(sf, 125_000, fs, 0x34, rng=rng), int((0.2 + 0.5 * i) * fs),
                  -7e5 + 2e5 * (i % 8), -2, 125_000, fs)
            sent += 1
        blocks = [x[i : i + 2 * fs] for i in range(0, len(x), 2 * fs)]
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
            store = Store(Path(tmp), 100)
            t = time.time()
            with contextlib.redirect_stdout(None):
                self.assertEqual(process(blocks, "lorawan", store, pool, 0), sent)
            self.assertLess(time.time() - t, 8 * 0.7)
            rows = store.db.execute("SELECT sf, airtime_ms FROM detections").fetchall()
            store.db.close()
            for sf, air in rows:                         # 32.25 symbols
                self.assertLess(abs((air or 0) - 32.25 * 2**sf / 125), 12 + 2**sf / 125, (sf, air))

    def test_preamble_across_two_steps_counts_once(self):
        rng, fs = np.random.default_rng(8), BANDS["meshtastic"]["rate"]
        for before in (0.06, 0.096, 0.1, 0.104):
            x = noise(6 * fs, rng)
            place(x, frame(11, 250_000, fs, 0x2B, preamble=16, payload=40, rng=rng), int((2 - before) * fs),
                  0, 10, 250_000, fs)
            with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
                store = Store(Path(tmp), 100)
                with contextlib.redirect_stdout(None):
                    n = process([x[i : i + 2 * fs] for i in range(0, len(x), 2 * fs)], "meshtastic", store, pool, 0)
                store.db.close()
            self.assertEqual(n, 1, before)

    def test_replay_to_database(self):
        rng, FS = np.random.default_rng(5), BANDS["meshtastic"]["rate"]
        starts = [0.5, 1.8, 3.95, 5.2]                 # the second and third span a 2 s step
        x = noise(8 * FS, rng)
        for s in starts:
            place(x, frame(11, 250_000, FS, 0x2B, preamble=16, payload=40, rng=rng),
                  int(s * FS), 0, 5, 250_000, FS)
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
            rec = Path(tmp) / "rec.sc16"
            (x.view(np.float32) * 3000).astype("<i2").tofile(rec)
            store = Store(Path(tmp), 100)
            with rec.open("rb") as fh, contextlib.redirect_stdout(None):
                process(read_file(fh, FS), "meshtastic", store, pool, 0)
            rows = store.db.execute("SELECT time, freq_hz, sync, airtime_ms, clip FROM detections").fetchall()
            store.db.close()
            self.assertEqual(len(rows), len(starts), rows)
            for s, (when, freq, sync, air, clip) in zip(starts, rows):
                t = datetime.fromisoformat(when).timestamp()
                self.assertLess(abs(t - s), 0.02)
                self.assertLess(abs(freq - 906_875_000), 2000)
                self.assertEqual(sync, 0x2B)
                self.assertLess(abs(air - 493), 40)    # 60.25 symbols of 8.192 ms
                self.assertTrue((Path(tmp) / "clips" / f"{clip}.sigmf-data").stat().st_size > 1e6)


if __name__ == "__main__":
    unittest.main()
