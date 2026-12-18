import os
import pty
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from df import HOP, Finder, fit_bearing, locate, pattern
from gps import Gps, Track, metres, parse
from synth import frame, noise, place


def nmea(body):
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"${body}*{c:02X}\r\n"


def rmc(lat, lon, when):
    def f(v, w):
        v = abs(v)
        return f"{int(v):0{w}d}{v % 1 * 60:08.5f}"
    return nmea(f"GNRMC,{when:%H%M%S}.00,A,{f(lat, 2)},{'N' if lat > 0 else 'S'},{f(lon, 3)},{'E' if lon > 0 else 'W'},"
                f"2.0,90.0,{when:%d%m%y},,,A")


class Listener(unittest.TestCase):
    def run_signal(self, sf, bw, levels, offset=0.0):
        """Send one packet per level (dBFS); returns found packets and how late each was reported."""
        rng = np.random.default_rng(sf)
        f = Finder(bw, sf)
        fs = f.fs
        symbol = 2**sf / bw
        gap = max(1.3, 40 * symbol)
        x = noise(int((1.2 + gap * len(levels)) * fs), rng) * 1e-3               # noise at -60 dBFS
        osr = 16                                                              # build at a whole multiple, then resample
        base = frame(sf, bw, bw * osr, 0x2B, payload=12, rng=rng)
        n = round(len(base) * fs / (bw * osr))
        pulse = np.interp(np.arange(n) * bw * osr / fs, np.arange(len(base)), base)
        sent = []
        for i, level in enumerate(levels):
            s = int((0.4 + gap * i) * fs)
            x[s : s + n] += 10 ** (level / 20) * pulse * np.exp(2j * np.pi * (f.offset + offset) / fs * np.arange(n))
            sent.append(s / fs)
        hop, got = round(HOP * fs), []
        for a in range(0, len(x) - hop, hop):
            _, packets = f.feed(x[a : a + hop], (a + hop) / fs)
            got += [(d.time, d.power_db, (a + hop) / fs - d.time) for d in packets]
        return sent, got, symbol

    def test_decodes_packets_once_they_end(self):
        from protocols import read
        from synth import encode
        from test_protocols import mesh_packet
        for sf, bw, length in ((11, 250_000, 120), (9, 125_000, 40), (7, 500_000, 200)):
            with self.subTest(sf=sf, bw=bw):
                rng, f = np.random.default_rng(sf), Finder(bw, sf)
                fs, body = f.fs, mesh_packet(1, b"x" * length)
                osr = 16
                base = frame(sf, bw, bw * osr, 0x2B, preamble=16, payload=encode(body, sf, bw), rng=rng)
                n = round(len(base) * fs / (bw * osr))
                pulse = np.interp(np.arange(n) * bw * osr / fs, np.arange(len(base)), base)
                x = noise(int(n + 3 * fs), rng) * 1e-3
                s = int(0.3 * fs)
                x[s : s + n] += 0.05 * pulse * np.exp(2j * np.pi * (f.offset + 0.03 * bw) / fs * np.arange(n))
                hop, done = round(HOP * fs), []
                for a in range(0, len(x) - hop, hop):
                    f.feed(x[a : a + hop], (a + hop) / fs)
                    done += [(d, b, (a + hop) / fs) for d, b in f.finished((a + hop) / fs)]
                self.assertEqual(len(done), 1)
                d, got, when = done[0]
                self.assertEqual(got, body)
                self.assertEqual(read(got, 0x2B)["text"], "x" * length)
                self.assertLess(when - (s + n) / fs, 2 * HOP + 0.01)          # soon after the packet ends

    def test_power_time_and_delay(self):
        levels = [-20, -32, -26, -41]
        for sf, bw in ((7, 125_000), (11, 250_000), (9, 100_000), (8, 500_000), (7, 62_500)):
            with self.subTest(sf=sf, bw=bw):
                sent, got, symbol = self.run_signal(sf, bw, levels, offset=0.05 * bw)
                self.assertEqual(len(got), len(levels), got)
                for t, level, (gt, power, late) in zip(sent, levels, got):
                    self.assertLess(abs(gt - t), 2 * symbol + 0.005)
                    self.assertLess(abs(power - level), 0.6)
                    self.assertLess(late, HOP + 16 * symbol + 0.05)

    def test_keeps_up(self):
        for sf, bw in ((11, 250_000), (12, 62_500), (8, 500_000), (10, 41_667), (None, 500_000)):
            f = Finder(bw, sf)
            x, took = noise(round(HOP * f.fs), np.random.default_rng(0)), []
            for i in range(8):
                t = time.time()
                f.feed(x, i * HOP)
                took.append(time.time() - t)
            print(f"\nSF{sf} {bw / 1e3:g} kHz: {np.median(took[4:]) / HOP:.2f} of real time", end="")
            self.assertLess(np.median(took[4:]), 0.7 * HOP)

    def test_level_without_lora(self):
        rng, f = np.random.default_rng(1), Finder(50_000)
        hop = round(HOP * f.fs)
        x = noise(hop, rng) * 1e-3
        quiet, _ = f.feed(x.copy(), 1)
        x[:100_000] += 0.1 * np.exp(2j * np.pi * f.offset / f.fs * np.arange(100_000))
        loud, _ = f.feed(x, 2)
        self.assertAlmostEqual(loud["peak"], -20, delta=0.5)
        self.assertLess(quiet["peak"], -65)
        x[:10] = 1
        self.assertTrue(f.feed(x, 3)[0]["clipped"])
        self.assertFalse(loud["clipped"])


class Bearings(unittest.TestCase):
    def test_accuracy(self):
        """Eight directions, 2 dB of scatter, on antennas that differ from the assumed one."""
        rng, errors, covered = np.random.default_rng(2), [], 0
        for _ in range(300):
            true, width, depth = rng.uniform(0, 360), rng.uniform(45, 90), rng.uniform(10, 25)
            a = np.arange(0, 360, 45) + rng.uniform(0, 45)
            off = (a - true + 180) % 360 - 180
            s = -70 + np.maximum(-12 * (off / width) ** 2, -depth) + rng.normal(0, 2, 8)
            r = fit_bearing(a, s)
            if "bearing" in r:
                e = abs((r["bearing"] - true + 180) % 360 - 180)
                errors.append(e)
                covered += e <= 2 * r["spread"]
        print(f"\nbearings: median error {np.median(errors):.0f}, 95% within {np.percentile(errors, 95):.0f} degrees; "
              f"{covered / len(errors):.0%} within twice the stated spread; answered {len(errors) / 300:.0%}")
        self.assertGreater(len(errors), 270)
        self.assertLess(np.median(errors), 8)
        self.assertGreater(covered / len(errors), 0.9)

    def test_says_when_it_cannot_tell(self):
        self.assertIn("2 more", fit_bearing([0, 90], [-50, -60])["reason"])
        self.assertIn("other side", fit_bearing([0, 20, 40, 60], [-50, -55, -60, -70])["reason"])
        self.assertIn("as strong", fit_bearing([0, 90, 180, 270], [-50, -51, -50, -52])["reason"])

    def test_north_wraps(self):
        a = np.arange(0, 360, 45)
        for true in (0, 2, 358):
            r = fit_bearing(a, pattern(a - true) - 60)
            self.assertLess(abs((r["bearing"] - true + 180) % 360 - 180), 5)

    def test_locate(self):
        lat, lon = 40.0, -75.0
        east = 111_320 * np.cos(np.radians(lat))

        def seen_from(x, y, err=0.0):                  # target is 300 m east and 400 m north
            return lat + y / 111_320, lon + x / east, np.degrees(np.arctan2(300 - x, 400 - y)) % 360 + err, 5
        for places in (((0, 0), (600, 0)), ((0, 0), (600, 100), (-200, 500))):
            r = locate([seen_from(*p) for p in places])
            self.assertLess(metres(r["lat"], r["lon"], lat + 400 / 111_320, lon + 300 / east), 2)
            self.assertTrue(40 < r["radius_m"] < 250, r)
        self.assertIn("second place", locate([seen_from(0, 0)])["reason"])
        self.assertIn("parallel", locate([seen_from(0, 0), seen_from(3, 4)])["reason"])
        away = list(seen_from(600, 0))
        away[2] += 180
        self.assertIn("reason", locate([seen_from(0, 0), away]))


class Position(unittest.TestCase):
    def test_parse(self):
        got = parse("$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A")
        self.assertAlmostEqual(got["lat"], 48.1173, 4)
        self.assertAlmostEqual(got["lon"], 11.516667, 5)
        self.assertEqual(got["gps_time"], datetime(1994, 3, 23, 12, 35, 19, tzinfo=timezone.utc))
        self.assertIsNone(parse("$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6B"))
        self.assertEqual(parse(nmea("GNRMC,,V,,,,,,,,,,N")), {"fix": False})
        self.assertEqual(parse(nmea("GNGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"))["satellites"], 8)
        for junk in ("", "$GPRMC*00", "\x00\xff", nmea("GNRMC,12,A,x,N,y,E,,,z")):
            self.assertIsNone(parse(junk))

    def test_reads_a_serial_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            ours, theirs = pty.openpty()
            gps = Gps(Path(tmp) / "x.db", os.ttyname(theirs)).start()
            time.sleep(0.5)
            now = datetime.now(timezone.utc)
            os.write(ours, b"garbage\n" + nmea("GNRMC,,V,,,,,,,,,,N").encode())
            time.sleep(0.3)
            self.assertEqual(gps.summary()["status"], "searching for satellites")
            self.assertIsNone(gps.now())
            line = rmc(-33.86, 151.21, now).encode()
            os.write(ours, line[:20])
            time.sleep(0.1)
            os.write(ours, line[20:])
            time.sleep(0.5)
            here = gps.now()
            self.assertLess(metres(*here, -33.86, 151.21), 1)
            self.assertIsNone(gps.summary()["clock_off_s"])
            gps.stopping.set()
            db = sqlite3.connect(Path(tmp) / "x.db")
            self.assertEqual(db.execute("SELECT count(*) FROM track").fetchone(), (1,))
            db.close()
            gps.seen -= 60
            self.assertEqual(gps.summary()["status"], "position lost")
            time.sleep(1.2)
            os.close(ours)
            os.close(theirs)

    def test_track(self):
        t = Track([(100, 1.0, 2.0), (110, 2.0, 4.0), (500, 9.0, 9.0)])
        self.assertEqual(t.at(105), (1.5, 3.0))
        self.assertEqual(t.at(495), (9.0, 9.0))
        self.assertIsNone(t.at(300))
        self.assertIsNone(Track([]).at(0))


if __name__ == "__main__":
    unittest.main()
