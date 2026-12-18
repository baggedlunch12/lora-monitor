#!/usr/bin/env python3
"""Sweep wide ranges with a USRP B205mini or a KrakenSDR; record every burst and recognise any LoRa.

  ./survey.py                        sweep 902-928 MHz over and over
  ./survey.py --range 433 --range 868 --fast
  ./survey.py --range 420-450        any range in MHz (needs a suitable antenna)
  ./survey.py --radio kraken         KrakenSDR: 24-1766 MHz, 2 MHz at a time
  ./survey.py --file x.sc16 --freq 915 --rate 4    replay 16-bit IQ (MHz, MS/s)
  ./survey.py --report
"""
import argparse
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.fft import fft
from bursts import USABLE, blind_lora, find_bursts
from lora_dsp import channelize, scan
from monitor import DATA, HOP_S, RADIO_HELP, RADIO_NAMES, RADIOS, Store, limits, open_radio, cut, prune, read_file, save_clip, spectrum

RANGES = {"915": (902.0, 928.0), "433": (433.05, 434.79), "868": (863.0, 870.0),
          "2.4g": (2400.0, 2483.5)}
CLIP_S = 0.25          # longest recording of a burst that is not LoRa
PER_CAPTURE = 20       # recordings per capture; busy bands would fill the card otherwise
PER_KIND = 20          # recordings per run of bursts alike in frequency and width

SCHEMA = """CREATE TABLE IF NOT EXISTS bursts(
 id INTEGER PRIMARY KEY, time TEXT, freq_hz INTEGER, bw_hz INTEGER, duration_ms REAL,
 snr_db REAL, continuous INTEGER, label TEXT, clip TEXT)"""


def rate_for(mhz, max_rate=6_500_000):
    """Sample rates that are whole multiples of the LoRa bandwidths used there."""
    if max_rate < 4_000_000:
        return 2_000_000           # KrakenSDR
    return 6_500_000 if mhz > 2000 else 4_000_000


def presets(fs):
    bws = (203_125, 406_250, 812_500, 1_625_000) if fs % 203_125 == 0 else (62_500, 125_000, 250_000, 500_000)
    return [(sf, bw) for bw in bws for sf in range(7, 13) if fs % bw == 0 and fs / bw >= 4]


def steps(low, high, max_rate=6_500_000):
    """Centre frequencies in Hz covering low..high MHz, overlapping so edges are not missed."""
    fs = rate_for(low, max_rate)
    usable, step = fs * USABLE / 1e6, fs * 0.7 / 1e6
    count = max(1, int(np.ceil((high - low - usable) / step)) + 1)
    first = (low + high) / 2 - step * (count - 1) / 2
    return [round((first + i * step) * 1e6) for i in range(count)]


class Survey:
    def __init__(self, root, max_mb, pool, fast=False):
        self.store, self.pool, self.fast = Store(root, max_mb), pool, fast
        self.db = self.store.db
        self.db.execute(SCHEMA)
        self.clips, self.max_bytes = root / "bursts", max_mb * 1_000_000
        self.clips.mkdir(exist_ok=True)
        self.kinds = {}

    def capture(self, x, centre, fs, t0):
        """Process one capture; returns (bursts, LoRa packets)."""
        def when(sample):
            return datetime.fromtimestamp(t0 + sample / fs, timezone.utc)

        def overlaps(b, d):
            end = d.sample + 20 * 2**d.sf * fs / d.bw
            return (b.start < end and b.stop > d.sample
                    and abs(b.offset_hz - d.offset_hz) < (b.bw + d.bw) / 2)
        found = find_bursts(x, fs)
        lora = [d for d in ([] if self.fast else scan(x, presets(fs), fs, pool=self.pool))
                if abs(d.offset_hz) < fs * USABLE / 2]
        rest = [b for b in found if not any(overlaps(b, d) for d in lora)]
        rest.sort(key=lambda b: -b.snr_db)
        for d in self.pool.map(lambda b: blind_lora(x, b, fs), rest[:60]):
            if d and not any(abs(d.sample - k.sample) < 12 * 2**d.sf * fs / d.bw and
                             abs(d.offset_hz - k.offset_hz) < (d.bw + k.bw) / 2 for k in lora):
                lora.append(d)
        for d in lora:
            self.store.add(when(d.sample), "survey", centre, d, *cut(x, d, fs, 2))
        saved = 0
        for b in sorted(found, key=lambda b: -b.snr_db):
            label = "lora" if any(overlaps(b, d) for d in lora) else None
            freq = round(centre + b.offset_hz)
            kind = (label, round(freq / 50_000), round(np.log2(b.bw)))
            name = None
            # LoRa packets are already saved in full by the store.
            if not label and saved < PER_CAPTURE and self.kinds.get(kind, 0) < PER_KIND:
                name = f"{when(b.start):%Y%m%dT%H%M%S.%f}_{freq}_bw{round(b.bw)}"
                self.save(x, b, fs, freq, when(b.start), name)
                self.kinds[kind] = self.kinds.get(kind, 0) + 1
                saved += 1
            self.db.execute("INSERT INTO bursts VALUES(NULL,?,?,?,?,?,?,?,?)",
                            (when(b.start).isoformat(), freq, round(b.bw),
                             round((b.stop - b.start) / fs * 1000, 2), round(b.snr_db, 1),
                             b.continuous, label, name))
        self.db.commit()
        prune(self.clips, self.max_bytes)
        return found, lora

    def save(self, x, b, fs, freq, when, name):
        """Keep the burst at about twice its width, with 2 ms of surroundings."""
        unit = fs // 1000
        start = max(0, b.start - 2 * unit)
        n = min(b.stop - start + 2 * unit, int(CLIP_S * fs), len(x) - start) // unit * unit
        rate = min(fs, max(25_000, int(np.ceil(b.bw * 2 / 1000)) * 1000))
        y = channelize(fft(x[start : start + n]), b.offset_hz, fs, rate)
        save_clip(self.clips / name, y, rate, freq, when, f"burst, {round(b.bw)} Hz wide")


def report(root):
    if not (root / "detections.db").exists():
        sys.exit("Nothing collected yet.")
    db = sqlite3.connect(root / "detections.db")
    db.execute(SCHEMA)
    print("LoRa packets found by the survey")
    for row in db.execute("SELECT round(freq_hz/1e6,2), sf, round(bw/1e3,1), network, count(*), max(snr_db) FROM "
                          "detections WHERE band='survey' GROUP BY 1,2,3,4 ORDER BY 5 DESC LIMIT 30"):
        print("  {:9.2f} MHz  SF{:<2} BW{:<7g} {:26} x{:<5} best SNR {:.1f}".format(*row))
    print("Other bursts, by 100 kHz channel")
    for row in db.execute("SELECT round(freq_hz/1e5)/10, count(*), avg(bw_hz)/1e3, avg(duration_ms), "
                          "max(snr_db), sum(continuous) FROM bursts WHERE label IS NOT 'lora' "
                          "GROUP BY 1 ORDER BY 2 DESC LIMIT 30"):
        print("  {:9.1f} MHz  x{:<5} {:7.0f} kHz wide {:8.1f} ms  max SNR {:5.1f}  always-on {}".format(*row))


def parse_range(text, radio="b205"):
    if text.lower() in RANGES:
        low, high = RANGES[text.lower()]
    else:
        try:
            low, high = map(float, text.split("-"))
        except ValueError:
            raise argparse.ArgumentTypeError(f"use {', '.join(RANGES)} or LOW-HIGH in MHz") from None
    (bottom, top), _, _ = limits(radio)
    if not bottom <= low < high <= top:
        raise argparse.ArgumentTypeError(f"the {RADIO_NAMES[radio]} covers {bottom}-{top} MHz")
    return low, high


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--range", action="append", help="repeat for several")
    ap.add_argument("--radio", choices=RADIOS, default="b205", help=RADIO_HELP)
    ap.add_argument("--sweeps", type=int, default=0, help="stop after this many (default: never)")
    ap.add_argument("--fast", action="store_true", help="sweep quicker, but miss LoRa below the noise")
    ap.add_argument("--gain", type=float, default=50, help="receive gain, 0-76 dB (KrakenSDR 0-49.6; default 50)")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--freq", type=float, help="centre of --file in MHz")
    ap.add_argument("--rate", type=float, default=4, help="rate of --file in MS/s (4, or 6.5)")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--max-mb", type=int, default=5000, help="space for each of clips/ and bursts/")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--spectrum", action="store_true", help=argparse.SUPPRESS)      # for the web page
    a = ap.parse_args()
    if a.report:
        return report(a.data)
    try:
        ranges = [parse_range(r, a.radio) for r in a.range or ["915"]]
    except argparse.ArgumentTypeError as e:
        ap.error(str(e))
    if a.file and not a.freq:
        ap.error("--file needs --freq")
    try:
        with ThreadPoolExecutor(4) as pool:
            survey = Survey(a.data, a.max_mb, pool, a.fast)
            if a.file:
                fs, t0 = round(a.rate * 1e6), a.file.stat().st_mtime
                with a.file.open("rb") as fh:
                    for i, x in enumerate(read_file(fh, fs)):
                        found, lora = survey.capture(x, round(a.freq * 1e6), fs, t0 + i * HOP_S)
                        print(f"{i * HOP_S:4} s: {len(found)} bursts, {len(lora)} LoRa", flush=True)
                return
            from sdr import stop_quickly
            stop_quickly()
            radio, done = open_radio(a.radio, a.gain), 0
            survey.store.gain = radio.gain
            while not a.sweeps or done < a.sweeps:
                for low, high in ranges:
                    for centre in steps(low, high, radio.max_rate):
                        t0, fs = time.time(), rate_for(low, radio.max_rate)
                        for x in radio.blocks(centre, fs, HOP_S):
                            if x is not None:
                                if a.spectrum:
                                    spectrum(x, centre, fs, 1, USABLE)
                                found, lora = survey.capture(x, centre, fs, t0)
                                print(f"{centre / 1e6:9.3f} MHz: {len(found)} bursts, {len(lora)} LoRa",
                                      flush=True)
                done += 1
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
