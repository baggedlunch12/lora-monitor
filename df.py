#!/usr/bin/env python3
"""Follow one signal with little delay, for direction finding. Normally started by the web page.

  ./df.py --freq 906.875 --bw 250 --sf 11     LoRa: reports each packet's strength
  ./df.py --freq 433.92 --bw 50               anything else: strength only
  ./df.py --radio kraken --freq 906.875 --bw 250 --sf 11 --array circle --size 0.1
                                              KrakenSDR: also a bearing for each packet

Prints one line of JSON (after @) per half second. Strength is in dB with the receiver gain
taken off, so it can be compared across gain settings, but it is not calibrated to dBm.

With a KrakenSDR's five antennas (--array), each LoRa packet also gets a bearing, in degrees
clockwise from the array's heading (see doa.py); other signals get one each half second
while they are on. A bearing with quality under 2 dB is left out: too weak to trust.
"""
import argparse
import json
import math
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.fft import fft
from decode import decode
from lora_dsp import channelize, detect, identify
from monitor import DATA, RADIO_HELP, RADIOS, Store, limits, open_radio
from protocols import read, summary

HOP = 0.5
MAX_KHZ = 500         # as wide as a Pi 4 can follow without falling behind
MIN_QUALITY = 2.0     # dB; pure noise reaches about 1.5
LONGEST_S = 4.0       # a packet is decoded once it has ended; this long at most (255 bytes at SF11, 250 kHz: 3.1 s)


def plan(bw):
    """Sample rate, and how far off-centre to put the signal, away from the radio's own carrier."""
    fs = 1_000_000 if bw <= 250_000 else 2_000_000
    return fs, round(0.75 * bw + 20_000)


class Finder:
    """Cuts one channel out of the incoming samples, a block at a time, and watches it."""
    BEFORE, AFTER = 0.008, 0.002                       # seconds of overlap that hide the filter's edges
    SLICE = 0.05                                       # short enough to stay in the Pi's cache

    def __init__(self, bw, sf=None):
        self.bw, self.sf = bw, sf
        self.fs, self.offset = plan(bw)
        self.symbol = 2**sf / bw if sf else 0
        # A round rate keeps block lengths whole; LoRa then gets exactly 4x its bandwidth.
        self.rate = min(self.fs, math.ceil((4 * bw if sf else bw) / 10_000) * 10_000)
        self.keep = math.ceil((HOP + 40 * self.symbol) * self.rate)
        self.pool = ThreadPoolExecutor(4)
        self.packets = []
        self.longest = min(LONGEST_S, 400 * self.symbol)
        self.clear()

    def clear(self):
        self.tail = np.zeros(round((self.BEFORE + self.AFTER) * self.fs), np.complex64)
        self.buf, self.count = np.empty(0, np.complex64), 0
        # The channel, kept for decoding a packet once it ends: (time of the first sample, samples).
        self.history = deque()
        self.pending = []                # packets found but not yet over

    def remember(self, new, end):
        self.history.append((end - len(new) / self.rate, new))
        while self.history and self.history[0][0] < end - self.longest - 2 * HOP:
            self.history.popleft()

    def finished(self, now):
        """Packets that have ended since the last call, decoded: [(d, bytes or None)]."""
        done, still = [], []
        for d in self.pending:
            info, body = {}, None
            if now >= getattr(d, "ready", d.time + 30 * self.symbol):
                body = self.decode(d, info)
                if info.get("symbols"):     # the header says how long it is: try again once it should be over
                    d.ready = d.time + (24 + info["symbols"]) * self.symbol
            if body or (info and not info.get("short")) or now > d.time + self.longest:
                done.append((d, body))      # read, or failed for good, or never ended
            else:
                still.append(d)
        self.pending = still
        return done

    def decode(self, d, info=None):
        """The packet's bytes, from the channel's history, or None if it is not over or fails its checksum."""
        if not self.history:
            return None
        start = d.time - 0.01
        parts = [(t, y) for t, y in self.history if t + len(y) / self.rate > start]
        if not parts:
            return None
        t0, y = parts[0][0], np.concatenate([y for _, y in parts])
        y = y[max(0, round((start - t0) * self.rate)) :]
        if len(y) % 2:
            y = y[:-1]
        # Centred on the packet, at twice its bandwidth: one FFT over the packet, once or twice per packet.
        z = channelize(fft(y), d.offset_hz, self.rate, 2 * self.bw)
        return decode(z, self.sf, self.bw, round(0.01 * 2 * self.bw), info)

    def cut(self, block):
        """Returns the channel's new samples, and its power in steps of SLICE/2."""
        x = np.concatenate([self.tail, block])
        hop = round(self.SLICE * self.fs)
        n = hop + len(self.tail)
        bin_ = round(self.offset / self.fs * n)
        first, size = round(self.BEFORE * self.rate), round(self.SLICE * self.rate)

        def one(a):
            spectrum = fft(x[a : a + n])
            narrow = np.abs(channelize(spectrum, bin_ * self.fs / n, self.fs, self.bw)) ** 2
            skip = round(len(narrow) * self.BEFORE / (n / self.fs))
            halves = np.array_split(narrow[skip : skip + round(self.SLICE * self.bw)], 2)
            power = [h.mean() for h in halves]
            if not self.sf:
                return np.empty(0), np.empty(0), power              # only the strength is wanted
            y = channelize(spectrum, bin_ * self.fs / n, self.fs, self.rate)
            turn = np.complex64(np.exp(-2j * np.pi * (bin_ * (self.count + a) % n) / n))      # keeps phase across slices
            return y[first : first + size] * turn, None, power
        parts = list(self.pool.map(one, range(0, len(block), hop)))
        self.count += len(block)
        self.tail = x[-len(self.tail) :]
        return (np.concatenate([y for y, _, _ in parts]).astype(np.complex64),
                np.array([p for _, _, both in parts for p in both]) + 1e-15)

    def feed(self, block, now):
        """block: the newest samples, ending at time now. Returns (event, new packets)."""
        new, p = self.cut(block)
        self.buf = np.concatenate([self.buf, new])[-self.keep :]
        if self.sf and self.rate == 4 * self.bw:      # odd widths (41.67 kHz) are not decoded
            self.remember(new, now - self.AFTER)
        event = {"t": now, "level": round(float(10 * np.log10(p.mean())), 1),
                 "peak": round(float(10 * np.log10(p.max())), 1),
                 "clipped": bool(np.abs(block.view(np.float32)).max() > 0.95)}
        return event, self.search(now - self.AFTER) if self.sf else []

    def search(self, end):
        n, z, rate = len(self.buf), self.buf, 4 * self.bw
        start = end - n / self.rate
        if rate != self.rate:
            z = channelize(fft(z), 0, self.rate, rate).astype(np.complex64)
        new = []
        for d in detect(z, self.sf, self.bw, rate):
            d = identify(z, d, rate)
            t = start + d.sample / len(z) * n / self.rate
            if not d.verified or abs(d.offset_hz) > 0.4 * self.bw:
                continue
            if any(abs(t - old) < 20 * self.symbol for old in self.packets):
                continue
            self.packets = [*self.packets[-50:], t]
            d.time = t
            new.append(d)
            self.pending.append(d)
        return new


class Looker:
    """Bearings from the KrakenSDR's five channels, for the signal the Finder follows.

    Positions count samples as kraken.KrakenArray does.
    """
    LATEST_S = 0.1           # of each block, for the live picture: enough, and quick

    def __init__(self, shape, size, freq_hz, finder):
        from doa import positions, steering
        self.shape, self.finder, self.fs = shape, finder, finder.fs
        self.steer = steering(positions(shape, size), freq_hz)
        self.keep = round((HOP + 45 * finder.symbol + 0.05) * self.fs)
        self.clear()

    def clear(self):
        self.blocks = deque()            # (position, samples): copied together only when needed

    def add(self, block, position):
        self.blocks.append((position, block))
        while self.blocks and self.end - (self.blocks[0][0] + self.blocks[0][1].shape[1]) > self.keep:
            self.blocks.popleft()

    @property
    def end(self):
        position, block = self.blocks[-1]
        return position + block.shape[1]

    def span(self, start, stop):
        parts = [b[:, max(0, start - p) : max(0, stop - p)] for p, b in self.blocks if p < stop and p + b.shape[1] > start]
        first = max(start, self.blocks[0][0]) if self.blocks else start
        return (np.concatenate(parts, axis=1) if parts else np.zeros((5, 0), np.complex64)), first

    def look(self, radio, start, stop, offset_hz):
        from doa import bearing, covariance
        x, first = self.span(start, stop)
        if x.shape[1] < 4096:
            return None
        r, snr = covariance(x, radio.cal, self.fs, offset_hz, self.finder.bw, radio.rate, first - radio.middle)
        b, quality, picture = bearing(r, self.steer, self.shape)
        return {"bearing": b, "quality": round(quality, 1), "snr": round(snr, 1), "picture": picture}

    def packet(self, radio, d, now):
        """The bearing of a packet the Finder found, from its first 12 symbols. now: the latest block's end."""
        start = self.end - round((now - d.time) * self.fs)
        return self.look(radio, start, start + round(12 * 2**d.sf / d.bw * self.fs), self.finder.offset + d.offset_hz)

    def latest(self, radio):
        return self.look(radio, self.end - round(self.LATEST_S * self.fs), self.end, self.finder.offset)


def pattern(angle):
    """Typical small Yagi, in dB: 65 degrees wide, 15 dB front to back."""
    off = (np.asarray(angle) + 180) % 360 - 180
    return np.maximum(-12 * (off / 65.0) ** 2, -15)


def fit_bearing(directions, strengths):
    """Direction of the signal from strengths measured while pointing different ways.

    Returns {"bearing", "spread"} in degrees, or {"reason"} saying what is missing.
    """
    a, s = np.asarray(directions, float), np.asarray(strengths, float)
    distinct = np.unique(np.round(a / 10) % 36)
    if len(distinct) < 4:
        return {"reason": f"Measure {4 - len(distinct)} more direction{'s' if len(distinct) < 3 else ''}."}
    gaps = np.diff(np.append(np.sort(a % 360), np.sort(a % 360)[0] + 360))
    if gaps.max() > 150:
        return {"reason": "Measure on the other side too, so all directions are covered."}
    if s.max() - s.min() < 5:
        return {"reason": "Every direction is about as strong. Move away from reflections or lower the gain."}
    misfit, scale = np.empty(360), np.empty(360)
    for b in range(360):
        g = pattern(a - b)
        dev = g - g.mean()
        k = float(np.clip((dev @ (s - s.mean())) / max(dev @ dev, 1e-9), 0, 1.6))
        misfit[b] = ((s - s.mean() - k * dev) ** 2).sum()
        scale[b] = k
    best = int(misfit.argmin())
    sigma2 = max(misfit[best] / max(1, len(a) - 3), 1.5**2)
    likely = np.nonzero(misfit < misfit[best] + sigma2)[0]
    off = (likely - best + 180) % 360 - 180
    spread = max(5.0, float(off.max() - off.min()) / 2)
    if spread > 40 or scale[best] < 0.25:
        return {"reason": "No clear direction yet. Measure more directions around the strongest one."}
    return {"bearing": float((best + (off.max() + off.min()) / 2) % 360), "spread": round(spread)}


def locate(bearings):
    """Where bearings cross. Each is (lat, lon, bearing, spread). Returns lat/lon/radius_m or a reason."""
    if len(bearings) < 2:
        return {"reason": "Take a bearing from a second place to get a location."}
    lat0, lon0 = np.mean([b[0] for b in bearings]), np.mean([b[1] for b in bearings])
    east = 111_320 * math.cos(math.radians(lat0))
    at = np.array([[(b[1] - lon0) * east, (b[0] - lat0) * 111_320] for b in bearings])
    ang = np.radians([b[2] for b in bearings])
    ahead = np.column_stack([np.sin(ang), np.cos(ang)])
    side = np.column_stack([np.cos(ang), -np.sin(ang)])
    cross = np.abs(ahead[:, None, 0] * ahead[None, :, 1] - ahead[:, None, 1] * ahead[None, :, 0]).max()
    if cross < math.sin(math.radians(20)):
        return {"reason": "The bearings are nearly parallel. Take one from further to the side."}
    spread, weight = np.radians([b[3] for b in bearings]), np.ones(len(bearings))
    for _ in range(20):
        m = (side * weight[:, None] ** 2).T @ side
        p = np.linalg.solve(m, (side * weight[:, None] ** 2).T @ (side * at).sum(1))
        weight = 1 / (spread * np.maximum(np.hypot(*(p - at).T), 10))
    if (((p - at) * ahead).sum(1) < 0).any():
        return {"reason": "The bearings point away from each other. One may be a reflection: delete it or add more."}
    cov = np.linalg.inv((side * weight[:, None] ** 2).T @ side)
    miss = np.sqrt((((side * (p - at)).sum(1) * weight) ** 2).sum() / max(1, len(bearings) - 2))
    radius = 2 * math.sqrt(np.linalg.eigvalsh(cov)[-1]) * max(1, miss if len(bearings) > 2 else 1)
    return {"lat": float(lat0 + p[1] / 111_320), "lon": float(lon0 + p[0] / east), "radius_m": round(radius)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freq", type=float, required=True, help="MHz")
    ap.add_argument("--bw", type=float, required=True, help="kHz")
    ap.add_argument("--sf", type=int, choices=range(5, 13))
    ap.add_argument("--gain", type=float, default=50)
    ap.add_argument("--radio", choices=RADIOS, default="b205", help=RADIO_HELP)
    ap.add_argument("--array", choices=("circle", "line", "none"), default="circle",
                    help="KrakenSDR antennas: circle (default), line, or none to use CH0 alone")
    ap.add_argument("--size", type=float, default=0.1, help="circle radius or line spacing, metres (default 0.1)")
    ap.add_argument("--data", type=Path, default=DATA)
    a = ap.parse_args()
    (low, high), _, _ = limits(a.radio)
    if not 5 <= a.bw <= MAX_KHZ or not low <= a.freq <= high:
        ap.error(f"need 5-{MAX_KHZ} kHz and {low}-{high} MHz")
    array = a.radio == "kraken" and a.array != "none"
    if array:
        from doa import ambiguous
        if why := ambiguous(a.array, a.size, a.freq * 1e6):
            ap.error(why)
    finder, store = Finder(a.bw * 1000, a.sf), Store(a.data, 5000)
    commands = queue.Queue()

    def listen():                                      # the web page changes the gain this way
        for line in sys.stdin:
            try:
                commands.put(min(76.0, max(0.0, float(json.loads(line)["gain"]))))
            except (ValueError, KeyError, TypeError):
                pass
    threading.Thread(target=listen, daemon=True).start()
    if array:
        from kraken import KrakenArray
        radio = KrakenArray(a.gain)
        looker = Looker(a.array, a.size, a.freq * 1e6, finder)
    else:
        from sdr import stop_quickly
        stop_quickly()
        radio, looker = open_radio(a.radio, a.gain), None
    gain, skip = radio.gain, 0
    centre = round(a.freq * 1e6) - finder.offset
    print(f"following {a.freq:g} MHz, {a.bw:g} kHz wide" +
          (f", {a.array} of 5 antennas, {a.size * 100:g} cm" if array else ""), flush=True)
    try:
        for block in radio.blocks(centre, finder.fs, hop_s=HOP):
            now = time.time()
            while not commands.empty():
                gain, skip = radio.set_gain(commands.get()), 2    # blocks on their way have the old gain
                finder.clear()
            if skip or block is None:
                skip = max(0, skip - 1)
                finder.clear()
                if looker:
                    looker.clear()      # calibration changes the phases: do not mix old and new
                continue
            if looker:
                looker.add(block, radio.position)
                block = block[0]
            event, packets = finder.feed(block, now)
            store.gain = gain
            event.update(gain=gain, level=round(event["level"] - gain, 1), peak=round(event["peak"] - gain, 1))
            event["packets"] = [{"t": d.time, "strength": round(d.power_db - gain, 1), "snr": round(d.snr_db, 1),
                                 "freq_hz": round(centre + d.offset_hz + finder.offset), "network": d.network}
                                for d in packets]
            if looker:
                # the beam to draw: the newest packet's, or for other signals the last moment, while it is on
                event["doa"], found = None, []
                event["array"] = {"calibrated": round(radio.calibrated), "alike": round(float(radio.coherence[1:].min()), 2)}
                for p, d in zip(event["packets"], packets):
                    look = looker.packet(radio, d, now)
                    if look and look["quality"] >= MIN_QUALITY:
                        p.update(bearing=look["bearing"], quality=look["quality"])
                        found.append({"t": d.time, "bearing": look["bearing"], "quality": look["quality"]})
                        event["doa"] = {**look, "t": d.time}
                if not finder.sf:
                    seen = looker.latest(radio)
                    if seen and seen["quality"] >= MIN_QUALITY and seen["snr"] >= 3:
                        found.append({"t": now, "bearing": seen["bearing"], "quality": seen["quality"]})
                        event["doa"] = {**seen, "t": now}
                event["bearings"] = found
            # Packets that have ended: what they said, and who sent the copy heard.
            event["decoded"] = []
            for d, body in finder.finished(now):
                d.body, d.header = body, read(body, d.sync) if body else None
                if d.header:
                    event["decoded"].append({"t": d.time, "summary": summary(d.header),
                                             **{k: d.header.get(k) for k in ("protocol", "kind", "tier", "sender", "heard",
                                                                              "hops", "position", "name", "short_name", "text")
                                                if d.header.get(k) is not None}})
                d.offset_hz += finder.offset
                store.add(datetime.fromtimestamp(d.time, timezone.utc), "df", centre, d)
            print("@" + json.dumps(event), flush=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
