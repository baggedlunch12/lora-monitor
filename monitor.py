#!/usr/bin/env python3
"""Detect, identify and collect LoRa transmissions with a USRP B205mini or a KrakenSDR (receive only).

  ./monitor.py                       cycle through all US bands
  ./monitor.py --band meshtastic     stay on one band
  ./monitor.py --radio kraken        use a KrakenSDR instead of the B205mini
  ./monitor.py --file x.sc16 --band meshtastic   replay a recording
  ./monitor.py --report              summarise what has been collected
"""
import argparse
import base64
import json
import os
import queue
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.fft import fft
from decode import decode, node
from protocols import read, summary
from lora_dsp import channelize, scan

K = 1000
# longest: seconds of each packet to save (US LoRaWAN uplinks may last 0.4 s)
BANDS = {
    "meshtastic": {"freq": 906_875 * K, "rate": 1000 * K, "longest": 2, "presets": [(11, 250 * K), (10, 250 * K), (9, 250 * K),
                                                    (8, 250 * K), (7, 250 * K), (11, 125 * K)]},
    "lorawan": {"freq": 904_600 * K, "rate": 2000 * K, "longest": 0.5, "presets": [(7, 125 * K), (8, 125 * K), (9, 125 * K),
                                                 (10, 125 * K), (8, 500 * K)]},
    "meshcore": {"freq": 910_525 * K, "rate": 1000 * K, "longest": 2, "presets": [(7, 62_500), (8, 62_500), (10, 250 * K),
                                                  (11, 250 * K)]},
}
LOW, STEP = -150, 0.625    # levels sent to the web page
HOP_S = 2      # seconds of new signal handled per step
TAIL_S = 2     # look-ahead, so a packet can be saved whole
DATA = Path(__file__).resolve().parent / "data"

SCHEMA = """CREATE TABLE IF NOT EXISTS detections(
 id INTEGER PRIMARY KEY, time TEXT, band TEXT, freq_hz INTEGER, sf INTEGER, bw INTEGER,
 snr_db REAL, sync INTEGER, network TEXT, verified INTEGER, airtime_ms REAL, clip TEXT,
 power_dbfs REAL, gain REAL, sender INTEGER, receiver INTEGER, packet INTEGER, hops INTEGER, relay INTEGER,
 payload BLOB, protocol TEXT, kind TEXT, node TEXT, heard TEXT, tier TEXT, contents TEXT)"""
# sender, receiver, packet, relay: Meshtastic's numbers. node: who made the packet in any protocol;
# heard: who transmitted the copy received; contents: protocols.read's dict, as JSON.
ADDED = {"power_dbfs": "REAL", "gain": "REAL", **dict.fromkeys(("sender", "receiver", "packet", "hops", "relay"), "INTEGER"),
         "payload": "BLOB", **dict.fromkeys(("protocol", "kind", "node", "heard", "tier", "contents"), "TEXT")}


def read_file(fh, fs):
    """Blocks from 16-bit IQ, the default format of uhd's rx_samples_to_file."""
    while len(b := fh.read(HOP_S * fs * 4)):
        raw = np.frombuffer(b[: len(b) // 4 * 4], "<i2")
        yield (raw.astype(np.float32) / 32768).view(np.complex64)


def cut(x, d, fs, longest):
    """The packet's channel at twice its bandwidth, from 10 ms before it, and its airtime.

    Also decodes the packet into d.body (its bytes) and d.header (what protocols.read makes of them).
    """
    rate, tenth = d.bw * 2, fs // 10       # whole tenths of a second keep the FFT sizes fast
    start = max(0, d.sample - fs // 100)
    x = x[start : start + int((longest + 0.1) * 10) * tenth]
    if len(x) % tenth:
        x = np.pad(x, (0, tenth - len(x) % tenth))
    y = channelize(fft(x), d.offset_hz, fs, rate)
    first = round((d.sample - start) / fs * rate)
    air = airtime(y[first:], rate, d.noise * rate / fs, 2**d.sf / d.bw)
    d.body = decode(y, d.sf, d.bw, first)
    d.header = read(d.body, d.sync) if d.body else None
    return y[: first + int(((air or longest) + 0.02) * rate)], air


def airtime(y, rate, noise_power, symbol):
    """Seconds until channel power drops back to the noise (None if too weak to tell)."""
    step = int(rate * max(0.004, symbol))
    p = (np.abs(y[: len(y) // step * step]) ** 2).reshape(-1, step).mean(1)
    level = p[: max(1, int(8 * symbol * rate / step))].mean()      # the preamble
    noise_power = min(noise_power, np.percentile(p, 20))            # usually after the packet
    if level < 1.08 * noise_power:
        return None
    quiet = p < (level + noise_power) / 2
    ends = np.nonzero(quiet[:-1] & quiet[1:])[0]
    return float(ends[0] * step / rate) if len(ends) else len(y) / rate


class Store:
    def __init__(self, root, max_mb):
        self.clips = root / "clips"
        self.clips.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "detections.db", timeout=20)
        self.db.execute(SCHEMA)
        have = {row[1] for row in self.db.execute("PRAGMA table_info(detections)")}
        for column in ADDED.keys() - have:                     # databases from older versions
            self.db.execute(f"ALTER TABLE detections ADD COLUMN {column} {ADDED[column]}")
        self.max_bytes = max_mb * 1_000_000
        self.gain = None       # set by whoever opens the radio

    def add(self, when, band, centre, d, y=None, air=None):
        """Log one packet, and keep its recording y if there is one."""
        freq, rate, h = round(centre + d.offset_hz), d.bw * 2, getattr(d, "header", None) or {}
        mesh = h.get("protocol") == "Meshtastic"
        number = lambda k: int(h[k][1:], 16) if mesh and str(h.get(k, "")).startswith("!") else None
        name = f"{when:%Y%m%dT%H%M%S.%f}_{freq}_sf{d.sf}_bw{d.bw}"
        if y is None:
            name = None
        else:
            save_clip(self.clips / name, y, rate, freq, when,
                      f"LoRa SF{d.sf} BW{d.bw} sync={d.sync} {d.network}")
        self.db.execute("INSERT INTO detections(time, band, freq_hz, sf, bw, snr_db, sync, network, verified, "
                        "airtime_ms, clip, power_dbfs, gain, sender, receiver, packet, hops, relay, "
                        "payload, protocol, kind, node, heard, tier, contents) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (when.isoformat(), band, freq, d.sf, d.bw, round(d.snr_db, 1), d.sync,
                         d.network, d.verified, air and round(air * 1000), name,
                         round(d.power_db, 1), self.gain,
                         number("sender"), number("receiver") if h.get("receiver") != "everyone" else 0xFFFFFFFF if mesh else None,
                         h.get("packet"), h.get("hops"), h.get("relay") if mesh else None,
                         getattr(d, "body", None), h.get("protocol"), h.get("kind"), h.get("sender"), h.get("heard"),
                         h.get("tier"), json.dumps(h) if h else None))
        self.db.commit()
        if name:
            prune(self.clips, self.max_bytes)
        sync = f"0x{d.sync:02X}" if d.sync is not None else "-"
        print(f"{when:%H:%M:%S} {freq / 1e6:9.4f} MHz  SF{d.sf:<2} BW{d.bw / 1e3:<5.5g} "
              f"SNR {d.snr_db:5.1f} dB  sync {sync:4}  {d.network}"
              f"{'' if d.verified else '  (unverified)'}"
              + (f"  from {h['sender']}" if h.get("sender") else "")
              + (f"  {summary(h)}" if h else ""), flush=True)


def save_clip(path, y, rate, freq, when, description):
    """Write path.sigmf-data and path.sigmf-meta."""
    np.ascontiguousarray(y).astype(np.complex64).tofile(f"{path}.sigmf-data")
    Path(f"{path}.sigmf-meta").write_text(json.dumps({
        "global": {"core:datatype": "cf32_le", "core:sample_rate": rate, "core:version": "1.0.0",
                   "core:description": description},
        "captures": [{"core:sample_start": 0, "core:frequency": freq,
                      "core:datetime": when.isoformat().replace("+00:00", "Z")}],
        "annotations": []}))


def prune(folder, max_bytes):
    """Delete the oldest clips until the folder fits."""
    files = sorted(folder.glob("*.sigmf-data"))
    size = sum(f.stat().st_size for f in files)
    for f in files:
        if size <= max_bytes:
            break
        size -= f.stat().st_size
        f.unlink()
        f.with_suffix(".sigmf-meta").unlink(missing_ok=True)


def spectrum(x, centre, fs, rows, keep=1.0, bins=512):
    """Print a block's spectrum for the web page: its average, and the peaks in each of `rows` time steps.

    Every sample is used, so short bursts show. Levels are bytes: dB = LOW + STEP * byte,
    where 0 dB is a steady tone at the most the radio can take. keep: share of the width to send.
    """
    window = np.hanning(bins).astype(np.float32)
    window /= window.sum()
    mean, peak = [], []
    for part in np.array_split(x[: len(x) // bins * bins].reshape(-1, bins), rows):
        power = np.abs(fft(part * window, axis=1, overwrite_x=True)) ** 2
        mean.append(power.mean(0))
        peak.append(power.max(0))
    edge = round(bins * (1 - keep) / 2)

    def pack(p):
        db = 10 * np.log10(np.fft.fftshift(p, axes=-1)[..., edge : bins - edge] + 1e-20)
        return base64.b64encode(np.clip((db - LOW) / STEP, 0, 255).astype(np.uint8).tobytes()).decode()
    half = fs / bins * (bins / 2 - edge)
    print("@" + json.dumps({"spectrum": {
        "t": time.time(), "seconds": len(x) / fs, "low_hz": centre - half, "high_hz": centre + half, "rows": rows,
        "average": pack(np.mean(mean, 0)), "peaks": pack(np.array(peak))}}), flush=True)


def shown(blocks, centre, fs):
    for b in blocks:
        if b is not None:
            spectrum(b, centre, fs, 8)
        yield b


def process(blocks, band, store, pool, t0):
    """blocks: HOP-sized complex arrays; None stands for a block that was lost."""
    centre, fs, presets = (BANDS[band][k] for k in ("freq", "rate", "presets"))
    hop, tail = HOP_S * fs, TAIL_S * fs
    buf, done, count, recent = np.empty(0, np.complex64), 0, 0, []

    def step(buf, limit):
        nonlocal count, recent
        found = scan(buf, presets, fs, limit, pool, recent)
        cuts = pool.map(lambda d: cut(buf, d, fs, BANDS[band]["longest"]), found)
        for d, (y, air) in zip(found, cuts):
            when = datetime.fromtimestamp(t0 + (done + d.sample) / fs, timezone.utc)
            store.add(when, band, centre, d, y, air)
            count += 1
        recent = [replace(d, sample=d.sample - limit) for d in (*recent, *found)
                  if d.sample - limit > -5 * fs]
    for b in blocks:
        if b is None:
            if len(buf):
                step(buf, len(buf))
            buf, done = np.empty(0, np.complex64), done + len(buf) + hop
            continue
        buf = np.concatenate([buf, b])
        if len(buf) >= hop + tail:
            step(buf, hop)
            buf, done = buf[hop:], done + hop
    if len(buf):
        step(buf, len(buf))
    return count


RADIOS = ("b205", "kraken", "rtlsdr", "hackrf")
RADIO_NAMES = {"b205": "B205mini", "kraken": "KrakenSDR", "rtlsdr": "RTL-SDR", "hackrf": "HackRF"}
RADIO_HELP = "b205 (default), kraken, rtlsdr or hackrf"


def radio_class(name):
    if name == "kraken":
        from kraken import Kraken
        return Kraken
    if name == "rtlsdr":
        from kraken import RtlSdr
        return RtlSdr
    if name == "hackrf":
        from sdr import HackRF
        return HackRF
    return Radio


def open_radio(name, gain):
    """The B205mini, a KrakenSDR, an RTL-SDR or a HackRF; all are used the same way."""
    return radio_class(name)(gain)


def limits(name):
    """Tuning range in MHz, highest sample rate and highest gain of a radio, without opening it."""
    c = radio_class(name)
    return c.range_mhz, c.max_rate, c.gain_max


class Radio:
    """Receive-only use of a USRP B2xx on its RX2 port."""

    range_mhz, max_rate, gain_max = (70, 6000), 6_500_000, 76

    def __init__(self, gain):
        images = sorted(Path("/usr/share/uhd").glob("*/images"))
        if images and not Path("/usr/share/uhd/images").exists():
            # uhd_images_downloader on Debian saves them where the library does not look
            os.environ.setdefault("UHD_IMAGES_DIR", str(images[-1]))
        import uhd
        self.uhd = uhd
        try:
            self.usrp = uhd.usrp.MultiUSRP("type=b200,master_clock_rate=32e6,"
                                              "recv_frame_size=16360,num_recv_frames=500")
        except RuntimeError as e:
            sys.exit(f"Could not open the USRP ({e}).\nCheck it is in a blue USB 3 port: uhd_find_devices")
        self.usrp.set_rx_antenna("RX2")
        self.set_gain(gain)
        self.rx = None

    def set_gain(self, gain):
        self.usrp.set_rx_gain(gain)
        self.gain = gain
        return gain

    def blocks(self, freq, fs, seconds=None, hop_s=HOP_S):
        """Yield blocks tuned to freq. On overload, lose whole blocks instead of stalling."""
        types, hop = self.uhd.types, round(hop_s * fs)
        self.rx = None             # release the old stream before changing the rate
        clock = 52e6 if fs == 6_500_000 else 32e6     # an even multiple keeps the band's edges flat
        if self.usrp.get_master_clock_rate() != clock:
            self.usrp.set_master_clock_rate(clock)
        self.usrp.set_rx_rate(fs)
        if abs(self.usrp.get_rx_rate() - fs) > 1:
            sys.exit(f"The radio cannot run at {fs} samples/s")
        args = self.uhd.usrp.StreamArgs("fc32", "sc16")
        args.channels = [0]
        self.rx = self.usrp.get_rx_stream(args)
        self.usrp.set_rx_freq(types.TuneRequest(freq))
        time.sleep(0.1)
        q, stop = queue.Queue(4), threading.Event()

        def read():
            meta = types.RXMetadata()
            small = np.empty((1, self.rx.get_max_num_samps()), np.complex64)
            while self.rx.recv(small, meta, 0.0):      # left over from the last band
                pass
            cmd = types.StreamCMD(types.StreamMode.start_cont)
            cmd.stream_now = True
            self.rx.issue_stream_cmd(cmd)
            missed, left = 0, seconds and max(1, round(seconds / hop_s))
            try:
                while not stop.is_set() and left != 0:
                    block, n, ok = np.empty((1, hop), np.complex64), 0, True
                    while n < hop and not stop.is_set():
                        got = self.rx.recv(block[:, n:], meta, 1.0)
                        if meta.error_code == types.RXMetadataErrorCode.timeout:
                            raise RuntimeError("the radio stopped sending samples")
                        if meta.error_code != types.RXMetadataErrorCode.none:
                            ok = False                 # overflow: samples missing here
                        n += got
                    left = left and left - 1
                    if ok and np.abs(block[0, ::50]).max() > 0.9:
                        print("warning: input near clipping, lower --gain", file=sys.stderr)
                    missed += not ok
                    try:
                        while ok and missed:
                            q.put_nowait(None)
                            missed -= 1
                        if ok:
                            q.put_nowait(block[0])
                    except queue.Full:
                        missed += 1
                        ok = False
                    if not ok:
                        print(f"warning: overload, lost {hop_s:g} s", file=sys.stderr)
            except Exception as e:
                q.put(e)
            finally:
                self.rx.issue_stream_cmd(types.StreamCMD(types.StreamMode.stop_cont))
                q.put("end")
        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        try:
            while not isinstance(b := q.get(), str):
                if isinstance(b, Exception):
                    raise b
                yield b
        finally:
            stop.set()
            while thread.is_alive():
                try:
                    q.get(timeout=0.1)
                except queue.Empty:
                    pass


def report(root):
    if not (root / "detections.db").exists():
        sys.exit("Nothing collected yet.")
    db = sqlite3.connect(root / "detections.db", timeout=20)
    print(f"{'network':26}{'MHz':>9}  {'SF/BW':10}{'count':>6}{'best SNR':>10}  last seen (UTC)")
    for net, f, sf, bw, n, snr, last in db.execute(
            "SELECT network, round(freq_hz/1e6,2), sf, bw, count(*), max(snr_db), max(time) "
            "FROM detections GROUP BY 1,2,3,4 ORDER BY 5 DESC"):
        print(f"{net:26}{f:9.2f}  {f'{sf}/{bw / 1e3:g}':10}{n:6}{snr:10.1f}  {last[:19]}")
    nodes = db.execute("SELECT sender, count(DISTINCT packet), max(CASE WHEN hops=0 THEN snr_db END), max(time) "
                       "FROM detections WHERE sender IS NOT NULL GROUP BY 1 ORDER BY 2 DESC").fetchall()
    if nodes:
        print(f"\n{'Meshtastic node':18}{'packets':>8}{'best SNR heard directly':>26}  last seen (UTC)")
    for sender, n, snr, last in nodes:
        print(f"{node(sender):18}{n:8}{'-' if snr is None else format(snr, '.1f'):>26}  {last[:19]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--band", choices=BANDS)
    ap.add_argument("--dwell", type=float, default=60, help="seconds per band when cycling")
    ap.add_argument("--radio", choices=RADIOS, default="b205", help=RADIO_HELP)
    ap.add_argument("--gain", type=float, default=50,
                    help="receive gain in dB (default 50): B205mini 0-76, KrakenSDR and RTL-SDR 0-49.6, HackRF 0-102")
    ap.add_argument("--file", type=Path, help="16-bit IQ at the band's rate (1 MS/s; lorawan 2 MS/s)")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--max-mb", type=int, default=5000, help="space for saved clips")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--spectrum", action="store_true", help=argparse.SUPPRESS)      # for the web page
    a = ap.parse_args()
    if a.report:
        return report(a.data)
    if a.file and not a.band:
        ap.error("--file needs --band")
    store = Store(a.data, a.max_mb)
    try:
        with ThreadPoolExecutor(4) as pool:
            if a.file:
                with a.file.open("rb") as fh:
                    print(process(read_file(fh, BANDS[a.band]["rate"]), a.band, store, pool, time.time()), "detections")
                return
            from sdr import stop_quickly
            stop_quickly()
            radio = open_radio(a.radio, a.gain)
            store.gain = radio.gain
            while True:
                for band in [a.band] if a.band else BANDS:
                    print(f"listening: {band} {BANDS[band]['freq'] / 1e6:.3f} MHz", flush=True)
                    freq, rate = BANDS[band]["freq"], BANDS[band]["rate"]
                    blocks = radio.blocks(freq, rate, None if a.band else a.dwell)
                    process(shown(blocks, freq, rate) if a.spectrum else blocks, band, store, pool, time.time())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
