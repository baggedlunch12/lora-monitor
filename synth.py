"""Synthetic LoRa frames for testing without a radio."""
import numpy as np
from decode import crc16, whitening
from lora_dsp import upchirp


def encode(body, sf, bw, cr=1):
    """Symbols of a packet carrying these bytes, with an explicit header and a checksum."""
    body = bytes(body)
    crc = crc16(body[:-2]) ^ body[-1] ^ body[-2] << 8
    raw = [*(np.frombuffer(body, np.uint8) ^ whitening(len(body))), crc & 255, crc >> 8]
    data = [int(v) >> s & 15 for v in raw for s in (0, 4)]
    a, b, c = len(body) >> 4, len(body) & 15, cr << 1 | 1
    # each check bit covers these bits of the 12 before it
    check = [sum((a << 8 | b << 4 | c) >> i & 1 for i in bits) & 1
             for bits in ((8, 5, 3, 2, 1, 0), (9, 6, 4, 2, 1, 0), (10, 7, 4, 3, 1), (11, 7, 6, 5, 0), (11, 10, 9, 8))]
    data = [a, b, c, check[4], sum(v << i for i, v in enumerate(check[:4])), *data]
    out, bits, rate = [], sf - 2, 4
    while data:
        part, data = (data[:bits] + [0] * bits)[:bits], data[bits:]
        words = []
        for v in part:
            d = [v >> i & 1 for i in range(4)]
            more = [d[0] ^ d[1] ^ d[2], d[1] ^ d[2] ^ d[3], d[0] ^ d[1] ^ d[3], d[0] ^ d[2] ^ d[3]]
            words.append(d + (more[:rate] if rate > 1 else [sum(d) & 1]))
        for i in range(4 + rate):
            gray = sum(words[(i - j - 1) % bits][i] << (bits - 1 - j) for j in range(bits))
            v = 0
            while gray:
                v, gray = v ^ gray, gray >> 1
            out.append(((v << (sf - bits)) + 1) % 2**sf)
        bits, rate = sf - 2 if 2**sf / bw > 0.016 else sf, cr
    return out


def frame(sf, bw, fs, sync, preamble=8, payload=20, rng=None):
    """payload: how many random symbols, or a list of symbols."""
    rng = rng or np.random.default_rng(0)
    up, chips = upchirp(sf, bw, fs), 2**sf
    osr = int(fs / bw)
    t = np.arange(len(up)) / fs

    def symbol(v):
        f = -bw / 2 + ((v * bw / chips + bw * bw / chips * t) % bw)
        return np.exp(2j * np.pi * np.cumsum(f) / fs)
    vals = [((half ^ 8) - 8) * 8 for half in (sync >> 4, sync & 15)]     # signed, as real radios send them
    down = up.conj()
    return np.concatenate([np.tile(up, preamble), *map(symbol, vals), down, down,
                           down[: 2**sf * osr // 4],
                           *(symbol(v) for v in (rng.integers(0, chips, payload) if isinstance(payload, int) else payload))])


def place(x, f, start, offset_hz, snr_db, bw, fs):
    """Add frame f to unit-power-noise x at an in-band SNR."""
    a = np.sqrt(10 ** (snr_db / 10) * bw / fs)
    x[start : start + len(f)] += a * f * np.exp(2j * np.pi * offset_hz / fs * np.arange(len(f)))


def noise(n, rng):
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)


def fsk(n, dev, baud, fs, rng):
    bits = np.repeat(rng.choice([-1, 1], n * baud // fs + 1), fs // baud)[:n]
    return np.exp(2j * np.pi * np.cumsum(bits * dev) / fs)


def demo(root):
    """Fill root with simulated signals, run through the real detector, spread over 3 hours."""
    import contextlib
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor
    from survey import Survey
    fs, rng = 4_000_000, np.random.default_rng(11)
    part = root.with_name(root.name + "-partial")          # so a half-made demo is never used
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    kinds = [(906.0, 11, 250_000, 0x2B, 906.875), (904.6, 8, 125_000, 0x34, None),
             (910.5, 7, 62_500, 0x12, 910.525), (916.0, 9, 100_000, 0x55, 915.3)]
    with ThreadPoolExecutor(4) as pool, contextlib.redirect_stdout(None):
        s = Survey(part, 500, pool, fast=True)
        for i in range(16):
            centre, sf, bw, sync, freq = kinds[i % 4]
            x = noise(2 * fs, rng)
            for j in range(int(rng.integers(1, 4))):
                f = freq or 903.9 + 0.2 * rng.integers(0, 8)
                place(x, frame(sf, bw, fs, sync, rng=rng, payload=int(rng.integers(12, 40))),
                      int((0.1 + 0.6 * j) * fs), (f - centre) * 1e6, rng.uniform(4, 18), bw, fs)
            place(x, fsk(120_000, 25_000, 50_000, fs, rng), int(0.5 * fs), 1.1e6, 16, 100_000, fs)
            key = np.repeat(rng.choice([0, 1], 80), 2000).astype(complex)
            place(x, key, int(1.2 * fs), -1.3e6, 25, 10_000, fs)
            if i % 4 == 3:
                place(x, np.ones(len(x)), 0, 0.6e6, 18, 5_000, fs)
            s.capture(x, round(centre * 1e6), fs, time.time() - 10_800 + i * 675 + rng.uniform(0, 300))
        s.db.close()
    shutil.rmtree(root, ignore_errors=True)
    part.rename(root)
