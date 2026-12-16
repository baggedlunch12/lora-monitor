"""Synthetic LoRa frames for testing without a radio."""
import numpy as np
from lora_dsp import upchirp


def frame(sf, bw, fs, sync, preamble=8, payload=20, rng=None):
    rng = rng or np.random.default_rng(0)
    up, chips = upchirp(sf, bw, fs), 2**sf
    osr = int(fs / bw)
    t = np.arange(len(up)) / fs

    def symbol(v):
        f = -bw / 2 + ((v * bw / chips + bw * bw / chips * t) % bw)
        return np.exp(2j * np.pi * np.cumsum(f) / fs)
    vals = [(sync >> 4) * 8, (sync & 15) * 8]
    down = up.conj()
    return np.concatenate([np.tile(up, preamble), *map(symbol, vals), down, down,
                           down[: 2**sf * osr // 4],
                           *(symbol(v) for v in rng.integers(0, chips, payload))])


def place(x, f, start, offset_hz, snr_db, bw, fs):
    """Add frame f to unit-power-noise x at an in-band SNR."""
    a = np.sqrt(10 ** (snr_db / 10) * bw / fs)
    x[start : start + len(f)] += a * f * np.exp(2j * np.pi * offset_hz / fs * np.arange(len(f)))


def noise(n, rng):
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)
