"""Find any burst of energy in wideband IQ, and recognise LoRa with unknown settings."""
from dataclasses import dataclass, replace
import numpy as np
from scipy import ndimage
from scipy.fft import fft, ifft
from lora_dsp import channelize, detect, identify

NFFT = 1024
USABLE = 0.8          # share of the sampled band that the radio's filters leave flat
SEED = 4.0            # smoothed power over the noise floor (6 dB)
MIN_CELLS = 20        # smallest burst, in spectrogram cells
JOIN_S = 0.003        # gaps shorter than this belong to the same burst
KNOWN_BW = (7812.5, 10417, 15625, 20833, 31250, 41667, 62500, 125000, 250000, 500000,
            203125, 406250, 812500, 1625000)


@dataclass
class Burst:
    start: int           # samples
    stop: int
    low_hz: float        # edges relative to the tuned frequency
    high_hz: float
    snr_db: float        # mean over the burst's whole time and bandwidth
    continuous: bool     # lasted for the whole capture

    @property
    def offset_hz(self):
        return (self.low_hz + self.high_hz) / 2

    @property
    def bw(self):
        return self.high_hz - self.low_hz


def find_bursts(x, fs):
    w = len(x) // NFFT
    win = np.hanning(NFFT).astype(np.float32)
    p = np.empty((w, NFFT), np.float32)
    for a in range(0, w, 512):
        s = fft(x[a * NFFT : min(w, a + 512) * NFFT].reshape(-1, NFFT) * win, axis=1, workers=4)
        p[a : a + 512] = np.fft.fftshift(s.real**2 + s.imag**2, axes=1)
    edge = round(NFFT * (1 - USABLE) / 2)
    p = p[:, edge : NFFT - edge]
    # A quiet quarter of the bins sets the floor, so always-on signals still stand out.
    floor = np.percentile(np.median(p[:: max(1, w // 2000)], axis=0), 25) / np.log(2)
    p /= floor
    mask = ndimage.uniform_filter(p, (4, 3)) > SEED
    labels, _ = ndimage.label(ndimage.maximum_filter(mask, (5, 5)))
    boxes = []
    for i, where in enumerate(ndimage.find_objects(labels), 1):
        cells = mask[where] & (labels[where] == i)
        if cells.sum() < MIN_CELLS:
            continue
        rows, cols = np.nonzero(cells.any(1))[0], np.nonzero(cells.any(0))[0]
        t, f = where[0].start, where[1].start
        boxes.append([t + rows[0], t + rows[-1] + 1, f + cols[0], f + cols[-1] + 1])
    boxes = join(sorted(boxes), JOIN_S * fs / NFFT)
    out = []
    for t0, t1, f0, f1 in boxes:
        continuous = t1 - t0 > 0.97 * w
        low, high = (f0 + edge - NFFT / 2) * fs / NFFT, (f1 + edge - NFFT / 2) * fs / NFFT
        if continuous and low <= 0 <= high and high - low < 8 * fs / NFFT:
            continue                              # the receiver's own carrier leakage
        power = p[t0:t1, f0:f1].mean() - 1
        out.append(Burst(int(t0 * NFFT), int(t1 * NFFT), low, high,
                         float(10 * np.log10(max(power, 1e-3))), bool(continuous)))
    return out


def join(boxes, gap):
    """Merge boxes that share frequencies and (nearly) touch in time, e.g. successive chirps."""
    while True:
        done, active = [], []
        for b in boxes:
            still = []
            for a in active:
                shared = min(a[3], b[3]) - max(a[2], b[2])
                if a[1] + gap < b[0]:
                    done.append(a)
                elif (shared >= 0.5 * min(a[3] - a[2], b[3] - b[2])
                      or beside(a, b, -shared)):
                    b = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                else:
                    still.append(a)
            active = [*still, b]
        done = sorted(done + active)
        if len(done) == len(boxes):
            return done
        boxes = done


def beside(a, b, distance):
    """True for a fragment on the skirt of a much wider signal sent at the same time."""
    wide, small = sorted((a, b), key=lambda q: q[2] - q[3])
    width = wide[3] - wide[2]
    together = min(a[1], b[1]) - max(a[0], b[0])
    return (distance < 0.15 * width and small[3] - small[2] < 0.15 * width
            and together >= 0.8 * (small[1] - small[0]))


def repeat_period(y, rate):
    """Yield likely symbol lengths in seconds, from how the start of a burst repeats itself."""
    found = []
    d = 0.0016
    while d * rate < 2 * len(y):
        part = y[: int(d * rate)]
        n = len(part)
        lo, hi = max(8, int(d * rate / 12)), min(int(d * rate / 5), n // 3)
        if hi > lo + 2:
            s = fft(part, 2 * n)
            r = np.abs(ifft(s.real**2 + s.imag**2)[: hi + 2])
            r = r[lo:] * (n / (n - np.arange(lo, hi + 2))) / r[0]
            k = int(r[1:-1].argmax()) + 1
            if r[k] > 0.15 and r[k] >= max(r[k - 1], r[k + 1]):
                a, b, c = r[k - 1 : k + 2]
                bend = a - 2 * b + c
                found.append((r[k], (lo + k + (0.5 * (a - c) / bend if bend else 0)) / rate))
        d *= 2
    return [t for _, t in sorted(found, reverse=True)[:3]]


def energy_width(y, rate):
    """Bandwidth from the middle 90% of the energy; the box edges overstate strong signals."""
    s = np.abs(fft(y)) ** 2
    cells = np.fft.fftshift(s)[: len(s) // 256 * 256].reshape(256, -1).mean(1)
    cells = np.maximum(cells - np.percentile(cells, 20), 0)
    total = np.cumsum(cells) / cells.sum()
    return (np.searchsorted(total, 0.95) - np.searchsorted(total, 0.05) + 1) / 256 * rate / 0.9


def blind_lora(x, burst, fs):
    """Recognise LoRa without knowing its settings, or return None.

    A LoRa preamble repeats every 2^SF/BW seconds, so its period and the burst's width give
    SF and BW. The usual sync-word check then has to confirm the guess.
    """
    if not 5000 < burst.bw < fs / 4 or burst.stop - burst.start < 4 * NFFT:
        return None
    start = max(0, burst.start - 2 * NFFT)
    seg = x[start : min(burst.stop + 2 * NFFT, start + 2 * int(fs))]
    seg = seg[: len(seg) // NFFT * NFFT]
    spectrum = fft(seg)
    rate = min(fs, round(4 * burst.bw))
    y = channelize(spectrum, burst.offset_hz, fs, rate)
    y = y[round((burst.start - start) / fs * rate) : round((burst.stop - start) / fs * rate)]
    if len(y) < 512:
        return None
    width = energy_width(y, rate)
    for period in repeat_period(y, rate):
        exact = np.log2(width * period)
        for sf in sorted({int(np.floor(exact)), int(np.ceil(exact))}, key=lambda s: abs(s - exact)):
            if not 5 <= sf <= 12 or abs(sf - exact) > 0.7:
                continue
            bw = 2**sf / period
            near = min(KNOWN_BW, key=lambda b: abs(b / bw - 1))
            tries = [near] if abs(near / bw - 1) < 0.01 else []
            tries += [bw * (1 + e / 1000) for e in (0, 1, -1, 2, -2, 4, -4)]
            best = None
            for bw in tries:
                m = round(len(seg) * 4 * bw / fs)
                if m > len(seg) or m < 2**sf * 40:
                    continue
                z = channelize(spectrum, burst.offset_hz, fs, 4 * bw).astype(np.complex64)
                for d in detect(z, sf, bw, 4 * bw):
                    d = identify(z, d, 4 * bw)
                    if d.verified and (best is None or d.score > best.score):
                        best = replace(d, sample=start + round(d.sample / (4 * bw) * fs),
                                       offset_hz=d.offset_hz + burst.offset_hz, bw=round(bw),
                                       noise=d.noise * len(z) / len(seg),
                                       floor=d.floor * len(z) / len(seg))
                if best and bw == near:
                    break
            if best:
                return best
    return None
