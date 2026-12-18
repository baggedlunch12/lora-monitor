"""LoRa preamble detection and identification on wideband IQ.

SciPy does the FFTs because, unlike NumPy, it lets threads run in parallel.

Multiplying IQ by a conjugate LoRa chirp turns every preamble with that SF/BW, on
any channel in view, into a tone that stays in the same FFT bin symbol after symbol.
An unaligned window splits that tone in two, exactly BW apart, so pairs are folded.
"""
import ctypes
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from scipy.fft import fft, ifft

WINDOWS = 6        # consecutive symbols that must agree (shortest usual preamble is 8)
THRESHOLD = 58.0   # summed, clipped, noise-normalised power over WINDOWS symbols
CLIP = 25.0

SYNC = {0x2B: "Meshtastic", 0x34: "LoRaWAN (public)", 0x12: "private LoRa / MeshCore"}

try:
    KERNEL = ctypes.CDLL(str(Path(__file__).resolve().parent / "kernel.so"))
except OSError as e:
    raise SystemExit(f"{e}\nBuild it first: make") from None
_array = np.ctypeslib.ndpointer
KERNEL.preamble_search.argtypes = [
    _array(np.complex64, flags="C"), _array(np.complex64, flags="C"), *[ctypes.c_int] * 4,
    ctypes.c_float, ctypes.c_float, _array(np.float32, flags="C"), _array(np.float32, flags="C"),
    _array(np.int32, flags="C"), ctypes.c_int]


@dataclass
class Detection:
    sample: int          # start of the first preamble symbol seen
    offset_hz: float     # channel centre relative to the tuned frequency
    sf: int
    bw: int
    snr_db: float        # in-band
    score: float
    noise: float = 0.0   # noise power per input sample, near the channel
    floor: float = 0.0   # the same for the quietest part of the band
    power_db: float = 0.0   # received power relative to the converter's full scale
    sync: int | None = None
    verified: bool = False   # sync word followed by the LoRa down-chirps
    header: dict | None = None   # Meshtastic sender, receiver and so on

    @property
    def network(self):
        return SYNC.get(self.sync, "unknown")


def upchirp(sf, bw, fs):
    n = int(2**sf * fs / bw)
    t = np.arange(n) / fs
    return np.exp(2j * np.pi * (-bw / 2 * t + bw * bw / 2**sf * t * t / 2)).astype(np.complex64)


def detect(x, sf, bw, fs):
    chips = 2**sf
    ref = upchirp(sf, bw, fs)
    n = len(ref)
    w = len(x) // n
    if w < WINDOWS:
        return []
    seg, most = chips // 2, 200_000
    x = np.ascontiguousarray(x[: w * n], np.complex64)
    norm = np.empty((w, n), np.float32)
    level = np.empty((w, n // seg), np.float32)
    out = np.empty((most, 2), np.int32)
    count = KERNEL.preamble_search(x, ref.conj(), w, n, chips, WINDOWS, THRESHOLD, CLIP,
                                   norm, level, out, most)
    if count < 0:
        raise MemoryError("preamble search")
    rows, cols = out[:count].T

    def fold(r, c):
        return norm[r, c] + norm[r, (c + chips) % n]
    hits = sum(((fold(rows + i, cols) > 4).astype(int) for i in range(WINDOWS)), np.zeros(count, int))
    rows, cols = rows[hits >= WINDOWS - 1], cols[hits >= WINDOWS - 1]
    if not len(rows):
        return []
    strengths = sum((np.sqrt(norm[rows + i, cols]) + np.sqrt(norm[rows + i, (cols + chips) % n])) ** 2
                    for i in range(WINDOWS)) / WINDOWS
    order = np.argsort(-strengths)
    cand = zip(strengths[order].tolist(), rows[order].tolist(), cols[order].tolist())
    out = []
    for strength, r, c in cand:
        # Drop the same preamble, and FFT leakage from a much stronger one.
        if any(abs(r - r2) <= 24 and
               (min((c - c2) % n, (c2 - c) % n) <= chips * 1.1 or strength < s2 / 300)
               for s2, r2, c2 in out):
            continue
        out.append((strength, r, c))
    found = []
    for strength, r, c in out:
        while r > 0 and fold(r - 1, c) > max(6, 0.2 * fold(slice(r, r + WINDOWS), c).mean()):
            r -= 1
        rows = slice(r, r + WINDOWS)
        lo, hi = np.sqrt(norm[rows, c]).mean(), np.sqrt(norm[rows, (c + chips) % n]).mean()
        tau = hi / (hi + lo)          # where the symbol boundary falls in the window
        f = (c if c < n // 2 else c - n) * fs / n + bw * tau
        if f > fs / 2:
            f -= fs
        found.append(Detection(int((r + tau) * n), f, sf, bw,
                               10 * np.log10(strength / chips), strength,
                               noise=float(level[rows, min(c // seg, level.shape[1] - 1)].mean()) / n,
                               floor=float(level[rows].min(axis=1).mean()) / n))
    return found


def channelize(spectrum, offset_hz, fs, rate):
    """One channel at the given rate, from the FFT of a block (block length*rate/fs whole)."""
    n = len(spectrum)
    m = round(n * rate / fs)
    bins = np.arange(m)
    bins[m - m // 2 :] -= m
    return ifft(spectrum[(bins + round(offset_hz / fs * n)) % n]) * np.float32(m / n)


def identify(x, det, fs):
    """Read the sync word, confirm the down-chirps and refine the frequency, in place."""
    chips = 2**det.sf
    n = int(chips * fs / det.bw)
    seg = x[max(det.sample, 0) :][: 28 * n]
    k = len(seg) // n
    if k < 8:
        return det
    spectrum = fft(seg[: k * n])
    y = channelize(spectrum, det.offset_hz, fs, det.bw).reshape(k, chips)
    ref = upchirp(det.sf, det.bw, det.bw)
    up = np.abs(fft(y * ref.conj(), axis=1))
    down = np.abs(fft(y * ref, axis=1))
    bins = up.argmax(1)
    base = int(np.bincount(bins[:6]).argmax())
    dev = (bins - base + chips // 2) % chips - chips // 2
    for j in range(3, k - 3):
        if abs(dev[j]) < 4 or abs(dev[j + 1]) < 4:
            continue
        # The two symbols after the sync word must be down-chirps.
        if not all(down[j + i].max() > 1.3 * up[j + i].max() for i in (2, 3)):
            continue
        # Each half of the sync word is a signed 4-bit number: real radios send 0xB as -5, not 11.
        hi, lo = dev[j] / 8, dev[j + 1] / 8
        if abs(hi - round(hi)) > 0.26 or abs(lo - round(lo)) > 0.26 or not -8.3 < min(hi, lo) <= max(hi, lo) < 15.3:
            continue
        # Up- and down-chirps shift oppositely with timing and equally with frequency.
        cfo = (base + int(down[j + 2].argmax())) % chips
        cfo = (cfo - chips if cfo > chips // 2 else cfo) / 2
        late = round((cfo - base + chips / 2) % chips - chips / 2)
        # Cut the channel again at the right frequency, or one edge of the chirps is lost.
        flat = channelize(spectrum, det.offset_hz + cfo * det.bw / chips, fs, det.bw)
        lead = flat[chips + late : j * chips + late].reshape(j - 1, chips)
        # Zero padding measures the tone between bins, which the detector cannot.
        tone = np.abs(fft(lead * ref.conj(), 8 * chips, axis=1)).max(1) / chips
        power = float((tone**2).mean())
        # Real LoRa puts nearly all its energy in that tone; look-alikes only a little.
        excess = float((np.abs(lead) ** 2).mean()) - 1.3 * det.floor * det.bw / fs
        snr = 10 * np.log10(power / (det.noise * det.bw / fs))
        if power < 0.4 * excess or snr < 7 - 2.5 * det.sf:      # 3 dB under the chips' limit
            continue
        det.sync = (round(hi) & 15) << 4 | round(lo) & 15
        det.verified, det.snr_db, det.power_db = True, float(snr), float(10 * np.log10(power))
        det.offset_hz += cfo * det.bw / chips
        det.sample += round(late * fs / det.bw)
        break
    return det


def scan(x, presets, fs, limit=None, pool=None, recent=()):
    """Run every (sf, bw) preset and return confirmed packets starting before limit.

    recent: packets from earlier calls, with sample relative to x (so negative).
    """
    end = len(x) if limit is None else limit

    def one(job):
        (sf, bw), part, parts = job
        n = int(2**sf * fs / bw)
        a, b = part * end // parts // n * n, (part + 1) * end // parts
        found = detect(x[a : b + 24 * n], sf, bw, fs)
        return [identify(x, replace(d, sample=d.sample + a), fs) for d in found]

    def split(sf, bw):             # short jobs keep all cores busy to the end
        return 4 if pool and end > 96 * 2**sf * fs / bw else 1
    jobs = [(p, i, split(*p)) for p in presets for i in range(split(*p))]
    found = [d for ds in (pool.map(one, jobs) if pool else map(one, jobs)) for d in ds]
    found = [d for d in found if d.verified and (limit is None or d.sample < limit)]
    found.sort(key=lambda d: -d.score)
    keep = []
    for d in found:
        # Payload chirps can imitate a short packet with other settings: ignore weaker
        # matches of a different kind inside a stronger packet, and repeats of one preamble.
        # (Preambles run to 16 symbols, and no packet is shorter than 20.)
        for k in (*recent, *keep):
            sym = 2**k.sf * fs / k.bw
            after = (d.sample - k.sample) / sym
            same = (d.sf, d.bw) == (k.sf, k.bw)
            if (abs(d.offset_hz - k.offset_hz) < (d.bw + k.bw) * (0.5 if same else 0.75)
                    and -12 < after < (20 if same else 80) and (same or d.score <= k.score)):
                break
        else:
            keep.append(d)
    return sorted(keep, key=lambda d: d.sample)
