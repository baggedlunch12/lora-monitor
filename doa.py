"""Direction of arrival from the KrakenSDR's five channels, as an array of antennas.

Angles are in degrees clockwise from the array's heading: for a circle, the way from its
centre to ANT0; for a line, the way it faces, with ANT0 on the left and ANT4 on the right.
"""
import numpy as np
from kraken import NFFT, PASSBAND, spectra

C = 299_792_458.0
SHAPES = ("circle", "line")
ANGLES = np.arange(0, 360, 0.5)


def positions(shape, size, n=5):
    """Antenna positions in metres, (east, north), with the array's heading towards north.

    circle: ANT0 at the heading and the rest clockwise seen from above, as KrakenSDR's guide
    has it; size is the radius. line: size is the spacing between neighbours.
    """
    if shape == "circle":
        a = np.radians(np.arange(n) * 360 / n)
        return size * np.column_stack([np.sin(a), np.cos(a)])
    return np.column_stack([(np.arange(n) - (n - 1) / 2) * size, np.zeros(n)])


def steering(pos, freq, angles=ANGLES):
    """What each antenna receives, relative to the centre, from each direction: (angles, n)."""
    a = np.radians(angles)
    towards = np.column_stack([np.sin(a), np.cos(a)])           # the antenna nearer the source hears it first
    return np.exp(2j * np.pi * freq / C * (towards @ pos.T))


def ambiguous(shape, size, freq):
    """Why this array cannot give an unambiguous bearing at freq, or None."""
    spacing = 2 * size * np.sin(np.pi / 5) if shape == "circle" else size
    if spacing > 0.5 * C / freq:
        return (f"The antennas are {spacing * 100:.0f} cm apart, more than half a wavelength "
                f"({50 * C / freq:.0f} cm): bearings would be ambiguous. Move them closer.")
    return None


def covariance(x, cal, fs, offset_hz, bw, rate=None, t0=0, top=0.15):
    """How the channels vary together within bw around offset_hz, and the SNR of what was used, in dB.

    x: (5, n) samples in step; cal: per-bin corrections from calibration. rate: each channel's
    drift in radians per sample, and t0 where x starts, in samples after the calibration it
    is counted from (see kraken.KrakenArray); the drift is taken out frame by frame.
    Only the strongest share (top) of the time-frequency cells is used: a chirp fills a thin
    diagonal strip, so this leaves most of the noise out.
    """
    X = spectra(x) * cal[:, None, :]
    if rate is not None:
        t = t0 + np.arange(X.shape[1]) * NFFT + NFFT / 2
        X *= np.exp(-1j * np.asarray(rate)[:, None] * t[None, :]).astype(np.complex64)[:, :, None]
    f = np.fft.fftfreq(NFFT, 1 / fs)
    inside = np.abs(f - offset_hz) < bw / 2
    outside = PASSBAND & ~(np.abs(f - offset_hz) < bw)
    v = X[:, :, inside].reshape(len(x), -1)
    p = (np.abs(v) ** 2).sum(0)
    v = v[:, p >= np.quantile(p, 1 - top)]
    r = v @ v.conj().T / max(v.shape[1], 1)
    signal = np.real(np.trace(r)) / len(x)
    noise = np.median(np.abs(X[:, :, outside]) ** 2) / np.log(2) if outside.any() else signal
    return r, float(10 * np.log10(max(signal / max(noise, 1e-20) - 1, 1e-3)))


def bearing(r, steer, shape="circle"):
    """MUSIC for one transmitter. Returns bearing, quality in dB, and a 72-point picture.

    quality: how much the strongest eigenvalue stands above the rest; below about 10 dB the
    bearing is unreliable. The picture is Bartlett's beam, 0 dB at its peak, every 5 degrees.
    """
    w, v = np.linalg.eigh(r)
    noise_space = v[:, :-1]
    music = 1 / np.maximum((np.abs(steer.conj() @ noise_space) ** 2).sum(1), 1e-12)
    if shape == "line":                                # a line cannot tell front from back
        music[(ANGLES > 90) & (ANGLES < 270)] = 0
    best = float(ANGLES[int(music.argmax())])
    beam = np.real(np.einsum("an,nm,am->a", steer.conj(), r, steer))
    if shape == "line":
        beam[(ANGLES > 90) & (ANGLES < 270)] = beam.min()
    picture = 10 * np.log10(np.maximum(beam[::10] / beam.max(), 1e-3))
    quality = 10 * np.log10(max(w[-1], 1e-20) / max(w[:-1].mean(), 1e-20))
    return best, float(quality), [round(float(p), 1) for p in picture]


def combine(bearings):
    """One bearing from several, in degrees: {"bearing", "spread", "count", "left_out"} or {"reason"}.

    Bearings far from most of the others (reflections, mostly) are left out.
    """
    b = np.radians(np.asarray(bearings, float))
    if len(b) < 3:
        return {"reason": f"Waiting for {3 - len(b)} more bearing{'s' if len(b) < 2 else ''}."}
    # start from the bearing with the most others near it, so a stray cannot pull the middle
    near = (np.abs(np.angle(np.exp(1j * (b[:, None] - b[None, :])))) < np.radians(20)).sum(1)
    mean = b[int(near.argmax())]
    for _ in range(3):
        off = np.degrees(np.angle(np.exp(1j * (b - mean))))
        keep = np.abs(off) <= max(15.0, 3 * 1.4826 * np.median(np.abs(off)))
        mean = np.angle(np.exp(1j * b[keep]).mean())
    off = np.degrees(np.angle(np.exp(1j * (b[keep] - mean))))
    spread = max(3.0, float(np.sqrt((off ** 2).mean())))
    if keep.sum() < max(3, len(b) / 2) or spread > 45:
        return {"reason": "The bearings scatter widely: reflections, or more than one transmitter."}
    return {"bearing": round(float(np.degrees(mean)) % 360, 2) % 360, "spread": round(spread),
            "count": int(keep.sum()), "left_out": int((~keep).sum())}
