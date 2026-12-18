"""Receive-only use of a KrakenSDR, or any RTL-SDR, through librtlsdr.

Kraken uses one channel (CH0, serial 1000) as an ordinary receiver, and RtlSdr the first
RTL-SDR dongle it finds. KrakenArray uses all
five, kept in step: it lines them up and measures their phase differences with the
KrakenSDR's own noise source, which also disconnects the antennas while it is on.
"""
import atexit
import ctypes
import queue
import sys
import threading
import time
from collections import deque
import numpy as np
from scipy.fft import fft, ifft
from monitor import HOP_S

MAX_RATE = 2_400_000           # the RTL2832 loses samples above this
RANGE_MHZ = (24, 1766)         # R820T2 tuner
GAIN_MAX = 49.6
BUFFERS, BUF_BYTES = 32, 262_144    # about 2 s queued in the library at 2 MS/s
CALLBACK = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint32, ctypes.c_void_p)


def library():
    try:
        lib = ctypes.CDLL("librtlsdr.so.0")
    except OSError:
        sys.exit("librtlsdr is missing: sudo apt install librtlsdr0")
    dev, u32, s = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p
    for name, args in {"get_device_count": [], "get_device_usb_strings": [u32, s, s, s],
                       "open": [ctypes.POINTER(dev), u32], "close": [dev],
                       "set_sample_rate": [dev, u32], "get_sample_rate": [dev],
                       "set_center_freq": [dev, u32], "set_tuner_gain_mode": [dev, ctypes.c_int],
                       "get_tuner_gains": [dev, ctypes.POINTER(ctypes.c_int)],
                       "set_tuner_gain": [dev, ctypes.c_int], "set_agc_mode": [dev, ctypes.c_int],
                       "reset_buffer": [dev], "cancel_async": [dev],
                       "read_async": [dev, CALLBACK, ctypes.c_void_p, u32, u32],
                       "set_bias_tee_gpio": [dev, ctypes.c_int, ctypes.c_int]}.items():
        f = getattr(lib, "rtlsdr_" + name)
        f.argtypes = args
        f.restype = u32 if name in ("get_device_count", "get_sample_rate") else ctypes.c_int
    return lib


def devices(lib):
    """(index, serial, product) of each RTL-SDR; the KrakenSDR's are serials 1000-1004."""
    found = []
    for i in range(lib.rtlsdr_get_device_count()):
        maker, product, serial = (ctypes.create_string_buffer(256) for _ in range(3))
        lib.rtlsdr_get_device_usb_strings(i, maker, product, serial)
        found.append((i, serial.value.decode(errors="replace"), product.value.decode(errors="replace")))
    return found


class Kraken:
    """Same use as monitor.Radio: blocks() yields complex64 blocks, or None where samples were lost."""

    max_rate, range_mhz, gain_max = MAX_RATE, RANGE_MHZ, GAIN_MAX
    name, serial = "KrakenSDR", "1000"
    missing = ("No KrakenSDR found. Check its 5 V supply is in the power port and its data port "
               "is connected: lsusb should list five RTL2838 devices.")

    def __init__(self, gain):
        self.lib = library()
        found = devices(self.lib)
        if not found:
            sys.exit(self.missing)
        index = next((i for i, s, _ in found if s == self.serial), None)
        if index is None:
            index = found[0][0]
            if self.serial:
                print(f"warning: no channel with serial {self.serial}; using serial {found[0][1]}", file=sys.stderr)
        self.dev = ctypes.c_void_p()
        if self.lib.rtlsdr_open(ctypes.byref(self.dev), index) < 0:
            sys.exit(f"Could not open the {self.name}. Is another program using it?")
        atexit.register(self.lib.rtlsdr_close, self.dev)
        count = self.lib.rtlsdr_get_tuner_gains(self.dev, None)
        steps = (ctypes.c_int * max(count, 1))()
        self.lib.rtlsdr_get_tuner_gains(self.dev, steps)
        self.gains = list(steps)[:count] or [0]
        self.lib.rtlsdr_set_agc_mode(self.dev, 0)
        self.lib.rtlsdr_set_tuner_gain_mode(self.dev, 1)
        self.set_gain(gain)

    def set_gain(self, gain):
        """The nearest step the tuner has (0-49.6 dB); returns it."""
        tenths = min(self.gains, key=lambda g: abs(g - gain * 10))
        self.lib.rtlsdr_set_tuner_gain(self.dev, tenths)
        if gain > self.gain_max + 0.5:
            print(f"note: the {self.name}'s highest gain is {self.gain_max:g} dB", file=sys.stderr)
        self.gain = tenths / 10
        return self.gain

    def blocks(self, freq, fs, seconds=None, hop_s=HOP_S):
        """Yield blocks tuned to freq. On overload, lose whole blocks instead of stalling."""
        lib, dev = self.lib, self.dev
        if fs > self.max_rate:
            sys.exit(f"The {self.name} cannot run at {fs} samples/s (at most {self.max_rate})")
        if not self.range_mhz[0] <= freq / 1e6 <= self.range_mhz[1]:
            sys.exit(f"The {self.name} covers {self.range_mhz[0]}-{self.range_mhz[1]} MHz")
        lib.rtlsdr_set_sample_rate(dev, fs)
        if abs(lib.rtlsdr_get_sample_rate(dev) - fs) > 1:
            sys.exit(f"The radio cannot run at {fs} samples/s")
        lib.rtlsdr_set_center_freq(dev, int(freq))
        lib.rtlsdr_reset_buffer(dev)
        hop = round(hop_s * fs)
        q, stop = queue.Queue(4), threading.Event()
        state = {"block": np.empty(hop, np.complex64), "n": 0, "left": seconds and max(1, round(seconds / hop_s)),
                 "clip": False, "got": 0, "t0": None, "missed": 0, "skip": int(0.1 * fs)}

        def push(block):
            missed = state["missed"]
            try:
                while missed and block is not None:
                    q.put_nowait(None)
                    missed -= 1
                q.put_nowait(block)
            except queue.Full:
                missed += 1
                print(f"warning: overload, lost {hop_s:g} s", file=sys.stderr)
            state["missed"] = missed

        def arrived(p, length, _):
            if stop.is_set():
                return lib.rtlsdr_cancel_async(dev)
            raw = np.ctypeslib.as_array(p, (length,))
            if state["skip"] > 0:                  # the tuner settling after a retune
                state["skip"] -= length // 2
                return
            now = time.monotonic()
            if state["t0"] is None:
                state["t0"] = now
            state["got"] += length // 2
            state["clip"] |= bool(raw.max() >= 254 or raw.min() <= 1)
            iq = ((raw.astype(np.float32) - 127.4) / 128).view(np.complex64)
            while len(iq):
                block, n = state["block"], state["n"]
                take = min(hop - n, len(iq))
                block[n : n + take] = iq[:take]
                iq, state["n"] = iq[take:], n + take
                if state["n"] < hop:
                    break
                state["block"], state["n"] = np.empty(hop, np.complex64), 0
                # librtlsdr does not report dropped transfers: count samples against the clock
                late = (now - state["t0"]) * fs - state["got"]
                if late > 0.2 * fs:
                    state["t0"] = now - state["got"] / fs
                    print("warning: overload, samples lost", file=sys.stderr)
                    push(None)
                else:
                    if state["clip"]:
                        print("warning: input near clipping, lower --gain", file=sys.stderr)
                    push(block)
                state["clip"] = False
                if state["left"]:
                    state["left"] -= 1
                    if state["left"] == 0:
                        stop.set()
                        return lib.rtlsdr_cancel_async(dev)

        callback = CALLBACK(arrived)

        def read():
            try:
                if lib.rtlsdr_read_async(dev, callback, None, BUFFERS, BUF_BYTES) < 0 and not stop.is_set():
                    q.put(RuntimeError("the radio stopped sending samples"))
            finally:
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
            lib.rtlsdr_cancel_async(dev)
            while thread.is_alive():
                try:
                    q.get(timeout=0.1)
                except queue.Empty:
                    pass


class RtlSdr(Kraken):
    """An ordinary RTL-SDR dongle (RTL-SDR Blog V3 or V4, NooElec and the like): the first one found."""

    name, serial = "RTL-SDR", None
    missing = "No RTL-SDR found: lsusb should list an RTL2832U or RTL2838 device."


SERIALS = ("1000", "1001", "1002", "1003", "1004")    # CH0 to CH4
NFFT = 1024            # frequency resolution of the calibration
RECAL_S = (10, 30)     # calibrate again after this long: soon at first, while the drift is pinned down
ARRAY_BUFFERS = 16, 131_072    # 10 MB for five channels: Linux allows 16 MB of USB buffers by default
SETTLE_S = 0.15        # after the noise source switches, before samples are trusted


class Stream:
    """Samples from one channel, in order, waiting to be taken."""

    def __init__(self, fs):
        self.fs, self.chunks, self.count, self.taken = fs, deque(), 0, 0
        self.cond = threading.Condition()
        self.t0, self.got, self.lost, self.clip = None, 0, False, False

    def add(self, raw):
        now = time.monotonic()
        iq = ((raw.astype(np.float32) - 127.4) / 128).view(np.complex64)
        with self.cond:
            if self.t0 is None:
                self.t0 = now
            self.got += len(iq)
            # librtlsdr does not report dropped transfers: count samples against the clock
            if (now - self.t0) * self.fs - self.got > 0.1 * self.fs:
                self.lost, self.t0 = True, now - self.got / self.fs
            self.clip |= bool(raw.max() >= 254 or raw.min() <= 1)
            self.chunks.append(iq)
            self.count += len(iq)
            self.cond.notify_all()

    def take(self, n, timeout=3.0):
        """Exactly n samples, waiting for them if need be."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.count >= n, timeout):
                raise RuntimeError("a KrakenSDR channel stopped sending samples")
            out, filled = np.empty(n, np.complex64), 0
            while filled < n:
                c = self.chunks[0]
                k = min(n - filled, len(c))
                out[filled : filled + k] = c[:k]
                filled += k
                if k == len(c):
                    self.chunks.popleft()
                else:
                    self.chunks[0] = c[k:]
            self.count -= n
            self.taken += n
            return out


def spectra(x):
    """Spectrum of each NFFT-long piece of x (..., n): shape (..., pieces, NFFT)."""
    pieces = x.shape[-1] // NFFT
    return fft(x[..., : pieces * NFFT].reshape(*x.shape[:-1], pieces, NFFT), axis=-1)


PASSBAND = np.abs(np.fft.fftfreq(NFFT)) < 0.4         # bins clear of the filter edges


def lags(x):
    """How many samples later each channel's stream is than CH0's, from the noise they share."""
    n, m = x.shape[1], 1 << 15
    first = n // 2 - m // 2
    ref = np.zeros(n, np.complex64)
    ref[:m] = x[0, first : first + m]
    found = []
    for k in range(len(x)):
        c = np.abs(ifft(fft(x[k]) * np.conj(fft(ref))))
        peak = int(c.argmax())
        if c[peak] < 8 * np.median(c):
            raise RuntimeError(f"CH{k} does not see the noise source: calibration failed")
        found.append(peak - first)
    return np.array(found)


def calibration(x, rate=None):
    """Measure the channels on the noise source, x (channels, n), lined up.

    Returns (cal, rate, phase, coherence):
      rate: how fast each channel's phase turns against CH0, in radians per sample. The
        tuners' synthesizers dither, which leaves each a fraction of a hertz off. Measured
        here unless given.
      cal: per frequency bin (NFFT), what to multiply each channel's spectrum by to match
        CH0, once the turning is taken out; valid at the middle of x.
      phase: each channel's average phase against CH0 there, for refining the rate later.
      coherence: how alike each channel is to CH0, 1 at best.
    """
    X = spectra(x)                                         # (channels, pieces, NFFT)
    cross = X * np.conj(X[0])
    t = np.arange(X.shape[1]) * NFFT + NFFT / 2 - x.shape[1] / 2      # samples from the middle
    if rate is None:
        groups = np.array_split(np.arange(X.shape[1]), 8)
        turn = np.unwrap(np.angle(np.stack([cross[:, g][:, :, PASSBAND].sum((1, 2)) for g in groups], 1)), axis=1)
        rate = np.polyfit([t[g].mean() for g in groups], turn.T, 1)[0]
    cross = cross * np.exp(-1j * rate[:, None, None] * t[None, :, None])
    c, power = cross.mean(1), (np.abs(X) ** 2).mean(1)
    coherence = (np.abs(c) / np.sqrt(power * power[0]))[:, PASSBAND].mean(1)
    cal = np.conj(c / np.maximum(np.abs(c), 1e-12)).astype(np.complex64)
    return cal, rate, np.angle(c[:, PASSBAND].sum(1)), coherence


class KrakenArray:
    """All five KrakenSDR channels in step. blocks() yields (5, n) arrays, or None where samples were lost.

    The channels' drift is not taken out of the samples, as that is slow: doa.covariance does it
    with self.rate, counting from self.middle. self.position is where the latest block starts, in
    the same count; self.cal holds the per-bin corrections (see calibration). All three change
    at each calibration, which blocks() marks by yielding None first.
    """

    max_rate, range_mhz, gain_max = MAX_RATE, RANGE_MHZ, GAIN_MAX

    def __init__(self, gain):
        self.lib = library()
        found = {s: i for i, s, _ in devices(self.lib)}
        missing = [s for s in SERIALS if s not in found]
        if missing:
            sys.exit(f"KrakenSDR channels missing (serials {', '.join(missing)}). Check its 5 V supply "
                     "and data cable: lsusb should list five RTL2838 devices.")
        self.devs = []
        for serial in SERIALS:
            dev = ctypes.c_void_p()
            if self.lib.rtlsdr_open(ctypes.byref(dev), found[serial]) < 0:
                sys.exit("Could not open the KrakenSDR. Is another program using it?")
            atexit.register(self.lib.rtlsdr_close, dev)
            self.devs.append(dev)
        self.noise(False)
        count = self.lib.rtlsdr_get_tuner_gains(self.devs[0], None)
        steps = (ctypes.c_int * max(count, 1))()
        self.lib.rtlsdr_get_tuner_gains(self.devs[0], steps)
        self.gains = list(steps)[:count] or [0]
        for dev in self.devs:
            self.lib.rtlsdr_set_agc_mode(dev, 0)
            self.lib.rtlsdr_set_tuner_gain_mode(dev, 1)
        self.cal = self.coherence = self.rate = None
        self.recal, self.regain = False, False
        self.set_gain(gain)

    def noise(self, on):
        """The calibration noise source, switched by GPIO 0 of CH0. It cuts off the antennas."""
        self.lib.rtlsdr_set_bias_tee_gpio(self.devs[0], 0, int(on))

    def set_gain(self, gain):
        tenths = min(self.gains, key=lambda g: abs(g - gain * 10))
        for dev in self.devs:
            self.lib.rtlsdr_set_tuner_gain(dev, tenths)
        if gain > self.gain_max + 0.5:
            print(f"note: the KrakenSDR's highest gain is {self.gain_max:g} dB", file=sys.stderr)
        self.gain, self.recal, self.regain = tenths / 10, True, True      # phases change with gain
        return self.gain

    @staticmethod
    def flush(streams, fs):
        """Drop what was received before now, and SETTLE_S more, keeping the channels in step."""
        n = min(s.count for s in streams) + int(SETTLE_S * fs)
        for s in streams:
            s.take(n)

    def calibrate(self, streams, fs, align):
        """Measure the channels on the noise source; with align, line them up first."""
        self.noise(True)
        try:
            self.flush(streams, fs)
            if align:
                lag = lags(np.stack([s.take(1 << (19 if fs <= 1_200_000 else 20)) for s in streams]))
                for s, d in zip(streams, lag - lag.min()):
                    if d:
                        s.take(int(d))
            n = int(0.4 * fs)
            middle = streams[0].taken + n / 2
            x = np.stack([s.take(n) for s in streams])
        finally:
            self.noise(False)
        refine = self.rate is not None and not align and not self.regain
        cal, rate, phase, coherence = calibration(x, None if self.rate is None else self.rate)
        if self.rate is None:
            self.rate = rate
        elif refine:
            # how far each phase moved since last time, against what the drift predicted
            span = middle - self.middle
            miss = np.angle(np.exp(1j * (phase - self.phase - self.rate * span)))
            self.rate = self.rate + miss / span
            self.miss = float(np.degrees(np.abs(miss)).max())
            cal, _, phase, coherence = calibration(x, self.rate)
        self.cal, self.phase, self.coherence, self.middle = cal, phase, coherence, middle
        self.flush(streams, fs)
        for s in streams:
            s.lost = s.clip = False
        # soon again at first, while the drift is pinned down, and after a surprise
        self.calibrations = getattr(self, "calibrations", 0) + 1 if refine and self.miss < 8 else 1
        self.calibrated, self.recal, self.regain = time.time(), False, False
        print("calibrated: channels alike {}; drift {} Hz{}".format(
            " ".join(f"{c:.2f}" for c in coherence[1:]),
            " ".join(f"{r * fs / 2 / np.pi:+.3f}" for r in self.rate[1:]),
            f"; phases {self.miss:.1f}° from the prediction" if refine else ""), flush=True)
        if coherence[1:].min() < 0.8:
            print("warning: the channels do not match well; DF bearings may be wrong", file=sys.stderr)

    def blocks(self, freq, fs, seconds=None, hop_s=HOP_S):
        lib = self.lib
        if fs > self.max_rate:
            sys.exit(f"The KrakenSDR cannot run at {fs} samples/s (at most {self.max_rate})")
        if not self.range_mhz[0] <= freq / 1e6 <= self.range_mhz[1]:
            sys.exit("The KrakenSDR covers {}-{} MHz".format(*self.range_mhz))
        for dev in self.devs:
            lib.rtlsdr_set_sample_rate(dev, fs)
            lib.rtlsdr_set_center_freq(dev, int(freq))
            lib.rtlsdr_reset_buffer(dev)
        self.rate = None                                   # a new frequency: the drift is measured afresh
        hop, left = round(hop_s * fs), seconds and max(1, round(seconds / hop_s))
        streams, stop = [Stream(fs) for _ in self.devs], threading.Event()

        def reader(dev, stream):
            def arrived(p, length, _):
                if stop.is_set():
                    lib.rtlsdr_cancel_async(dev)
                    return
                stream.add(np.ctypeslib.as_array(p, (length,)))
            callback = CALLBACK(arrived)
            lib.rtlsdr_read_async(dev, callback, None, *ARRAY_BUFFERS)
        threads = [threading.Thread(target=reader, args=(d, s), daemon=True) for d, s in zip(self.devs, streams)]
        for t in threads:
            t.start()
        try:
            self.calibrate(streams, fs, align=True)
            while left != 0:
                lost = any(s.lost for s in streams)
                due = RECAL_S[min(self.calibrations, len(RECAL_S)) - 1]
                if self.recal or lost or time.time() - self.calibrated > due:
                    if lost:
                        print("warning: samples lost; lining the channels up again", file=sys.stderr)
                    yield None
                    self.calibrate(streams, fs, align=lost)
                    continue
                if min(s.count for s in streams) > 3 * hop:      # fallen behind: skip, keeping them in step
                    for s in streams:
                        s.take(hop)
                    print(f"warning: overload, lost {hop_s:g} s", file=sys.stderr)
                    yield None
                    continue
                self.position = streams[0].taken
                block = np.stack([s.take(hop) for s in streams])
                if any(s.clip for s in streams):
                    print("warning: input near clipping, lower --gain", file=sys.stderr)
                    for s in streams:
                        s.clip = False
                left = left and left - 1
                yield block
        finally:
            stop.set()
            for dev in self.devs:
                lib.rtlsdr_cancel_async(dev)
            for t in threads:
                t.join(2)
