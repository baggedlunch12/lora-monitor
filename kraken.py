"""Receive-only use of a KrakenSDR, or any RTL-SDR, through librtlsdr.

Only one of the KrakenSDR's five channels is used (the one marked CH0, serial 1000):
the five are not kept in step here, so they cannot find direction yet.
"""
import atexit
import ctypes
import queue
import sys
import threading
import time
import numpy as np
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
                       "read_async": [dev, CALLBACK, ctypes.c_void_p, u32, u32]}.items():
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

    def __init__(self, gain, serial="1000"):
        self.lib = library()
        found = devices(self.lib)
        if not found:
            sys.exit("No KrakenSDR found. Check its 5 V supply is in the power port and its data port "
                     "is connected: lsusb should list five RTL2838 devices.")
        index = next((i for i, s, _ in found if s == serial), None)
        if index is None:
            index = found[0][0]
            print(f"warning: no channel with serial {serial}; using serial {found[0][1]}", file=sys.stderr)
        self.dev = ctypes.c_void_p()
        if self.lib.rtlsdr_open(ctypes.byref(self.dev), index) < 0:
            sys.exit("Could not open the KrakenSDR. Is another program using it?")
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
            print(f"note: the KrakenSDR's highest gain is {self.gain_max:g} dB", file=sys.stderr)
        self.gain = tenths / 10
        return self.gain

    def blocks(self, freq, fs, seconds=None, hop_s=HOP_S):
        """Yield blocks tuned to freq. On overload, lose whole blocks instead of stalling."""
        lib, dev = self.lib, self.dev
        if fs > self.max_rate:
            sys.exit(f"The KrakenSDR cannot run at {fs} samples/s (at most {self.max_rate})")
        if not self.range_mhz[0] <= freq / 1e6 <= self.range_mhz[1]:
            sys.exit("The KrakenSDR covers {}-{} MHz".format(*self.range_mhz))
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
