"""Receive-only use of radios through SoapySDR, the common driver layer most SDRs have.

HackRF is the one set up here. Another SoapySDR radio (Airspy, SDRplay, LimeSDR, PlutoSDR)
is a small subclass: its driver name, range, rates and how to share out its gain.

    sudo apt install python3-soapysdr soapysdr-module-hackrf
"""
import math
import queue
import sys
import threading
import numpy as np
from scipy.signal import firwin, upfirdn
from monitor import HOP_S



def stop_quickly(grace=2.0):
    """On Ctrl+C or the web page's Stop: tidy up for `grace` seconds, then leave anyway.

    Queued decoding and the radio's reader threads can otherwise hold the process for the
    web server's full 20 s wait, until it is killed."""
    import os, signal, threading
    def stop(*_):
        timer = threading.Timer(grace, lambda: (sys.stdout.flush(), os._exit(0)))
        timer.daemon = True
        timer.start()
        signal.signal(signal.SIGINT, signal.default_int_handler)
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, stop)

class Soapy:
    """Same use as monitor.Radio: blocks() yields complex64 blocks, or None where samples were lost."""

    driver, name = "", "radio"
    range_mhz, max_rate, gain_max = (1, 6000), 6_500_000, 60
    min_rate = 0            # below this the radio runs faster and the samples are thinned out here
    package = "soapysdr-module-"

    def __init__(self, gain):
        try:
            import SoapySDR
        except ImportError:
            sys.exit(f"SoapySDR is missing: sudo apt install python3-soapysdr {self.package}{self.driver}")
        self.soapy = SoapySDR
        found = SoapySDR.Device.enumerate(f"driver={self.driver}")
        if not found:
            sys.exit(f"No {self.name} found. Check it is plugged in (lsusb), and that "
                     f"{self.package}{self.driver} is installed.")
        try:
            self.dev = SoapySDR.Device(found[0])
        except RuntimeError as e:
            sys.exit(f"Could not open the {self.name} ({e}). Is another program using it?")
        self.dev.setGainMode(SoapySDR.SOAPY_SDR_RX, 0, False)
        self.set_gain(gain)

    def share(self, gain):
        """{gain element: dB} for a total gain. By default the driver shares it out."""
        return {"": gain}

    def set_gain(self, gain):
        gain = max(0.0, min(float(gain), self.gain_max))
        rx, total = self.soapy.SOAPY_SDR_RX, 0.0
        for element, db in self.share(gain).items():
            if element:
                self.dev.setGain(rx, 0, element, db)
            else:
                self.dev.setGain(rx, 0, db)
            total += db
        self.gain = total
        return total

    def blocks(self, freq, fs, seconds=None, hop_s=HOP_S):
        """Yield blocks tuned to freq. On overload, lose whole blocks instead of stalling."""
        S, rx = self.soapy, self.soapy.SOAPY_SDR_RX
        if fs > self.max_rate:
            sys.exit(f"The {self.name} cannot run at {fs} samples/s here (at most {self.max_rate})")
        if not self.range_mhz[0] <= freq / 1e6 <= self.range_mhz[1]:
            sys.exit(f"The {self.name} covers {self.range_mhz[0]}-{self.range_mhz[1]} MHz")
        k = max(1, math.ceil(self.min_rate / fs))         # thinning: run at k times the rate asked for
        self.dev.setSampleRate(rx, 0, fs * k)
        self.dev.setFrequency(rx, 0, freq)
        thin = Thinner(k)
        hop = round(hop_s * fs)
        q, stop = queue.Queue(4), threading.Event()

        def read():
            stream = self.dev.setupStream(rx, S.SOAPY_SDR_CF32, [0])
            self.dev.activateStream(stream)
            chunk = np.empty(65_536, np.complex64)
            block, n, lost, clip, missed = np.empty(hop, np.complex64), 0, False, False, 0
            left = seconds and max(1, round(seconds / hop_s))
            skip = int(0.1 * fs * k)                       # the tuner settling
            try:
                while not stop.is_set() and left != 0:
                    r = self.dev.readStream(stream, [chunk], len(chunk), timeoutUs=1_000_000)
                    if r.ret == S.SOAPY_SDR_OVERFLOW:
                        lost = True
                        continue
                    if r.ret < 0:
                        if r.ret == S.SOAPY_SDR_TIMEOUT:
                            raise RuntimeError("the radio stopped sending samples")
                        raise RuntimeError(f"the radio reported error {r.ret}")
                    raw = chunk[: r.ret]
                    if skip > 0:
                        skip -= len(raw)
                        continue
                    clip |= bool(np.abs(raw).max(initial=0) > 0.98)
                    iq = thin(raw)
                    while len(iq):
                        take = min(hop - n, len(iq))
                        block[n : n + take] = iq[:take]
                        iq, n = iq[take:], n + take
                        if n < hop:
                            break
                        if lost:
                            print("warning: overload, samples lost", file=sys.stderr)
                        elif clip:
                            print("warning: input near clipping, lower --gain", file=sys.stderr)
                        out = None if lost else block
                        try:
                            while missed:
                                q.put_nowait(None)
                                missed -= 1
                            q.put_nowait(out)
                        except queue.Full:
                            missed += 1
                            print(f"warning: overload, lost {hop_s:g} s", file=sys.stderr)
                        block, n, lost, clip = np.empty(hop, np.complex64), 0, False, False
                        if left:
                            left -= 1
                            if left == 0:
                                break
            except Exception as e:
                q.put(e)
            finally:
                self.dev.deactivateStream(stream)
                self.dev.closeStream(stream)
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


class Thinner:
    """Keeps every k-th sample after a low-pass filter, carrying the filter's memory between calls."""

    def __init__(self, k, taps_per=16):
        self.k = k
        if k > 1:
            self.h = firwin(taps_per * k + 1, 0.8 / k).astype(np.float32)
            self.tail = np.zeros(taps_per * k, np.complex64)
            self.phase = 0              # input samples to skip before the next kept one

    def __call__(self, x):
        if self.k == 1:
            return x
        k, delay = self.k, len(self.tail)
        ext = np.concatenate([self.tail, x])
        self.tail = ext[-delay:]
        # Kept input sample i (phase, phase + k, ...) needs ext[i .. i + delay]: with delay a
        # multiple of k, upfirdn's output delay // k onwards is exactly those.
        count = max(0, math.ceil((len(x) - self.phase) / k))
        y = upfirdn(self.h, ext[self.phase :], 1, k)[delay // k : delay // k + count]
        self.phase += count * k - len(x)
        return y.astype(np.complex64)


class HackRF(Soapy):
    """HackRF One: 1-6000 MHz. Its own amplifier stays off, so a strong nearby signal cannot harm it."""

    driver, name = "hackrf", "HackRF"
    range_mhz, max_rate, gain_max = (1, 6000), 6_500_000, 102
    min_rate = 4_000_000    # its filters are made for 2-20 MS/s; slower rates are made by thinning

    def share(self, gain):
        lna = min(40, 8 * int(gain * 0.4 / 8))             # 0-40 dB in 8 dB steps, first
        vga = min(62, 2 * round((gain - lna) / 2))          # the rest, 0-62 dB in 2 dB steps
        return {"AMP": 0, "LNA": lna, "VGA": vga}
