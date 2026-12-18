import unittest
import numpy as np
from decode import decode, node
from protocols import meshtastic
from lora_dsp import scan
from monitor import cut
from synth import encode, frame, noise, place

FS = 1_000_000


def header(sender, receiver=0xFFFFFFFF, packet=0x1234, left=2, first=3, relay=0x5D):
    return b"".join(v.to_bytes(4, "little") for v in (receiver, sender, packet)) + bytes([left | first << 5, 8, 0, relay])


class Decode(unittest.TestCase):
    def packet(self, sf, bw, body, snr, cr=1, ppm=0.0, seed=0):
        rng = np.random.default_rng(seed)
        f = frame(sf, bw, FS, 0x2B, preamble=16, payload=encode(body, sf, bw, cr), rng=rng)
        if ppm:                                                     # a transmitter whose clock runs fast
            t = np.arange(len(f)) * (1 + ppm / 1e6)
            f = np.interp(t, np.arange(len(f)), f.real) + 1j * np.interp(t, np.arange(len(f)), f.imag)
        x = noise(len(f) + FS, rng)
        place(x, f, int(rng.integers(50_000, 300_000)), rng.uniform(-4000, 4000), snr, bw, FS)
        found = scan(x, [(sf, bw)], FS)
        self.assertEqual([d.network for d in found], ["Meshtastic"], (sf, bw, snr))
        cut(x, found[0], FS, 4)
        return found[0].header

    def test_every_setting(self):
        for sf, bw, cr in ((11, 250_000, 1), (10, 250_000, 2), (9, 250_000, 3), (8, 250_000, 4), (7, 250_000, 1),
                           (11, 125_000, 4), (12, 125_000, 4)):
            for length in (16, 49):
                body = (header(0xA1B2C3D4) + bytes(range(64)))[:length]
                h = self.packet(sf, bw, body, 10, cr, seed=length + sf)
                self.assertIsNotNone(h, (sf, bw, cr, length))
                self.assertEqual((h["sender"], h["receiver"], h["packet"], h["hops"], h["relay"], h["heard"]),
                                 ("!a1b2c3d4", "everyone", 0x1234, 1, 0x5D, "relay …5d"))

    def test_weak_and_drifting(self):
        for length, snr in ((60, -12), (196, -9)):
            body = header(0xA1B2C3D4) + bytes(length - 16)
            for ppm in (-20, 0, 20):
                got = [self.packet(11, 250_000, body, snr, ppm=ppm, seed=s) for s in range(4)]
                self.assertGreaterEqual(sum(h is not None and h["sender"] == "!a1b2c3d4" for h in got), 3, (length, ppm))

    def test_damage_is_never_reported(self):
        rng = np.random.default_rng(5)
        y_len, wrong = 2 * 250_000, 0
        for _ in range(12):
            symbols = encode(header(0xA1B2C3D4) + bytes(30), 11, 250_000)
            symbols[rng.integers(8, len(symbols))] = int(rng.integers(0, 2048))
            y = noise(y_len, rng) * 0.1
            f = frame(11, 250_000, 500_000, 0x2B, preamble=16, payload=symbols)
            y[5000 : 5000 + len(f)] += f[: y_len - 5000]
            body = decode(y, 11, 250_000, 5000)
            wrong += body is not None and meshtastic(body)["sender"] != "!a1b2c3d4"
        self.assertEqual(wrong, 0)
        self.assertIsNone(decode(noise(y_len, rng), 11, 250_000, 5000))

    def test_header(self):
        self.assertIsNone(meshtastic(b"short"))
        self.assertIsNone(meshtastic(header(0)))
        self.assertIsNone(meshtastic(header(5, left=3, first=0))["hops"])     # old firmware does not say
        self.assertEqual((node(0xFFFFFFFF), node(0xABC)), ("everyone", "!00000abc"))


if __name__ == "__main__":
    unittest.main()
