"""Packets made the way each mesh makes them, encrypted and signed with real keys."""
import base64
import hashlib
import hmac
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from lora_dsp import scan
from monitor import cut
from protocols import (MESHCORE_PUBLIC, MESHTASTIC_DEFAULT, Keys, meshtastic_key, read, summary, xor_all)
from synth import encode, frame, noise, place

FS = 1_000_000


# --- protobuf writing, for the tests ---
def vint(v):
    v &= (1 << 64) - 1
    out = b""
    while True:
        out += bytes([v & 0x7F | (0x80 if v > 0x7F else 0)])
        v >>= 7
        if not v:
            return out


def pb(*items):
    """items: (field, kind, value) with kind v (varint), b (bytes), f (4 bytes)."""
    out = b""
    for n, kind, v in items:
        if kind == "v":
            out += vint(n << 3) + vint(v)
        elif kind == "b":
            out += vint(n << 3 | 2) + vint(len(v)) + v
        else:
            out += vint(n << 3 | 5) + v
    return out


def mesh_packet(port, payload, sender=0x1234ABCD, to=0xFFFFFFFF, number=0x55AA0102, key=MESHTASTIC_DEFAULT,
                channel="LongFast", left=3, first=3, relay=0xCD):
    data = pb((1, "v", port), (2, "b", payload))
    nonce = struct.pack("<QI", number, sender) + bytes(4)
    if key:
        data = Cipher(algorithms.AES(key), modes.CTR(nonce)).encryptor().update(data)
    h = xor_all(channel.encode()) ^ xor_all(key) if channel is not None else 0
    return struct.pack("<III", to, sender, number) + bytes([left | first << 5, h, 0, relay]) + data


class Meshtastic(unittest.TestCase):
    def test_text(self):
        r = read(mesh_packet(1, "hello from the hill".encode()), 0x2B)
        self.assertEqual((r["tier"], r["kind"], r["text"], r["channel"]), ("verified", "text", "hello from the hill", "LongFast"))
        self.assertEqual((r["sender"], r["hops"], r["heard"]), ("!1234abcd", 0, "!1234abcd"))
        self.assertIn("hello from the hill", summary(r))

    def test_position_node_info_telemetry(self):
        pos = pb((1, "f", struct.pack("<i", 389_123_456)), (2, "f", struct.pack("<i", -771_234_567)), (3, "v", 120),
                 (23, "v", 32))
        r = read(mesh_packet(3, pos, left=1), 0x2B)
        self.assertEqual(r["position"], {"lat": 38.9123456, "lon": -77.1234567, "alt": 120, "precision_bits": 32})
        self.assertEqual((r["hops"], r["heard"]), (2, "relay …cd"))
        user = pb((1, "b", b"!1234abcd"), (2, "b", "Ridge Relay".encode()), (3, "b", b"RR"), (5, "v", 43), (7, "v", 2))
        r = read(mesh_packet(4, user), 0x2B)
        self.assertEqual((r["kind"], r["name"], r["short_name"], r["hardware"], r["role"]),
                         ("node info", "Ridge Relay", "RR", 43, "router"))
        dev = pb((1, "v", 87), (2, "f", struct.pack("<f", 4.1)), (3, "f", struct.pack("<f", 12.5)))
        r = read(mesh_packet(67, pb((1, "f", bytes(4)), (2, "b", dev))), 0x2B)
        self.assertEqual(r["device"], {"battery": 87, "voltage": 4.1, "channel_util": 12.5})

    def test_other_presets_and_own_keys(self):
        r = read(mesh_packet(1, b"slow", channel="LongSlow"), 0x2B)
        self.assertEqual((r["tier"], r["channel"]), ("verified", "LongSlow"))
        secret = bytes(range(32))
        packet = mesh_packet(1, b"team only", key=secret, channel="Team")
        self.assertEqual(read(packet, 0x2B)["tier"], "header")             # no key: header only
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "keys.json"
            path.write_text(json.dumps({"meshtastic": [{"name": "Team", "psk": base64.b64encode(secret).decode()}]}))
            r = read(packet, 0x2B, Keys(path))
            self.assertEqual((r["text"], r["channel"]), ("team only", "Team"))
            path.write_text(json.dumps({"contents": False}))
            r = read(mesh_packet(1, b"hello"), 0x2B, Keys(path))
            self.assertEqual((r["tier"], r["sender"]), ("header", "!1234abcd"))
            self.assertNotIn("text", r)
        self.assertEqual(meshtastic_key(b"\x02")[-1], MESHTASTIC_DEFAULT[-1] + 1)
        self.assertEqual(meshtastic_key(b"\x00"), b"")

    def test_direct_message_stays_closed(self):
        r = read(mesh_packet(1, b"x" * 40, to=0x0BADF00D, channel=None, key=bytes(range(16))), 0x2B)
        self.assertEqual((r["tier"], r["receiver"]), ("header", "!0badf00d"))
        self.assertIn("direct message", r["kind"])

    def test_garbage_is_not_verified(self):
        rng = np.random.default_rng(1)
        verified = 0
        for _ in range(2000):
            body = struct.pack("<III", 0xFFFFFFFF, 0x1234, int(rng.integers(1 << 32))) + bytes([3, 8, 0, 0]) + rng.bytes(30)
            verified += read(body, 0x2B)["tier"] == "verified"
        self.assertLess(verified, 20)          # random bytes only rarely pass as a valid message


class MeshCore(unittest.TestCase):
    def advert(self, name="Hilltop", lat=38.5, lon=-77.25, path=b"", role=2):
        k = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
        pub = k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        stamp = struct.pack("<I", 1_765_000_000)
        app = bytes([role | 0x10 | 0x80]) + struct.pack("<ii", round(lat * 1e6), round(lon * 1e6)) + name.encode()
        payload = pub + stamp + k.sign(pub + stamp + app) + app
        return bytes([1 | 4 << 2, len(path)]) + path + payload, pub

    def test_advert(self):
        body, pub = self.advert(path=bytes([0x3A, 0x7F]))
        r = read(body, 0x12)
        self.assertEqual((r["tier"], r["kind"], r["name"], r["role"]), ("verified", "advert", "Hilltop", "repeater"))
        self.assertEqual(r["position"], {"lat": 38.5, "lon": -77.25})
        self.assertEqual((r["sender"], r["path"], r["heard"]), (pub.hex()[:12], ["3a", "7f"], "repeater 7f"))
        body, _ = self.advert()
        self.assertEqual(read(body, 0x12)["heard"], pub.hex()[:12])            # straight from the node
        bad = bytearray(body)
        bad[-1] ^= 1                                                            # name changed: signature fails
        self.assertEqual(read(bytes(bad), 0x12)["tier"], "candidate")

    def test_public_channel(self):
        plain = struct.pack("<I", 1_765_000_000) + b"\0" + "Sam: meet at the gate".encode()
        plain += bytes(-len(plain) % 16)
        data = Cipher(algorithms.AES(MESHCORE_PUBLIC), modes.ECB()).encryptor().update(plain)
        mac = hmac.new(MESHCORE_PUBLIC.ljust(32, b"\0"), data, hashlib.sha256).digest()[:2]
        body = bytes([1 | 5 << 2, 1, 0x42, hashlib.sha256(MESHCORE_PUBLIC).digest()[0]]) + mac + data
        r = read(body, 0x12)
        self.assertEqual((r["tier"], r["channel"], r["name"], r["text"]), ("verified", "Public", "Sam", "meet at the gate"))
        broken = body[:4] + bytes([body[4] ^ 1]) + body[5:]
        self.assertEqual(read(broken, 0x12)["tier"], "candidate")


class LoRaWAN(unittest.TestCase):
    def test_uplink_and_join(self):
        up = bytes([0x40]) + struct.pack("<IBH", 0x260B1234, 0x80, 77) + bytes([10]) + bytes(12) + bytes(4)
        r = read(up, 0x34)
        self.assertEqual((r["kind"], r["sender"], r["count"], r["port"], r["payload_bytes"]),
                         ("uplink", "260b1234", 77, 10, 12))
        join = bytes([0x00]) + bytes(range(8)) + bytes(range(8, 16)) + bytes(6)
        r = read(join, 0x34)
        self.assertEqual((r["kind"], r["device_eui"]), ("join request", "0f0e0d0c0b0a0908"))


class OverTheAir(unittest.TestCase):
    def test_encrypted_text_through_the_receiver(self):
        rng = np.random.default_rng(3)
        body = mesh_packet(1, "radio check".encode())
        f = frame(11, 250_000, FS, 0x2B, preamble=16, payload=encode(body, 11, 250_000), rng=rng)
        x = noise(len(f) + FS, rng)
        place(x, f, 100_000, 1500, 0, 250_000, FS)
        d = scan(x, [(11, 250_000)], FS)[0]
        cut(x, d, FS, 4)
        self.assertEqual((d.body, d.header["text"]), (body, "radio check"))


if __name__ == "__main__":
    unittest.main()
