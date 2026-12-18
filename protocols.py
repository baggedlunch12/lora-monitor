"""What is inside a LoRa packet: Meshtastic, MeshCore and LoRaWAN.

read(body, sync) takes a packet's bytes (after decode.decode has checked its CRC) and returns a dict:
  protocol   "Meshtastic", "MeshCore", "LoRaWAN" or None
  kind       what sort of packet, in words ("text", "position", "advert", "uplink", ...)
  tier       "verified": a key or signature proves it (a Meshtastic payload that decrypts to a valid
             message, a MeshCore advert's signature, a MeshCore channel message's MAC);
             "header": the header reads correctly but the contents are encrypted for someone else;
             "candidate": the structure fits, nothing proves it
  sender     who made the packet (Meshtastic node number, MeshCore public key prefix, LoRaWAN DevAddr)
  heard      who transmitted this copy, the one a bearing points at: the sender itself, a relay, or
             None when it cannot be told (Meshtastic gives only the last byte of a relay's number)
  ...        and whatever the contents say: text, position {lat, lon, alt}, name, battery, ...

Keys: the public defaults of both meshes are built in, like any device that joins them. More go in
data/keys.json:
  {"meshtastic": [{"name": "MyChannel", "psk": "<base64>"}], "meshcore": [{"name": "Team", "key": "<base64>"}]}
With "contents": false in that file, nothing is decrypted: only headers are read.

Formats follow the projects' published documentation and protobuf definitions.
"""
import base64
import hashlib
import hmac
import json
import struct
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

EVERYONE = 0xFFFFFFFF
MESHTASTIC_DEFAULT = base64.b64decode("1PG7OiApB1nwvP+rz05pAQ==")      # what psk "AQ==" stands for
MESHCORE_PUBLIC = base64.b64decode("izOH6cXN6mrJ5e26oRXNcg==")
# The default channel takes its name from the modem preset.
PRESET_NAMES = ["LongFast", "LongSlow", "LongModerate", "LongTurbo", "MediumFast", "MediumSlow",
                "ShortFast", "ShortSlow", "ShortTurbo"]


# --- protobuf, just enough to read Meshtastic's messages ------------------------------------------

def varint(b, i):
    v = shift = 0
    while True:
        if i >= len(b) or shift > 63:
            raise ValueError("bad varint")
        v |= (b[i] & 0x7F) << shift
        i += 1
        if b[i - 1] < 0x80:
            return v, i
        shift += 7


def fields(b):
    """{field number: [values]} of a protobuf message; raises ValueError if b is not one."""
    out, i = {}, 0
    while i < len(b):
        key, i = varint(b, i)
        number, wire = key >> 3, key & 7
        if number == 0:
            raise ValueError("field 0")
        if wire == 0:
            v, i = varint(b, i)
        elif wire == 1:
            v, i = b[i : i + 8], i + 8
        elif wire == 2:
            n, i = varint(b, i)
            v, i = b[i : i + n], i + n
        elif wire == 5:
            v, i = b[i : i + 4], i + 4
        else:
            raise ValueError("wire type")
        if i > len(b):
            raise ValueError("truncated")
        out.setdefault(number, []).append(v)
    return out


def one(f, n, kind="int", default=None):
    if n not in f:
        return default
    v = f[n][-1]
    if kind == "int":
        return v if isinstance(v, int) else default
    if kind == "sint":        # int32 sent as a varint: negative numbers come as 64-bit
        return v - (1 << 64) if isinstance(v, int) and v >= 1 << 63 else v
    if kind == "str":
        return v.decode("utf-8", "replace") if isinstance(v, bytes) else default
    if kind == "bytes":
        return v if isinstance(v, bytes) else default
    if kind == "u32":
        return struct.unpack("<I", v)[0] if isinstance(v, bytes) and len(v) == 4 else default
    if kind == "s32":
        return struct.unpack("<i", v)[0] if isinstance(v, bytes) and len(v) == 4 else default
    if kind == "float":
        return round(struct.unpack("<f", v)[0], 3) if isinstance(v, bytes) and len(v) == 4 else default
    raise KeyError(kind)


# --- keys ---------------------------------------------------------------------------------------

def xor_all(b):
    h = 0
    for c in b:
        h ^= c
    return h


def meshtastic_key(psk):
    """The AES key a channel's psk stands for (b"" for no encryption)."""
    if len(psk) == 1:
        return b"" if psk[0] == 0 else MESHTASTIC_DEFAULT[:-1] + bytes([(MESHTASTIC_DEFAULT[-1] + psk[0] - 1) & 0xFF])
    return psk


class Keys:
    def __init__(self, path=None):
        self.contents, self.meshtastic, self.meshcore = True, [], []
        extra = {}
        if path and Path(path).exists():
            try:
                extra = json.loads(Path(path).read_text())
            except ValueError:
                print(f"{path}: not valid JSON, so only the built-in keys are used", flush=True)
        self.contents = extra.get("contents", True) is not False
        for name in PRESET_NAMES:                                   # each preset's default channel
            self.add_meshtastic(name, MESHTASTIC_DEFAULT)
        for c in extra.get("meshtastic", []):
            self.add_meshtastic(c.get("name", ""), meshtastic_key(base64.b64decode(c["psk"])))
        self.add_meshcore("Public", MESHCORE_PUBLIC)
        for c in extra.get("meshcore", []):
            self.add_meshcore(c.get("name", ""), base64.b64decode(c["key"]))

    def add_meshtastic(self, name, key):
        self.meshtastic.append((xor_all(name.encode()) ^ xor_all(key), name, key))

    def add_meshcore(self, name, key):
        self.meshcore.append((hashlib.sha256(key).digest()[0], name, key))


KEYS = Keys(Path(__file__).resolve().parent / "data" / "keys.json")


# --- Meshtastic ---------------------------------------------------------------------------------

PORTS = {1: "text", 2: "remote hardware", 3: "position", 4: "node info", 5: "routing", 6: "admin",
         7: "text (compressed)", 8: "waypoint", 9: "audio", 10: "detection sensor", 11: "alert",
         32: "reply", 33: "IP tunnel", 34: "paxcounter", 64: "serial", 65: "store and forward",
         66: "range test", 67: "telemetry", 68: "ZPS", 69: "simulator", 70: "traceroute",
         71: "neighbour info", 72: "ATAK", 73: "map report", 74: "power stress", 76: "Reticulum tunnel",
         77: "Cayenne", 256: "private", 257: "ATAK forwarder"}
ROLES = ["client", "client (mute)", "router", "router-client", "repeater", "tracker", "sensor", "TAK",
         "client (hidden)", "lost and found", "TAK tracker", "router (late)", "client base"]
ROUTING_ERRORS = {0: "ok", 1: "no route", 2: "got a NAK", 3: "timeout", 4: "no interface", 5: "max retransmit",
                  6: "no channel", 7: "too large", 8: "no response", 9: "duty cycle limit", 32: "bad request",
                  33: "not authorised", 34: "PKI failed", 35: "unknown public key", 36: "admin bad session key",
                  37: "admin public key unauthorised", 38: "rate limited"}


def node_id(n):
    return "everyone" if n == EVERYONE else f"!{n:08x}"


def position(f, lat=1, lon=2, alt=3):
    la, lo = one(f, lat, "s32"), one(f, lon, "s32")
    if not la and not lo:
        return None
    p = {"lat": la / 1e7, "lon": lo / 1e7}
    if (a := one(f, alt, "sint")) is not None:
        p["alt"] = a
    return p


def meshtastic_port(port, payload):
    """The contents of a decrypted Meshtastic message, by its port number."""
    out = {}
    if port == 1:
        out["text"] = payload.decode("utf-8", "replace")
        return out
    f = fields(payload)
    if port == 3:
        if p := position(f):
            if bits := one(f, 23):
                p["precision_bits"] = bits
            if sats := one(f, 19):
                p["sats"] = sats
            out["position"] = p
    elif port == 4:
        out.update(name=one(f, 2, "str"), short_name=one(f, 3, "str"), id=one(f, 1, "str"),
                   hardware=one(f, 5), role=ROLES[r] if (r := one(f, 7, default=0)) < len(ROLES) else r,
                   has_public_key=bool(one(f, 8, "bytes")))
    elif port == 67:
        if 2 in f:
            m = fields(one(f, 2, "bytes") or b"")
            out["device"] = {k: v for k, v in (("battery", one(m, 1)), ("voltage", one(m, 2, "float")),
                                                ("channel_util", one(m, 3, "float")), ("air_util_tx", one(m, 4, "float")),
                                                ("uptime_s", one(m, 5))) if v is not None}
        if 3 in f:
            m = fields(one(f, 3, "bytes") or b"")
            out["environment"] = {k: v for k, v in (("temperature", one(m, 1, "float")), ("humidity", one(m, 2, "float")),
                                                     ("pressure", one(m, 3, "float"))) if v is not None}
        if not out:
            out["telemetry"] = sorted(f)
    elif port == 5:
        if 3 in f:
            out["error"] = ROUTING_ERRORS.get(one(f, 3), one(f, 3))
        else:
            out["route"] = "request" if 1 in f else "reply" if 2 in f else None
    elif port == 70:
        hops = []
        for v in f.get(1, []):
            hops += [struct.unpack("<I", v[i : i + 4])[0] for i in range(0, len(v), 4)] if isinstance(v, bytes) else []
        out["route"] = [node_id(n) for n in hops]
    elif port == 71:
        out["neighbours"] = [{"node": node_id(one(n, 1) or 0), "snr": one(n, 2, "float")}
                             for n in (fields(v) for v in f.get(4, []) if isinstance(v, bytes))]
    elif port == 73:
        out.update(name=one(f, 1, "str"), short_name=one(f, 2, "str"), firmware=one(f, 5, "str"))
        if p := position(f, 9, 10, 11):
            out["position"] = p
    elif port == 8:
        out.update(name=one(f, 6, "str"), description=one(f, 7, "str"))
        if p := position(f, 2, 3, None):
            out["waypoint"] = p
    return {k: v for k, v in out.items() if v is not None}


def meshtastic(body, keys=KEYS):
    if len(body) < 16:
        return None
    to, sender, number = struct.unpack_from("<III", body)
    flags, channel, next_hop, relay = body[12:16]
    if sender in (0, EVERYONE):
        return None
    left, first = flags & 7, flags >> 5
    hops = first - left if first >= left and first else None
    out = {"protocol": "Meshtastic", "tier": "header", "sender": node_id(sender), "receiver": node_id(to),
           "packet": number, "hops": hops, "channel_hash": channel, "relay": relay,
           "want_ack": bool(flags & 8), "via_mqtt": bool(flags & 16), "kind": "encrypted"}
    # Who sent the copy we heard: the sender if it came straight from it.
    out["heard"] = out["sender"] if hops == 0 else (f"relay …{relay:02x}" if relay else None)
    if not keys.contents:
        return out
    nonce = struct.pack("<QI", number, sender) + b"\0" * 4
    for h, name, key in keys.meshtastic:
        if h != channel:
            continue
        if key:
            data = Cipher(algorithms.AES(key), modes.CTR(nonce)).decryptor().update(body[16:])
        else:
            data = body[16:]
        try:
            f = fields(data)
            port = one(f, 1)
            if port not in PORTS or not isinstance(one(f, 2, "bytes", b""), bytes):
                continue
            out.update(tier="verified", channel=name, kind=PORTS[port], port=port,
                       **meshtastic_port(port, one(f, 2, "bytes", b"")))
            if (r := one(f, 6, "u32")) is not None:
                out["reply_to"] = r
            return out
        except (ValueError, struct.error, UnicodeError):
            continue
    if to != EVERYONE and channel == 0:
        out["kind"] = "direct message (encrypted to the receiver)"
    return out


# --- MeshCore -----------------------------------------------------------------------------------

MC_TYPES = {0: "request", 1: "response", 2: "direct message", 3: "ack", 4: "advert", 5: "channel message",
            6: "channel data", 7: "anonymous request", 8: "path", 9: "trace", 10: "multipart", 15: "custom"}
MC_ROLES = {1: "companion", 2: "repeater", 3: "room server", 4: "sensor"}
MC_ROUTES = ["flood (transport)", "flood", "direct", "direct (transport)"]


def meshcore_layouts(body):
    """Ways to split the header and path: the path's length byte has changed meaning between versions."""
    route = body[0] & 3
    i = 1 + (4 if route in (0, 3) else 0)
    if i >= len(body):
        return
    n = body[i]
    yield 1, body[i + 1 : i + 1 + n], body[i + 1 + n :]                       # n one-byte hashes
    size = (n >> 6) + 1
    if size > 1:
        count = n & 63
        yield size, body[i + 1 : i + 1 + count * size], body[i + 1 + count * size :]


def meshcore_advert(payload):
    if len(payload) < 101:
        return None
    key, stamp, sig, app = payload[:32], payload[32:36], payload[36:100], payload[100:]
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(sig, key + stamp + app)
    except (InvalidSignature, ValueError):
        return None
    flags, j = app[0], 1
    out = {"public_key": key.hex(), "sent": struct.unpack("<I", stamp)[0],
           "role": MC_ROLES.get(flags & 15, flags & 15)}
    if flags & 0x10 and len(app) >= j + 8:
        la, lo = struct.unpack_from("<ii", app, j)
        out["position"] = {"lat": la / 1e6, "lon": lo / 1e6}
        j += 8
    j += 2 * bool(flags & 0x20) + 2 * bool(flags & 0x40)
    if flags & 0x80:
        out["name"] = app[j:].split(b"\0")[0].decode("utf-8", "replace")
    return out


def meshcore_channel(payload, keys):
    if len(payload) < 3 + 16 or (len(payload) - 3) % 16:
        return None
    h, mac, data = payload[0], payload[1:3], payload[3:]
    for kh, name, key in keys.meshcore:
        if kh != h:
            continue
        secret = key.ljust(32, b"\0")
        if hmac.new(secret, data, hashlib.sha256).digest()[:2] != mac:
            continue
        plain = Cipher(algorithms.AES(key[:16]), modes.ECB()).decryptor().update(data)
        text = plain[5:].split(b"\0")[0].decode("utf-8", "replace")
        out = {"channel": name, "sent": struct.unpack("<I", plain[:4])[0]}
        who, sep, message = text.partition(": ")
        out.update({"name": who, "text": message} if sep else {"text": text})
        return out
    return None


def meshcore(body, keys=KEYS):
    if len(body) < 3 or body[0] >> 6 > 1:
        return None
    kind = (body[0] >> 2) & 15
    if kind not in MC_TYPES:
        return None
    base = {"protocol": "MeshCore", "kind": MC_TYPES[kind], "route": MC_ROUTES[body[0] & 3], "tier": "candidate"}
    best = None
    for size, path, payload in meshcore_layouts(body):
        if not payload and kind != 3:
            continue
        hops = [path[i : i + size].hex() for i in range(0, len(path), size)]
        out = {**base, "path": hops, "hops": len(hops)}
        proved = None
        if kind == 4:
            proved = meshcore_advert(payload)
            if proved:
                out["sender"] = proved["public_key"][:12]
        elif kind == 5 and keys.contents:
            proved = meshcore_channel(payload, keys)
        elif kind in (0, 1, 2, 8) and len(payload) >= 4:
            out.update(receiver=payload[:1].hex(), sender=payload[1:2].hex())
        if proved:
            out.update(tier="verified", **proved)
        # Flooded copies carry the path so far: the last hash is the repeater we heard.
        if out["route"].startswith("flood") and hops:
            out["heard"] = f"repeater {hops[-1]}"
        elif not hops and out.get("sender"):
            out["heard"] = out["sender"]
        if proved:
            return out
        best = best or out
    return best


# --- LoRaWAN ------------------------------------------------------------------------------------

LW_TYPES = ["join request", "join accept", "uplink", "downlink", "uplink (confirmed)", "downlink (confirmed)",
            "rejoin request", "proprietary"]


def lorawan(body):
    if len(body) < 12 or body[0] & 0x1C or body[0] & 3:
        return None
    kind = body[0] >> 5
    out = {"protocol": "LoRaWAN", "kind": LW_TYPES[kind], "tier": "candidate"}
    if kind == 0:
        if len(body) != 23:
            return None
        out.update(join_eui=body[1:9][::-1].hex(), device_eui=body[9:17][::-1].hex(), sender=body[9:17][::-1].hex())
    elif kind in (2, 3, 4, 5):
        if len(body) < 12:
            return None
        addr, fctrl, count = struct.unpack_from("<IBH", body, 1)
        opts = fctrl & 15
        if 8 + opts > len(body) - 4:
            return None
        out.update(sender=f"{addr:08x}", count=count, adr=bool(fctrl & 0x80), ack=bool(fctrl & 0x20))
        if 8 + opts < len(body) - 4:
            out["port"] = body[8 + opts]
            out["payload_bytes"] = len(body) - 4 - 9 - opts
    elif kind == 7:
        out["bytes"] = len(body)
    else:
        return out
    if kind in (0, 2, 4):
        out["heard"] = out["sender"]
    return out


# --- all of them --------------------------------------------------------------------------------

def read(body, sync=None, keys=KEYS):
    """What a packet holds, by its sync word first, then by what fits."""
    if not body:
        return None
    tries = {0x2B: [meshtastic], 0x34: [lorawan], 0x12: [meshcore, lorawan]}.get(sync, [meshtastic, meshcore, lorawan])
    for f in tries:
        try:
            got = f(body, keys) if f is not lorawan else f(body)
        except (ValueError, struct.error, IndexError):
            got = None
        if got:
            return got
    return {"protocol": None, "kind": "unknown", "tier": "candidate", "bytes": len(body)}


def summary(r):
    """One line for a person to read."""
    if not r:
        return ""
    parts = [r.get("kind", "")]
    if "text" in r:
        parts.append(f"“{r['text']}”")
    if "name" in r:
        parts.append(r["name"] + (f" ({r['short_name']})" if r.get("short_name") else ""))
    if p := r.get("position") or r.get("waypoint"):
        parts.append(f"{p['lat']:.5f}, {p['lon']:.5f}" + (f", {p['alt']} m" if "alt" in p else ""))
    if d := r.get("device"):
        parts.append(", ".join(f"{k.replace('_', ' ')} {v}" for k, v in d.items()))
    if e := r.get("environment"):
        parts.append(", ".join(f"{k} {v}" for k, v in e.items()))
    if "route" in r and isinstance(r["route"], list):
        parts.append(" → ".join(r["route"]) or "direct")
    if "error" in r:
        parts.append(str(r["error"]))
    if "neighbours" in r:
        parts.append(f"{len(r['neighbours'])} neighbours")
    if r.get("protocol") == "LoRaWAN" and "count" in r:
        parts.append(f"frame {r['count']}" + (f", port {r['port']}" if "port" in r else ""))
    return " · ".join(p for p in parts if p)
