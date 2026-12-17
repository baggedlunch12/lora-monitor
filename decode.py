"""Read the bytes of a LoRa packet, and who sent it if it is Meshtastic.

Only the Meshtastic header is used: the sender's and receiver's node numbers, which are sent
unencrypted. Message contents are neither decrypted nor kept.
"""
import numpy as np
from scipy.fft import fft
from lora_dsp import upchirp

EVERYONE = 0xFFFFFFFF


def whitening(n):
    out, s = np.empty(n, np.uint8), 0xFF
    for i in range(n):
        out[i] = s
        s = (s << 1) & 0xFF | ((s >> 7) ^ (s >> 5) ^ (s >> 4) ^ (s >> 3)) & 1
    return out


def crc16(data):
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (crc << 1 ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    return crc


def nibbles(values, bits, cr):
    """One interleaved block of 4+cr symbols to its nibbles, fixing one bad bit each if cr > 2."""
    gray = values ^ (values >> 1)
    grid = (gray[:, None] >> np.arange(bits - 1, -1, -1)) & 1          # symbol, bit (highest first)
    words = np.empty((bits, 4 + cr), int)
    for i in range(4 + cr):
        words[(i - np.arange(bits) - 1) % bits, i] = grid[i]
    if cr > 2:
        c = words.T
        fault = (c[0] ^ c[1] ^ c[2] ^ c[4]) | (c[1] ^ c[2] ^ c[3] ^ c[5]) << 1 | (c[0] ^ c[1] ^ c[3] ^ c[6]) << 2
        for row, f in enumerate(fault):
            bad = {5: 0, 7: 1, 3: 2, 6: 3}.get(int(f))
            if bad is not None:
                words[row, bad] ^= 1
    return words[:, :4] @ np.array([1, 2, 4, 8])


def turn(angle):
    out = np.empty(len(angle), np.complex64)
    out.real, out.imag = np.cos(angle), np.sin(angle)
    return out


def read_symbols(y, sf, bw, start):
    """Yield the packet's symbols after the down-chirps, from IQ at twice the bandwidth.

    start: about where the preamble begins. Returns None if the packet's layout is not found.
    """
    chips, n, fine = 2**sf, 2 * 2**sf, 4
    y = np.asarray(y, np.complex64)
    up = upchirp(sf, bw, 2 * bw)
    down = up.conj()

    def peak(at, ref, pad=1):
        """Strongest tone of one symbol: (chips, possibly fractional; strength)."""
        seg = y[at : at + n]
        if at < 0 or len(seg) < n:
            return None
        f = np.abs(fft(seg * ref, n * pad))
        f = f[: chips * pad] + f[-chips * pad :]           # the two halves of a split chirp
        k = int(f.argmax())
        a, b, c = f[k - 1], f[k], f[(k + 1) % len(f)]
        return (k + (a - c) / (2 * (a - 2 * b + c) or 1)) / pad, float(b)      # between the points

    def near(v):                                           # to -chips/2 .. chips/2
        return (v + chips / 2) % chips - chips / 2
    rows = []
    for k in range(40):                                    # preamble, sync word, two down-chirps
        a, b = peak(start + k * n, down, fine), peak(start + k * n, up, fine)
        if a is None:
            return None
        rows.append((a, b))
        if k >= 7 and all(rows[j][1][1] > 1.3 * rows[j][0][1] for j in (k - 1, k)):
            break
    else:
        return None
    # A down-chirp window pair was found, perhaps straddling the edges by part of a symbol.
    tones = np.array([r[0][0] for r in rows[1 : k - 4]])
    up_at = tones[0] + np.median([near(t - tones[0]) for t in tones])
    best = max((k - 1, k), key=lambda j: rows[j][1][1])
    down_at = rows[best][1][0]
    cfo = near(up_at + down_at) / 2                        # chips; the clip is already centred
    late = near(up_at - cfo)                               # chips by which windows start late
    # Take the frequency error out of each symbol as it is read; the phase between symbols is not used.
    down = (down * np.exp(-2j * np.pi * cfo / n * np.arange(n))).astype(np.complex64)
    up = (up * np.exp(-2j * np.pi * cfo / n * np.arange(n))).astype(np.complex64)
    first = start + (k - 1) * n - round(late * 2)
    # The first down-chirp is where down-chirps start to win, now that windows line up.
    for j in (-1, 0, 1):
        a, b = peak(first + j * n, down), peak(first + j * n, up)
        if a and b[1] > 1.3 * a[1]:
            first += j * n
            break
    at = first + round(2.25 * n)
    # What is left of the timing and frequency error, and how fast it grows: clocks differ slightly,
    # so the tones slide over a long packet. The preamble's tones should all be 0.
    when, off = [], []
    for j in range(-3, -19, -1):
        if (p := peak(first + j * n, down, fine)) and abs(near(p[0])) < 1.5:
            when.append(j - 2.25)
            off.append(near(p[0]))
    if len(off) < 4:
        return None
    middle = np.mean(when)
    slope = float(np.polyfit(when, off, 1)[0]) if len(off) > 5 else 0.0
    begin = float(np.mean(off)) - slope * middle

    def symbols():
        drift, speed, k = begin, slope, 0
        ramp = np.arange(n, dtype=np.float32) * np.float32(-2 * np.pi / n)
        while len(seg := y[at + k * n : at + (k + 1) * n]) == n:
            f = np.abs(fft(seg * down * turn(ramp * np.float32(drift)), n * fine))
            f = f[: chips * fine] + f[-chips * fine :]
            value = int(f[::fine].argmax())                # with the slide removed, tones sit on whole steps
            yield value
            spot = f[np.arange(value * fine - fine // 2, value * fine + fine // 2 + 1) % len(f)] ** 4
            error = float(spot @ np.arange(-(fine // 2), fine // 2 + 1) / spot.sum() / fine)
            speed += 0.005 * error
            drift += speed + 0.15 * error
            k += 1
    return symbols()


def decode(y, sf, bw, start):
    """Bytes of the packet in y (IQ at twice the bandwidth), or None if they fail the checksum."""
    symbols = read_symbols(y, sf, bw, start)
    if symbols is None or sf < 7:
        return None

    def block(bits, cr):
        values = [v for _, v in zip(range(4 + cr), symbols)]
        if len(values) < 4 + cr:
            return None
        v = (np.array(values) - 1) % 2**sf
        return nibbles(v >> (sf - bits), bits, cr)
    head = block(sf - 2, 4)
    if head is None:
        return None
    length, cr, has_crc = int(head[0] << 4 | head[1]), int(head[2] >> 1), head[2] & 1
    a, b, c = (int(v) for v in head[:3])
    bit = lambda v, i: v >> i & 1
    check = ((bit(a, 3) ^ bit(a, 2) ^ bit(a, 1) ^ bit(a, 0)) << 4
             | (bit(a, 3) ^ bit(b, 3) ^ bit(b, 2) ^ bit(b, 1) ^ bit(c, 0)) << 3
             | (bit(a, 2) ^ bit(b, 3) ^ bit(b, 0) ^ bit(c, 3) ^ bit(c, 1)) << 2
             | (bit(a, 1) ^ bit(b, 2) ^ bit(b, 0) ^ bit(c, 2) ^ bit(c, 1) ^ bit(c, 0)) << 1
             | (bit(a, 0) ^ bit(b, 1) ^ bit(c, 3) ^ bit(c, 2) ^ bit(c, 1) ^ bit(c, 0)))
    if check != ((head[3] & 1) << 4 | head[4]) or not 1 <= cr <= 4 or not has_crc or not length:
        return None
    slow = 2**sf / bw > 0.016                              # long symbols carry two bits fewer
    data = list(head[5:])
    while len(data) < 2 * (length + 2):
        more = block(sf - 2 if slow else sf, cr)
        if more is None:
            return None
        data.extend(more)
    data = np.array(data[: 2 * (length + 2)], int)
    raw = (data[1::2] << 4 | data[::2]).astype(np.uint8)
    body = bytes(raw[:length] ^ whitening(length))
    if length < 2 or crc16(body[:-2]) ^ body[-1] ^ body[-2] << 8 != int(raw[length]) | int(raw[length + 1]) << 8:
        return None
    return body


def meshtastic(body):
    """Who sent a packet, to whom, and how it got here, from its unencrypted header.

    hops: times it was repeated. relay: last byte of the number of the node that sent this copy,
    which is the one whose signal was received (0 if its firmware does not say).
    """
    if not body or len(body) < 16:
        return None
    to, sender, number = (int.from_bytes(body[i : i + 4], "little") for i in (0, 4, 8))
    if sender in (0, EVERYONE):
        return None
    left, first = body[12] & 7, body[12] >> 5
    return {"sender": sender, "receiver": to, "packet": number,
            "hops": first - left if first >= left and first else None, "relay": body[15]}


def node(number):
    """A node number as Meshtastic shows it."""
    return "everyone" if number == EVERYONE else f"!{number:08x}"
