"""Every node heard, from the packets in the database: who it is, where it says it is, how it was heard."""
import json
import math
import sqlite3


def table(path, limit=20000):
    """[{node, protocol, name, short_name, hardware, role, position, position_time, battery, voltage,
         packets, last, best_snr (heard direct), direct, freq_hz, sf, bw (of its latest packet)}] newest first."""
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    except sqlite3.OperationalError:
        return []
    try:
        rows = db.execute("SELECT node, protocol, time, snr_db, hops, heard, contents, freq_hz, sf, bw FROM detections "
                          "WHERE node IS NOT NULL ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        db.close()
    out = {}
    for node, protocol, when, snr, hops, heard, contents, freq, sf, bw in rows:            # newest first
        n = out.setdefault(node, {"node": node, "protocol": protocol, "packets": 0, "last": when, "direct": 0,
                                  "freq_hz": freq, "sf": sf, "bw": bw})
        n["packets"] += 1
        if heard == node:
            n["direct"] += 1
            n["best_snr"] = max(n.get("best_snr", -99), snr)
        c = json.loads(contents) if contents else {}
        for k in ("name", "short_name", "hardware", "role"):
            if c.get(k) is not None and k not in n:
                n[k] = c[k]
        if c.get("position") and "position" not in n:
            n["position"], n["position_time"] = c["position"], when
        if c.get("device") and "battery" not in n:
            n.update(battery=c["device"].get("battery"), voltage=c["device"].get("voltage"))
    return list(out.values())


def bearing_to(here, there):
    """True bearing, degrees, and distance in metres, from here to there ({lat, lon} or (lat, lon))."""
    (a, b), (c, d) = ((p["lat"], p["lon"]) if isinstance(p, dict) else p[:2] for p in (here, there))
    a, b, c, d = map(math.radians, (a, b, c, d))
    y = math.sin(d - b) * math.cos(c)
    x = math.cos(a) * math.sin(c) - math.sin(a) * math.cos(c) * math.cos(d - b)
    h = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
    return math.degrees(math.atan2(y, x)) % 360, 2 * 6_371_000 * math.asin(math.sqrt(h))
