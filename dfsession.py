"""What the DF page is doing: strengths measured from this spot, saved bearings, the location.

With a KrakenSDR array, bearings come from df.py directly, relative to the array, which is mounted facing
forward. A compass that turns with it (the phone app) makes them true bearings.
"""
import json
from pathlib import Path
import math
import random
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timezone
from df import fit_bearing, locate, pattern
from protocols import summary
from doa import combine
from gps import SCHEMA as TRACK_SCHEMA, Track

CLEAR_DB = 5.0         # bearings under this quality are often noise or reflections: shown faint, not used

SCHEMA = """CREATE TABLE IF NOT EXISTS df_samples(
 id INTEGER PRIMARY KEY, t REAL, spot INTEGER, target TEXT, direction REAL, strength REAL);
CREATE TABLE IF NOT EXISTS bearings(
 id INTEGER PRIMARY KEY, t REAL, spot INTEGER, target TEXT, lat REAL, lon REAL, bearing REAL, spread REAL)"""


class DfSession:
    def __init__(self, path, gps, array=None):
        self.path, self.gps, self.lock = path, gps, threading.RLock()
        self.array = array                         # {"shape", "size"} for a KrakenSDR array, else None
        self.target = self.armed = self.manual = self.message = None
        self.headings = deque(maxlen=1200)         # (time, true degrees), when a compass reports them
        self.reset_live()
        self.spot = 1 + max((r["n"] or 0 for r in self.rows("SELECT max(spot) n FROM df_samples")), default=0)

    def reset_live(self):
        self.live, self.levels, self.packets = None, deque(maxlen=120), deque(maxlen=30)
        self.look = self.calibration = None
        self.doa = deque(maxlen=300)               # bearings heard at this spot, relative to the array
        self.since = time.time()                   # ones heard before this belong elsewhere
        self.only = None                           # a node to take bearings from, or None for all

    def rows(self, sql, args=()):
        if not self.path.exists():
            return []
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in db.execute(sql, args)]
        except sqlite3.OperationalError as e:
            if "no such table" in str(e) or "no such column" in str(e):
                return []
            raise
        finally:
            db.close()

    def write(self, sql, args=()):
        db = sqlite3.connect(self.path, timeout=20)
        try:
            db.executescript(SCHEMA)
            n = db.execute(sql, args).rowcount
            db.commit()
            return n
        finally:
            db.close()

    @property
    def key(self):
        t = self.target
        return t and "{:.3f}/{:g}/{}".format(t["freq"], t["bw"], t["sf"] or "-")

    def begin(self, freq, bw, sf, gain):
        with self.lock:
            old = self.key
            self.target = {"freq": freq, "bw": bw, "sf": sf, "gain": gain}
            self.armed = self.message = None
            self.reset_live()
            if old and old != self.key:
                self.spot += 1

    def event(self, e):
        """One report from df.py."""
        with self.lock:
            self.live = {k: e[k] for k in ("t", "level", "peak", "clipped", "gain")}
            self.levels.append((e["t"], e["peak"]))
            self.packets.extend({**p, "clipped": e["clipped"]} for p in e["packets"])
            if "doa" in e:
                self.look = e["doa"] or self.look
                self.calibration = e.get("array")
                for b in e.get("bearings", []):
                    if b["t"] >= self.since:
                        facing = self.heading_at(b["t"])
                        self.doa.append(b if facing is None else {**b, "heading": facing})
            # A packet is decoded once it ends, after its bearing: label both with who sent the copy heard.
            for d in e.get("decoded", []):
                for b in (*self.packets, *self.doa):
                    if abs(b["t"] - d["t"]) < 0.002:
                        b.update(node=d.get("heard"), summary=d.get("summary"))
            if not self.armed:
                return
            since = self.armed["t"]
            if self.target["sf"]:
                heard = [p["strength"] for p in e["packets"] if p["t"] >= since]
            else:                                  # no packets to wait for: the loudest moment in 2 s
                recent = [p for t, p in self.levels if t - 0.5 >= since]
                heard = [max(recent)] if len(recent) >= 4 else []
            if not heard:
                return
            direction, self.armed = self.armed["direction"], None
            if e["clipped"]:
                self.message = "Too strong to measure. Lower the gain and try again."
                return
            self.message = None
            self.write("INSERT INTO df_samples(t,spot,target,direction,strength) VALUES(?,?,?,?,?)",
                       (time.time(), self.spot, self.key, direction, max(heard)))

    def measure(self, direction):
        """Use the next packet as the strength in this (true) direction."""
        if not self.live or time.time() - self.live["t"] > 5:
            raise ValueError("not receiving yet")
        with self.lock:
            self.armed, self.message = {"direction": direction % 360, "t": time.time()}, None

    def position(self):
        if self.manual:
            return self.manual
        return self.gps.now() if self.gps else None

    def new_spot(self, manual=None):
        with self.lock:
            self.spot += 1
            self.armed = self.message = None
            self.manual = manual
            self.doa.clear()
            self.since = time.time()

    def samples(self):
        return self.rows("SELECT id, direction, strength FROM df_samples WHERE spot=? AND target=? ORDER BY id",
                         (self.spot, self.key))

    def follow_only(self, node):
        """Take bearings only from packets this node transmitted (None: from all)."""
        with self.lock:
            self.only = node or None

    def chosen(self):
        return [b for b in self.doa if not self.only or b.get("node") == self.only]

    def turned(self, heading):
        """Which way the array faces now (true degrees), from a compass that turns with it."""
        with self.lock:
            self.headings.append((time.time(), heading % 360))

    def heading_at(self, t, within=1.0):
        near = min(self.headings, key=lambda h: abs(h[0] - t), default=None)
        return near[1] if near and abs(near[0] - t) <= within else None

    def lob(self):
        """The newest clear bearing: the line of bearing to show."""
        return next((b for b in reversed(self.chosen()) if b["quality"] >= CLEAR_DB), None)

    def clear_doa(self):
        with self.lock:
            self.doa.clear()
            self.since = time.time()

    def estimate(self, heading=None):
        """With an array: the bearings heard here, in true degrees. Each is turned by the compass heading it
        was heard at; without a compass, by `heading`, using only the ones that agree with the newest, since
        the array may have turned in between."""
        if self.array:
            with self.lock:
                clear = [b for b in self.chosen() if b["quality"] >= CLEAR_DB]
            if not clear:
                return {"reason": "No clear bearing yet."}
            new = clear[-1]
            if "heading" in new:
                true = [(b["bearing"] + b["heading"]) % 360 for b in clear if "heading" in b]
            elif heading is None:
                return {"reason": "Set which way you are facing."}
            else:
                true = [(b["bearing"] + heading) % 360 for b in clear if "heading" not in b
                        and abs((b["bearing"] - new["bearing"] + 180) % 360 - 180) <= 20]
            if len(true) < 3:                      # too few to judge the scatter: say so with a wide spread
                return {"bearing": round(true[-1], 2), "spread": 15, "count": 1, "left_out": len(true) - 1}
            return combine(true)
        s = self.samples()
        return fit_bearing([r["direction"] for r in s], [r["strength"] for r in s])

    def save(self, heading=None):
        fit = self.estimate(heading)
        if "bearing" not in fit:
            raise ValueError(fit["reason"])
        lat, lon = self.position() or (None, None)
        with self.lock:                            # one bearing per spot: saving again replaces it
            self.write("DELETE FROM bearings WHERE spot=? AND target=?", (self.spot, self.key))
            self.write("INSERT INTO bearings(t,spot,target,lat,lon,bearing,spread) VALUES(?,?,?,?,?,?,?)",
                       (time.time(), self.spot, self.key, lat, lon, fit["bearing"], fit["spread"]))

    def forget(self, table, number):
        table = {"sample": "df_samples", "bearing": "bearings"}[table]
        self.write(f"DELETE FROM {table} WHERE id=?", (number,))

    def state(self, heading=None):
        with self.lock:
            s = self.samples()
            return {"target": self.target, "live": self.live, "now": time.time(), "spot": self.spot,
                    "packets": list(self.packets), "armed": self.armed, "message": self.message,
                    "samples": s, "estimate": self.estimate(heading),
                    "array": self.array, "look": self.look, "calibration": self.calibration,
                    "doa": self.chosen()[-100:], "only": self.only, "lob": self.lob(),
                    "heading": self.heading_at(time.time(), 3),
                    "position": self.position(), "manual": bool(self.manual),
                    "gps": self.gps.summary() if self.gps else None}

    def map(self):
        bearings = self.rows("SELECT * FROM bearings WHERE target=? ORDER BY t", (self.key,))
        placed = [b for b in bearings if b["lat"] is not None]
        heard = []
        if self.target:
            f, bw = self.target["freq"] * 1e6, self.target["bw"] * 1e3
            packets = self.rows("SELECT time, power_dbfs - gain strength FROM detections WHERE power_dbfs IS NOT NULL "
                                "AND gain IS NOT NULL AND abs(freq_hz - ?) < ? AND abs(bw - ?) < ? AND sf IS ? "
                                "ORDER BY id DESC LIMIT 2000", (f, bw / 2, bw, bw * 0.01, self.target["sf"]))
            times = [datetime.fromisoformat(p["time"]).timestamp() for p in packets]
            if times:
                track = Track([(r["t"], r["lat"], r["lon"]) for r in self.rows(
                    "SELECT t, lat, lon FROM track WHERE t BETWEEN ? AND ? ORDER BY t", (min(times) - 20, max(times) + 20))])
                for p, t in zip(packets, times):
                    if at := track.at(t):
                        heard.append({"lat": at[0], "lon": at[1], "strength": round(p["strength"], 1)})
        return {"bearings": bearings, "heard": heard, "position": self.position(),
                "location": locate([(b["lat"], b["lon"], b["bearing"], b["spread"]) for b in placed])}


def demo_look(array, rel, freq):
    """What the array would make of a clean signal from rel degrees."""
    import numpy as np
    from doa import bearing, positions, steering
    steer = steering(positions(array["shape"], array["size"]), freq)
    a = steering(positions(array["shape"], array["size"]), freq, [rel])[0]
    b, quality, picture = bearing(np.outer(a, a.conj()) + 0.05 * np.eye(5), steer, array["shape"])
    return {"bearing": b, "quality": round(quality, 1), "snr": 12.0, "picture": picture}


class DemoWorld:
    """A pretend transmitter, GPS and radio, so the page can be practised without hardware."""
    SPOTS = [(0, 0), (420, -60), (180, 330), (-150, 260)]       # metres from the start
    HIDDEN = (260, 190)
    # Two pretend Meshtastic nodes: the hidden one, and one that reports where it is, which shows
    # how the array is checked against a known position.
    NODES = [{"node": "!d3a0b1c2", "name": "Hidden node", "short_name": "HIDE", "xy": HIDDEN, "tells": False},
             {"node": "!d3a0f00d", "name": "Hilltop relay", "short_name": "HILL", "xy": (-500, 900), "tells": True}]
    ORIGIN = (39.8283, -98.5795)

    def __init__(self, path):
        self.path, self.session, self.running, self.first = path, None, False, None
        self.gain, self.random = 50.0, random.Random(5)
        self.pointing = self.facing = 0.0          # facing: the pretend array, turning with its wearer

    def attach(self, session):
        self.session, self.first = session, session.spot
        return self

    def xy(self):
        return self.SPOTS[(self.session.spot - self.first) % len(self.SPOTS)] if self.session else self.SPOTS[0]

    def place(self, xy):
        x, y = xy
        return (self.ORIGIN[0] + y / 111_320,
                self.ORIGIN[1] + x / (111_320 * math.cos(math.radians(self.ORIGIN[0]))))

    def now(self):
        x, y = self.xy()
        return (self.ORIGIN[0] + y / 111_320,
                self.ORIGIN[1] + x / (111_320 * math.cos(math.radians(self.ORIGIN[0]))))

    def summary(self):
        return {"status": "simulated position", "position": self.now(), "satellites": 9, "hdop": 0.9, "clock_off_s": None}

    def start(self, gain):
        self.gain = gain
        if not self.running:
            self.running = True
            threading.Thread(target=self.run, daemon=True).start()

    def stop(self):
        self.running = False

    def run(self):
        tick = 0
        while self.running:
            time.sleep(0.5)
            tick += 1
            if self.session.array:
                self.facing = 70 * math.sin(tick / 16) % 360
                self.session.turned(self.facing)
            self.step(tick % 4 == 0)

    def step(self, packet):
        now, (x, y) = time.time(), self.xy()
        self.sent = getattr(self, "sent", 0) + bool(packet)
        # The reference node only with an array: a turned antenna would mix the two up.
        who = self.NODES[1] if packet and self.session.array and self.sent % 3 == 0 else self.NODES[0]
        dx, dy = who["xy"][0] - x, who["xy"][1] - y
        towards, far = math.degrees(math.atan2(dx, dy)), max(5, math.hypot(dx, dy))
        armed = self.session.armed
        pointing = armed["direction"] if armed else self.pointing
        self.pointing = pointing
        array = self.session.array
        strength = -15 - 30 * math.log10(far) + (0 if array else float(pattern(pointing - towards))) + self.random.gauss(0, 1.5)
        floor = -118 + self.random.gauss(0, 0.5)
        clipped = strength + self.gain > 0
        packets = [{"t": now - 0.05, "strength": round(strength, 1), "snr": round(strength - floor, 1),
                    "freq_hz": self.session.target["freq"] * 1e6, "network": "Meshtastic"}] if packet else []
        if packet:
            db = sqlite3.connect(self.path, timeout=20)
            try:
                db.execute(TRACK_SCHEMA)
                db.execute("INSERT OR REPLACE INTO track VALUES(?,?,?,0,9,0.9,NULL)", (now, *self.now()))
                t = self.session.target
                said = self.said(who)
                db.execute("INSERT INTO detections(time,band,freq_hz,sf,bw,snr_db,network,verified,power_dbfs,gain,"
                           "node,heard,protocol,kind,tier,hops,contents) VALUES(?,'df',?,?,?,?,'Meshtastic',1,?,?,?,?,?,?,?,0,?)",
                           (datetime.fromtimestamp(now, timezone.utc).isoformat(), t["freq"] * 1e6, t["sf"], t["bw"] * 1e3,
                            round(strength - floor, 1), strength + self.gain, self.gain, who["node"], who["node"],
                            "Meshtastic", said["kind"], "verified", json.dumps(said)))
                db.commit()
            finally:
                db.close()
        event = {"t": now, "level": round(floor, 1), "peak": round(strength if packet else floor + 1, 1),
                 "clipped": clipped, "gain": self.gain, "packets": packets}
        if array:
            rel = (towards - self.facing + self.random.gauss(0, 4)) % 360
            look = demo_look(array, rel, self.session.target["freq"] * 1e6)
            event.update(doa={**look, "t": now} if packet else None,
                         array={"calibrated": round(now) - 5, "alike": 0.97},
                         bearings=[{"t": now - 0.05, "bearing": look["bearing"], "quality": look["quality"]}] if packet else [])
            for p in packets:
                p.update(bearing=look["bearing"], quality=look["quality"])
        if packet:
            said = self.said(who)
            event["decoded"] = [{"t": now - 0.05, "summary": summary(said), **said}]
        self.session.event(event)

    def said(self, who):
        """What the pretend node's packet holds, as protocols.read would give it."""
        out = {"protocol": "Meshtastic", "tier": "verified", "sender": who["node"], "heard": who["node"], "hops": 0}
        if who["tells"]:
            lat, lon = self.place(who["xy"])
            out.update(kind="position", position={"lat": round(lat, 6), "lon": round(lon, 6)})
        elif self.sent % 2:
            out.update(kind="node info", name=who["name"], short_name=who["short_name"])
        else:
            out.update(kind="text", text="testing 1 2 3")
        return out

    @staticmethod
    def reset(path):
        db = sqlite3.connect(path, timeout=20)
        from monitor import Store
        db.executescript(SCHEMA + ";" + TRACK_SCHEMA)
        Store(Path(path).parent, 1).db.close()               # the detections table, with every column
        db.executescript("DELETE FROM df_samples; DELETE FROM bearings; DELETE FROM track; DELETE FROM detections WHERE band='df'")
        db.close()
