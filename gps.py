#!/usr/bin/env python3
"""Read a USB GPS and log where this Pi has been (the web page does this by itself).

  ./gps.py                          look for a GPS and log to data/detections.db
  ./gps.py --device /dev/ttyUSB0    for receivers that do not say "GPS" in their USB name
"""
import argparse
import bisect
import math
import os
import re
import select
import sqlite3
import termios
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS track(
 t REAL PRIMARY KEY, lat REAL, lon REAL, speed_kmh REAL, satellites INTEGER, hdop REAL, gps_time TEXT)"""
BAUDS = (9600, 4800, 38400, 115200)
NEAR_S = 15           # a position counts for signals this close in time


def parse(line):
    """One NMEA sentence -> dict of what it says, or None if damaged or not useful."""
    m = re.fullmatch(r"\$(\w{2})(RMC|GGA),([^*]*)\*([0-9A-Fa-f]{2})", line.strip())
    if not m:
        return None
    check = 0
    for ch in line.strip()[1:-3]:
        check ^= ord(ch)
    if check != int(m[4], 16):
        return None
    f = m[3].split(",")

    def angle(value, side):
        dot = value.index(".") if "." in value else len(value)
        degrees = int(value[: dot - 2]) + float(value[dot - 2 :]) / 60
        return -degrees if side in "SW" else degrees
    try:
        if m[2] == "RMC":
            if f[1] != "A":
                return {"fix": False}
            stamp = datetime.strptime(f[8] + f[0][:6], "%d%m%y%H%M%S").replace(tzinfo=timezone.utc)
            return {"fix": True, "lat": angle(f[2], f[3]), "lon": angle(f[4], f[5]),
                    "speed_kmh": float(f[6] or 0) * 1.852, "gps_time": stamp}
        return {"satellites": int(f[6] or 0), "hdop": float(f[7]) if f[7] else None}
    except (ValueError, IndexError):
        return None


def metres(lat1, lon1, lat2, lon2):
    """Flat-earth distance, plenty for a few kilometres."""
    return math.hypot((lat2 - lat1) * 111_320, (lon2 - lon1) * 111_320 * math.cos(math.radians(lat1)))


def find_device():
    for p in sorted(Path("/dev/serial/by-id").glob("*")):
        if re.search(r"gps|gnss|u-?blox", p.name, re.I):
            return str(p)
    return None


class Gps:
    """Background reader; .now() is the current position."""

    def __init__(self, database, device=None):
        self.database, self.device = database, device
        self.state, self.seen, self.saved, self.offset = {}, 0.0, None, None
        self.status = "no GPS found"
        self.stopping = threading.Event()

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()
        return self

    def run(self):
        tries = 0
        while not self.stopping.is_set():
            path = self.device or find_device()
            if not path or not os.path.exists(path):
                self.status = "no GPS found"
            else:
                try:
                    self.read(path, BAUDS[tries % len(BAUDS)])
                except (OSError, termios.error) as e:
                    self.status = f"cannot read the GPS: {e.args[-1]}"
                tries += 1
            self.stopping.wait(2)

    def read(self, path, baud):
        fd = os.open(path, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            if os.isatty(fd):
                a = termios.tcgetattr(fd)
                speed = getattr(termios, f"B{baud}")
                a[0] = a[1] = a[3] = 0
                a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
                a[4] = a[5] = speed
                termios.tcsetattr(fd, termios.TCSANOW, a)
            self.status = "GPS found, waiting for data"
            pending, heard = b"", time.monotonic()
            while not self.stopping.is_set():
                if time.monotonic() - heard > 5:      # wrong speed, or unplugged
                    return
                if not select.select([fd], [], [], 1)[0]:
                    continue
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    continue
                if not chunk:
                    return
                *lines, pending = (pending + chunk)[-8192:].split(b"\n")
                for line in lines:
                    got = parse(line.decode("ascii", "replace"))
                    if got is not None:
                        heard = time.monotonic()
                        self.update(got)
        finally:
            os.close(fd)

    def update(self, got, now=None):
        now = now or time.time()
        if "fix" not in got:
            self.state.update(got)
            return
        if not got["fix"]:
            self.status = "searching for satellites"
            return
        self.state = {**self.state, **got}
        self.seen, self.status = now, "position known"
        self.offset = got["gps_time"].timestamp() - now
        last = self.saved
        moved = last and metres(last[1], last[2], got["lat"], got["lon"])
        if last and not (moved > 2 and now - last[0] >= 1) and now - last[0] < 10:
            return                                    # standing still: one point per 10 s is enough
        self.saved = (now, got["lat"], got["lon"])
        db = sqlite3.connect(self.database, timeout=20)
        try:
            db.execute(SCHEMA)
            db.execute("INSERT OR REPLACE INTO track VALUES(?,?,?,?,?,?,?)",
                       (now, got["lat"], got["lon"], round(got["speed_kmh"], 1), self.state.get("satellites"),
                        self.state.get("hdop"), got["gps_time"].isoformat()))
            db.commit()
        except sqlite3.OperationalError as e:         # never stop reading because the disk is busy
            self.status = f"cannot save the position: {e}"
        finally:
            db.close()

    def now(self):
        """(lat, lon), or None without a fix in the last 10 s."""
        if time.time() - self.seen > 10:
            return None
        return self.state["lat"], self.state["lon"]

    def summary(self):
        here = self.now()
        status = self.status if here or self.status != "position known" else "position lost"
        return {"status": status, "position": here, "satellites": self.state.get("satellites"),
                "hdop": self.state.get("hdop"),
                "clock_off_s": round(self.offset) if here and abs(self.offset) > 3 else None}


class Track:
    """Look up where we were, from [(t, lat, lon), ...] in time order."""

    def __init__(self, points):
        self.points, self.times = points, [p[0] for p in points]

    def at(self, t):
        i = bisect.bisect(self.times, t)
        near = [p for p in self.points[max(0, i - 1) : i + 1] if abs(p[0] - t) <= NEAR_S]
        if len(near) == 2 and near[1][0] > near[0][0]:
            (t0, a0, o0), (t1, a1, o1) = near
            k = (t - t0) / (t1 - t0)
            return a0 + k * (a1 - a0), o0 + k * (o1 - o0)
        return near[0][1:] if near else None


def main():
    from monitor import DATA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device")
    ap.add_argument("--data", type=Path, default=DATA)
    a = ap.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    gps, last = Gps(a.data / "detections.db", a.device).start(), None
    try:
        while True:
            s = gps.summary()
            line = f"{s['status']}  " + ("{:.5f}, {:.5f}".format(*s["position"]) if s["position"] else "")
            if line != last:
                print(line, flush=True)
            last = line
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
