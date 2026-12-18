#!/usr/bin/env python3
"""Web page for SilentVane: start and stop it, browse signals, label recordings.

  ./web.py            this computer only, http://localhost:9393
  ./web.py --lan      also from other devices on your network (there is no password)
  ./web.py --demo     try it with simulated signals, kept apart from real ones
  ./web.py --gps /dev/ttyUSB0    if the GPS is not found by itself
  ./web.py --radio kraken        use a KrakenSDR instead of the B205mini (also rtlsdr, hackrf)
  ./web.py --radio kraken --array circle --size 0.1    its five antennas in a 10 cm circle, for DF
"""
import argparse
import base64
import ipaddress
import json
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
from collections import deque
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import numpy as np
import protocols
from scipy.fft import fft
from df import MAX_KHZ
from dfsession import DemoWorld, DfSession
from gps import Gps
from monitor import BANDS, DATA, LOW, RADIO_HELP, RADIO_NAMES, RADIOS, STEP, Store, limits
from doa import ambiguous
from survey import RANGES, parse_range

HERE = Path(__file__).resolve().parent
LABELS = ("fsk", "ook", "wifi/bluetooth", "cellular", "carrier", "other", "noise", "lora")


def number(req, name, low, high):
    value = float(req[name])
    if not low <= value <= high:                  # also catches "nan"
        raise ValueError(f"{name} must be {low:g} to {high:g}")
    return value


class Collector:
    """Runs monitor.py, survey.py or df.py, one at a time."""

    def __init__(self, data, session, radio="b205", array=None):
        self.session, self.radio, self.array = session, radio, array
        self.data, self.proc, self.mode, self.since = data, None, None, None
        self.log, self.lock = deque(maxlen=200), threading.Lock()
        self.spectra, self.count = [], 0           # the newest spectra, and how many there have been

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, req):
        gain = gain_from(req, self.radio)
        (low, high), _, _ = limits(self.radio)
        target = None
        if req.get("mode") == "monitor":
            args, mode = ["monitor.py"], "monitoring all bands"
            if req.get("band"):
                if req["band"] not in BANDS:
                    raise ValueError("unknown band")
                args += ["--band", req["band"]]
                mode = f"monitoring {req['band']}"
        elif req.get("mode") == "survey":
            text = str(req.get("range") or "915")
            parse_range(text, self.radio)
            args, mode = ["survey.py", "--range", text], f"sweeping {text} MHz"
            if text in RANGES:
                mode = "sweeping {:g}–{:g} MHz".format(*RANGES[text])
            if req.get("fast"):
                args.append("--fast")
                mode += " (fast)"
        elif req.get("mode") == "df":
            target = df_target(req, self.radio, self.array)
            args = ["df.py", "--freq", str(target[0]), "--bw", str(target[1])]
            args += ["--sf", str(target[2])] if target[2] else []
            if self.radio == "kraken":
                args += ["--array", self.array["shape"], "--size", str(self.array["size"])] if self.array else ["--array", "none"]
            mode = f"following {target[0]:g} MHz"
        else:
            raise ValueError("unknown mode")
        with self.lock:
            if self.running():
                raise ValueError("already running")
            self.log.clear()
            self.spectra = []
            if not target:
                args.append("--spectrum")
            if target:
                self.session.begin(*target, gain)
            self.proc = subprocess.Popen(
                [sys.executable, "-u", str(HERE / args[0]), *args[1:], "--gain", str(gain),
                 "--radio", self.radio, "--data", str(self.data)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            self.mode, self.since = mode, datetime.now(timezone.utc).isoformat()
            threading.Thread(target=self.follow, args=(self.proc,), daemon=True).start()

    def follow(self, proc):
        with proc.stdout:
            for line in proc.stdout:
                if line.startswith("@{"):
                    event = json.loads(line[1:])
                    if "spectrum" in event:
                        self.keep(event["spectrum"])
                    else:
                        self.session.event(event)
                else:
                    self.log.append(line.rstrip())
        self.log.append("stopped" if proc.wait() in (0, -signal.SIGINT) else f"ended with code {proc.returncode}")

    def keep(self, s):
        self.count += 1
        self.spectra = [*self.spectra, {"n": self.count, **s}][-360 // s["rows"]:]      # replaced whole: others read it

    def set_gain(self, gain):
        with self.lock:
            if not self.running() or not self.mode.startswith("following"):
                raise ValueError("not following a signal")
            self.proc.stdin.write(json.dumps({"gain": gain}) + "\n")
            self.proc.stdin.flush()

    def stop(self):
        with self.lock:
            if not self.running():
                return
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc.stdin.close()


def sentence(text):
    """An error message as the page shows it: first letter capital."""
    return text[:1].upper() + text[1:]


def gain_from(req, radio):
    """The gain asked for, in dB; 50 (or the radio's highest, if lower) when none is."""
    top = limits(radio)[2]
    return number({"gain": min(50, top), **req}, "gain", 0, top)


def df_target(req, radio="b205", array=None):
    sf = int(req["sf"]) if req.get("sf") else None
    if sf is not None and not 5 <= sf <= 12:
        raise ValueError("SF must be 5 to 12")
    if float(req["bw"]) > MAX_KHZ:
        raise ValueError(f"this Pi can follow at most {MAX_KHZ} kHz" + ("" if sf else
                         f": for a wider signal, use {MAX_KHZ} kHz inside it"))
    (low, high), _, _ = limits(radio)
    freq = number(req, "freq", low, high)
    if array and (why := ambiguous(array["shape"], array["size"], freq * 1e6)):
        raise ValueError(why)
    return freq, number(req, "bw", 5, MAX_KHZ), sf


VENDORS = {"b205": ("2500", "3923"),        # Ettus Research, National Instruments
           "kraken": ("0bda",),             # Realtek, maker of the RTL2832 in each channel
           "rtlsdr": ("0bda",),
           "hackrf": ("1d50",)}             # OpenMoko, whose vendor ID Great Scott Gadgets uses


def radio_present(radio="b205"):
    for f in Path("/sys/bus/usb/devices").glob("*/idVendor"):
        try:
            if f.read_text().strip() in VENDORS[radio]:
                return True
        except OSError:
            pass
    return False


def lan_address():
    """This computer's address on the local network; .local names do not work on every phone."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))           # picks the route; sends nothing
            return s.getsockname()[0]
        except OSError:
            return socket.gethostname() + ".local"


def temperature():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


class Data:
    def __init__(self, root):
        self.root, self.path = root, root / "detections.db"

    def query(self, sql, args=()):
        if not self.path.exists():
            return []
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in db.execute(sql, args)]
        except sqlite3.OperationalError as e:
            if "no such table" in str(e):
                return []
            raise
        finally:
            db.close()

    def overview(self, hours):
        since = "" if not hours else (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        one = lambda sql: (self.query(sql, (since,)) or [{"n": 0}])[0]["n"]
        return {
            "lora": [self.readable(r) for r in self.query(
                "SELECT id, time, freq_hz, sf, bw, snr_db, sync, network, airtime_ms, sender, receiver, packet, hops, relay, "
                "protocol, kind, node, heard, tier, contents FROM detections WHERE time >= ? ORDER BY time DESC LIMIT 2000", (since,))],
            "lora_total": one("SELECT count(*) n FROM detections WHERE time >= ?"),
            "bursts": self.query("SELECT id, time, freq_hz, bw_hz, duration_ms, snr_db, continuous, label, "
                                 "clip IS NOT NULL recorded FROM bursts WHERE time >= ? AND label IS NOT 'lora' "
                                 "ORDER BY time DESC LIMIT 500", (since,)),
            "burst_total": one("SELECT count(*) n FROM bursts WHERE time >= ? AND label IS NOT 'lora'"),
            "labels": self.query("SELECT label, count(*) n FROM bursts WHERE label IS NOT NULL "
                                 "AND clip IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")}

    def heard(self, hours=168):
        """LoRa channels heard lately, busiest first, for Planchette's list: MHz, kHz, SF, label."""
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        seen = {}
        for r in self.query("SELECT freq_hz, bw, sf, network FROM detections WHERE time >= ? "
                            "AND freq_hz IS NOT NULL AND bw IS NOT NULL AND sf IS NOT NULL", (since,)):
            mhz, khz = round(r["freq_hz"] / 5e3) * 0.005, float(f"{r['bw'] / 1e3:.4g}")
            key = (f"{mhz:.3f}", f"{khz:g}", int(r["sf"]))
            n, _ = seen.get(key, (0, None))
            seen[key] = (n + 1, r["network"] or "LoRa")
        top = sorted(seen.items(), key=lambda kv: -kv[1][0])[:30]
        return [{"freq": f, "bw": b, "sf": sf, "label": f"{f} MHz, SF{sf}, {net} ({n})"}
                for (f, b, sf), (n, net) in top]

    @staticmethod
    def readable(row):
        """A packet row with its decoded contents as a line of text, and the few fields pages show."""
        from protocols import summary
        c = json.loads(row.pop("contents") or "null")
        row["summary"] = summary(c) if c else None
        if c:
            row.update({k: c[k] for k in ("text", "position", "name", "channel") if k in c})
            if c.get("receiver"):
                row["to"] = c["receiver"]
        return row

    def label(self, burst, label):
        if label is not None and label not in LABELS:
            raise ValueError("unknown label")
        if not self.path.exists():
            raise ValueError("nothing collected yet")
        db = sqlite3.connect(self.path, timeout=20)
        try:
            # Only recordings can be labelled; packets the detector confirmed have none here.
            if not db.execute("UPDATE bursts SET label=? WHERE id=? AND clip IS NOT NULL",
                              (label, burst)).rowcount:
                raise ValueError("no such recording")
            db.commit()
        finally:
            db.close()

    def spectrogram(self, kind, number):
        table, folder = {"lora": ("detections", "clips"), "burst": ("bursts", "bursts")}[kind]
        row = self.query(f"SELECT clip FROM {table} WHERE id=?", (number,))
        if not row or not row[0]["clip"]:
            return None
        base = self.root / folder / row[0]["clip"]
        try:
            meta = json.loads(Path(f"{base}.sigmf-meta").read_text())
            x = np.memmap(f"{base}.sigmf-data", np.complex64, "r")
        except (OSError, ValueError):                # already pruned to save space
            return None
        rate = meta["global"]["core:sample_rate"]
        bins = next((b for b in (256, 128, 64) if len(x) >= b * 60), 32)
        if len(x) < bins:
            return None
        starts = np.linspace(0, len(x) - bins, min(700, max(1, (len(x) - bins) // (bins // 8)))).astype(int)
        frames = np.stack([x[s : s + bins] for s in starts]) * np.hanning(bins).astype(np.float32)
        p = np.abs(np.fft.fftshift(fft(frames, axis=1), axes=1)) ** 2
        db = 10 * np.log10(p + 1e-20)
        low, high = np.percentile(db, 20), db.max()
        img = np.clip((db - low) / max(high - low, 6) * 255, 0, 255).astype(np.uint8)
        return {"width": len(starts), "height": bins, "pixels": base64.b64encode(img.T[::-1].tobytes()).decode(),
                "ms": len(x) / rate * 1000, "freq_hz": meta["captures"][0]["core:frequency"], "span_hz": rate,
                "range_db": round(float(high - low))}


STATIC = {"/manifest.webmanifest": "application/manifest+json", "/icon-192.png": "image/png",
          "/icon-512.png": "image/png", "/icon-maskable-512.png": "image/png"}


class Handler(BaseHTTPRequestHandler):
    server_version = "silentvane"

    def log_message(self, *args):
        pass

    def reply(self, body, status=200, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "connect-src 'self'; img-src 'self' data:; manifest-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        """Refuse names other than this computer's, so other websites cannot reach in (DNS rebinding)."""
        host = urlparse(f"//{self.headers.get('Host', '')}").hostname or ""
        me = socket.gethostname().lower()
        if host in ("localhost", me, f"{me}.local"):
            return True
        try:
            ipaddress.ip_address(host)
            return True
        except ValueError:
            return False

    def do_GET(self):
        if not self.allowed():
            return self.reply({"error": "unknown host name"}, 403)
        url, app = urlparse(self.path), self.server
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.reply((HERE / "web.html").read_bytes(), kind="text/html; charset=utf-8")
            if url.path == "/df":
                return self.reply((HERE / "df.html").read_bytes(), kind="text/html; charset=utf-8")
            if url.path in STATIC:                     # the app manifest and its icons
                return self.reply((HERE / "static" / url.path[1:]).read_bytes(), kind=STATIC[url.path])
            if url.path == "/api/df":
                heading = number(q, "heading", -720, 720) if q.get("heading") else None
                return self.reply({**app.session.state(heading), "running": app.following(), "busy": app.collector.running(),
                                   "demo": app.demo, "log": list(app.collector.log)[-5:],
                                   "gain_max": limits(app.collector.radio)[2], "temp_c": temperature()})
            if url.path == "/api/nodes":
                import nodes
                return self.reply({"nodes": nodes.table(app.collector.data / "detections.db")})
            if url.path == "/api/df/map":
                return self.reply(app.session.map())
            if url.path == "/api/status":
                c, running = app.collector, app.collector.running()
                return self.reply({
                    "running": running, "mode": c.mode if running else None, "since": c.since if running else None,
                    "log": list(c.log)[-60:], "radio": radio_present(app.collector.radio),
                    "radio_name": RADIO_NAMES[app.collector.radio], "gain_max": limits(app.collector.radio)[2],
                    "demo": app.demo, "temp_c": temperature(), "contents": protocols.Keys(app.collector.data / "keys.json").contents,
                    "free_gb": shutil.disk_usage(app.data.root).free / 1e9, "labels": LABELS,
                    "bands": {k: v["freq"] for k, v in BANDS.items()}, "ranges": RANGES})
            if url.path == "/api/spectrum":
                c, after = app.collector, int(q.get("after", 0))
                return self.reply({"since": c.since, "sweep": bool(c.mode and c.mode.startswith("sweeping")),
                                   "low": LOW, "step": STEP, "spectra": [s for s in c.spectra if s["n"] > after]})
            if url.path == "/api/df/heard":
                return self.reply({"heard": app.data.heard() if app.data.path.exists() else []})
            if url.path == "/api/data":
                return self.reply(app.data.overview(float(q.get("hours", 24))))
            if url.path == "/api/spectrogram" and q.get("kind") in ("lora", "burst"):
                got = app.data.spectrogram(q["kind"], int(q["id"]))
                return self.reply(got) if got else self.reply({"error": "no recording kept"}, 404)
        except (ValueError, KeyError, OverflowError) as e:
            return self.reply({"error": sentence(str(e))}, 400)
        self.reply({"error": "not found"}, 404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if (not self.allowed() or self.headers.get("Content-Type") != "application/json"
                or (origin and urlparse(origin).netloc != self.headers.get("Host"))):
            return self.reply({"error": "refused"}, 403)
        app = self.server
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 <= size <= 10_000:
                raise ValueError("bad request size")
            req = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(req, dict):
                raise ValueError("expected an object")
            if self.path == "/api/start":
                if app.world and req.get("mode") == "df":
                    gain = gain_from(req, app.collector.radio)
                    app.session.begin(*df_target(req, app.collector.radio, app.collector.array), gain)
                    app.world.start(gain)
                elif app.demo:
                    raise ValueError("this is the demo: run ./web.py without --demo to use the radio")
                else:
                    app.collector.start(req)
            elif self.path == "/api/stop":
                app.world.stop() if app.world else app.collector.stop()
            elif self.path == "/api/df/gain":
                gain = number(req, "gain", 0, limits(app.collector.radio)[2])
                if app.world:
                    app.world.gain = gain
                else:
                    app.collector.set_gain(gain)
            elif self.path == "/api/df/measure":
                if not app.following():
                    raise ValueError("start following a signal first")
                app.session.measure(number(req, "direction", -360, 720))
            elif self.path == "/api/df/cancel":
                app.session.armed = None
            elif self.path == "/api/df/spot":
                here = req.get("position")
                if here:
                    here = number({"latitude": here[0]}, "latitude", -90, 90), number({"longitude": here[1]}, "longitude", -180, 180)
                app.session.new_spot(here or None)
            elif self.path == "/api/df/heading":       # a compass that turns with the array
                app.session.turned(number(req, "heading", -720, 720))
            elif self.path == "/api/df/only":
                node = req.get("node")
                if node is not None and (not isinstance(node, str) or len(node) > 40):
                    raise ValueError("bad node")
                app.session.follow_only(node)
            elif self.path == "/api/df/save":
                app.session.save(number(req, "heading", -720, 720) if "heading" in req else None)
            elif self.path == "/api/df/delete":
                if req["what"] == "doa":
                    app.session.clear_doa()
                else:
                    app.session.forget(req["what"], int(req["id"]))
            elif self.path == "/api/label":
                app.data.label(int(req["id"]), req.get("label"))
            else:
                return self.reply({"error": "not found"}, 404)
        except (ValueError, KeyError, TypeError, IndexError, OSError, argparse.ArgumentTypeError) as e:
            return self.reply({"error": sentence(str(e))}, 400)
        self.reply({"ok": True})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, data, demo=False, gps=None, radio="b205", array=None):
        super().__init__(address, Handler)
        data.mkdir(parents=True, exist_ok=True)
        Store(data, 5000).db.close()               # creates or updates the database
        database = data / "detections.db"
        if demo:
            DemoWorld.reset(database)
        self.world = DemoWorld(database) if demo else None
        self.session = DfSession(database, self.world or Gps(database, gps).start(), array)
        if self.world:
            self.world.attach(self.session)
        self.data, self.demo, self.collector = Data(data), demo, Collector(data, self.session, radio, array)

    def following(self):
        if self.world:
            return self.world.running
        return self.collector.running() and self.collector.mode.startswith("following")

    def close(self):
        self.collector.stop()
        (self.world.stop if self.world else self.session.gps.stopping.set)()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lan", action="store_true", help="allow other devices on the network")
    ap.add_argument("--port", type=int, default=9393)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--gps", metavar="DEVICE", help="serial port of the GPS")
    ap.add_argument("--radio", choices=RADIOS, default="b205", help=RADIO_HELP)
    ap.add_argument("--array", choices=("circle", "line", "none"), default="circle",
                    help="KrakenSDR antennas for direction finding: circle (default), line, or none")
    ap.add_argument("--size", type=float, default=0.1, help="circle radius or line spacing, metres (default 0.1)")
    a = ap.parse_args()
    array = {"shape": a.array, "size": a.size} if a.radio == "kraken" and a.array != "none" else None
    data = a.data
    if a.demo:
        from synth import demo
        data = HERE / "data" / "demo"
        if not (data / "detections.db").exists():
            print("making simulated signals, about two minutes...", flush=True)
            demo(data)
    server = Server(("0.0.0.0" if a.lan else "127.0.0.1", a.port), data, a.demo, a.gps, a.radio, array)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    print(f"http://{lan_address() if a.lan else 'localhost'}:{a.port}  (Ctrl+C to stop)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()
