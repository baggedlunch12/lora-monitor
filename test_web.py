import base64
import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import web
from gps import metres
from monitor import Store, save_clip
from survey import SCHEMA

# Stands in for the UHD driver inside the program the web page starts.
FAKE_UHD = '''
import time, types as T, numpy as np
from synth import frame, noise, place
class Rx:
    def __init__(s, u): s.u, s.on, s.pos = u, False, 0
    def get_max_num_samps(s): return 2040
    def issue_stream_cmd(s, c): s.on = not s.on
    def recv(s, buf, meta, timeout):
        if not s.on: return 0
        p = s.pos % len(s.u.x); n = min(buf.shape[1], 200000, len(s.u.x) - p)
        buf[0, :n] = s.u.x[p:p + n]; s.pos += n; time.sleep(n / s.u.rate); return n
class Usrp:
    def __init__(s, a): pass
    def set_rx_rate(s, r):
        s.rate = int(r); rng = np.random.default_rng(1); s.x = noise(2 * s.rate, rng)
        place(s.x, frame(9, 125000, s.rate, 0x34, rng=rng), s.rate // 2, 0, 12, 125000, s.rate); s.x *= .02
    def get_rx_rate(s): return s.rate
    def get_master_clock_rate(s): return 32e6
    def set_master_clock_rate(s, r): pass
    set_rx_antenna = set_rx_gain = set_rx_freq = lambda s, v: None
    def get_rx_stream(s, a): return Rx(s)
usrp = T.SimpleNamespace(MultiUSRP=Usrp, StreamArgs=lambda a, b: T.SimpleNamespace())
class Meta: error_code = 0
types = T.SimpleNamespace(TuneRequest=lambda f: f, RXMetadata=Meta, StreamCMD=lambda m: T.SimpleNamespace(),
    StreamMode=T.SimpleNamespace(start_cont=0, stop_cont=1), RXMetadataErrorCode=T.SimpleNamespace(none=0, timeout=1))
'''


class Web(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "data"
        self.server = web.Server(("127.0.0.1", 0), self.root)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.close()
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def call(self, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        head = {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}}
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), head)
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, json.loads(raw) if "json" in r.headers["Content-Type"] else raw

    def add_burst(self, label=None):
        store = Store(self.root, 100)
        store.db.execute(SCHEMA)
        (self.root / "bursts").mkdir(exist_ok=True)
        now = datetime.now(timezone.utc)
        y = np.exp(2j * np.pi * 0.25 * np.arange(20_000))                # a tone in the upper half
        save_clip(self.root / "bursts" / "b1", y, 200_000, 915_000_000, now, "test")
        store.db.execute("INSERT INTO bursts VALUES(NULL,?,915000000,50000,100,20,0,?,'b1')", (now.isoformat(), label))
        store.db.commit()
        store.db.close()

    def test_empty(self):
        self.assertIn(b"SilentVane", self.call("/")[1])
        self.assertFalse(self.call("/api/status")[1]["running"])
        self.assertEqual(self.call("/api/data?hours=24")[1]["lora"], [])
        self.assertEqual(self.call("/api/spectrogram?kind=lora&id=1")[0], 404)

    def test_label_and_spectrogram(self):
        import base64
        self.add_burst()
        self.assertEqual(self.call("/api/label", {"id": 1, "label": "fsk"})[0], 200)
        self.assertEqual(self.call("/api/data?hours=1")[1]["bursts"][0]["label"], "fsk")
        self.assertEqual(self.call("/api/label", {"id": 1, "label": None})[0], 200)
        self.assertIsNone(self.call("/api/data?hours=1")[1]["bursts"][0]["label"])
        for bad in ({"id": 1, "label": "x"}, {"id": 99, "label": "fsk"}, {"label": "fsk"}, [1]):
            self.assertEqual(self.call("/api/label", bad)[0], 400, bad)
        s = self.call("/api/spectrogram?kind=burst&id=1")[1]
        img = np.frombuffer(base64.b64decode(s["pixels"]), np.uint8).reshape(s["height"], s["width"])
        self.assertEqual(int(img.mean(1).argmax()), s["height"] // 4 - 1)   # drawn with high frequencies on top

    def test_refuses_other_websites(self):
        ok = {"mode": "nothing"}
        self.assertEqual(self.call("/api/start", ok)[0], 400)
        self.assertEqual(self.call("/api/start", ok, Origin="http://evil.example")[0], 403)
        self.assertEqual(self.call("/api/start", ok, Content_Type="text/plain")[0], 403)
        self.assertEqual(self.call("/api/status", Host="evil.example")[0], 403)
        self.assertEqual(self.call("/../monitor.py")[0], 404)

    def test_bad_settings(self):
        for bad in ({"mode": "survey", "range": "1-2"}, {"mode": "survey", "range": "--help"}, {"mode": "monitor", "band": "x"},
                    {"mode": "monitor", "gain": 900}, {"mode": "monitor", "gain": "nan"}):
            self.assertEqual(self.call("/api/start", bad)[0], 400, bad)
        self.assertIsNone(self.server.collector.proc)

    def test_start_and_stop(self):
        fake = Path(self.tmp.name) / "fake"
        fake.mkdir()
        (fake / "uhd.py").write_text(FAKE_UHD)
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(fake)
        try:
            for job in ({"mode": "survey", "range": "433", "fast": True}, {"mode": "monitor", "band": "lorawan"}):
                before = len(self.call("/api/data?hours=0")[1]["lora"])
                self.assertEqual(self.call("/api/start", job)[0], 200)
                self.assertEqual(self.call("/api/start", job)[0], 400)            # only one at a time
                end = time.time() + 40
                while time.time() < end and len(self.call("/api/data?hours=0")[1]["lora"]) <= before:
                    time.sleep(0.5)
                status = self.call("/api/status")[1]
                self.assertTrue(status["running"], status["log"])
                self.assertGreater(len(self.call("/api/data?hours=0")[1]["lora"]), before, status["log"])
                live = self.call("/api/spectrum")[1]
                self.assertEqual(live["sweep"], job["mode"] == "survey")
                s = live["spectra"][-1]
                level = live["low"] + live["step"] * np.frombuffer(base64.b64decode(s["peaks"]), np.uint8).reshape(s["rows"], -1).max(0)
                freq = 904.6e6 if job["mode"] == "monitor" else 433.92e6
                self.assertAlmostEqual((s["low_hz"] + s["high_hz"]) / 2, freq, delta=1)
                self.assertEqual(len(base64.b64decode(s["average"])), len(level))
                # the packet in the middle is stronger than the noise at the edge
                self.assertGreater(level[len(level) // 2 - 5 : len(level) // 2 + 5].mean(), level[5:60].mean() + 8)
                self.assertEqual(self.call(f"/api/spectrum?after={s['n']}")[1]["spectra"][:1], [])
                self.assertEqual(self.call("/api/stop", {})[0], 200)
                time.sleep(0.5)
                status = self.call("/api/status")[1]
                self.assertFalse(status["running"])
                self.assertEqual(status["log"][-1], "stopped", status["log"])
        finally:
            os.environ.pop("PYTHONPATH") if old is None else os.environ.update(PYTHONPATH=old)
        row = self.call("/api/data?hours=0")[1]["lora"][0]
        self.assertEqual(self.call(f"/api/spectrogram?kind=lora&id={row['id']}")[0], 200)

    def test_direction_finding(self):
        """A whole hunt against the simulated world, through the web interface."""
        self.server.close()
        self.server.shutdown()
        self.server.server_close()
        self.server = web.Server(("127.0.0.1", 0), self.root, demo=True)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        world, session = self.server.world, self.server.session
        for bad in ({"freq": 1, "bw": 250}, {"freq": 906, "bw": "nan"}, {"freq": 2440, "bw": 812.5, "sf": 8}, {"freq": 906, "bw": 250, "sf": 40}, {}):
            self.assertEqual(self.call("/api/start", {"mode": "df", **bad})[0], 400, bad)
        self.assertEqual(self.call("/api/df/measure", {"direction": 0})[0], 400)
        world.start = lambda gain: setattr(world, "running", True)                # the test drives time itself
        self.assertEqual(self.call("/api/start", {"mode": "df", "freq": 906.875, "bw": 250, "sf": 11})[0], 200)
        world.step(False)
        for spot in range(3):
            self.assertEqual(self.call("/api/df/save", {})[0], 400)
            for d in range(0, 360, 45):
                self.assertEqual(self.call("/api/df/measure", {"direction": d})[0], 200)
                world.step(False)
                self.assertIsNotNone(self.call("/api/df")[1]["armed"])            # silence is not a measurement
                time.sleep(0.06)
                world.step(True)
                self.assertIsNone(self.call("/api/df")[1]["armed"])
            self.assertEqual(len(self.call("/api/df")[1]["samples"]), 8)
            self.assertEqual(self.call("/api/df/save", {})[0], 200)
            self.assertEqual(self.call("/api/df/save", {})[0], 200)               # replaces, not adds
            self.assertEqual(self.call("/api/df/spot", {})[0], 200)
        m = self.call("/api/df/map")[1]
        self.assertEqual((len(m["bearings"]), len(m["heard"])), (3, 24))
        x, y = world.HIDDEN
        true = world.ORIGIN[0] + y / 111_320, world.ORIGIN[1] + x / (111_320 * np.cos(np.radians(world.ORIGIN[0])))
        miss = metres(m["location"]["lat"], m["location"]["lon"], *true)
        print(f"\nsimulated hunt: {miss:.0f} m off, stated {m['location']['radius_m']} m")
        self.assertLess(miss, m["location"]["radius_m"])
        self.assertLess(miss, 60)
        # overloaded: refused rather than recorded
        self.call("/api/df/gain", {"gain": 76})
        self.call("/api/df/measure", {"direction": 45})
        world.gain = 200
        time.sleep(0.06)
        world.step(True)
        self.assertIn("Too strong", self.call("/api/df")[1]["message"])
        self.assertEqual(self.call("/api/df")[1]["samples"], [])
        # a typed position, and deleting
        self.assertEqual(self.call("/api/df/spot", {"position": [91, 0]})[0], 400)
        self.assertEqual(self.call("/api/df/spot", {"position": [12.5, -7.25]})[0], 200)
        self.assertEqual(self.call("/api/df")[1]["position"], [12.5, -7.25])
        self.assertEqual(self.call("/api/df/delete", {"what": "bearing", "id": m["bearings"][0]["id"]})[0], 200)
        self.assertEqual(self.call("/api/df/delete", {"what": "detections", "id": 1})[0], 400)
        self.assertEqual(len(self.call("/api/df/map")[1]["bearings"]), 2)
        session.armed = None

    def test_direction_finding_with_an_array(self):
        """KrakenSDR mode: bearings come with each packet; the heading turns them; two spots give a place."""
        self.server.close()
        self.server.shutdown()
        self.server.server_close()
        self.server = web.Server(("127.0.0.1", 0), self.root, demo=True, radio="kraken",
                                 array={"shape": "circle", "size": 0.1})
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        world = self.server.world
        self.assertEqual(self.call("/api/start", {"mode": "df", "freq": 2440, "bw": 250})[0], 400)   # beyond 1766 MHz
        world.start = lambda gain: setattr(world, "running", True)
        self.assertEqual(self.call("/api/start", {"mode": "df", "freq": 906.875, "bw": 250, "sf": 11})[0], 200)
        for spot in range(2):
            time.sleep(0.1)                     # packets are timed from their start, a little before now
            self.assertEqual(self.call("/api/df/only", {"node": "!d3a0b1c2"})[0], 200)      # leave out the other node
            for _ in range(12):
                world.step(True)
            s = self.call("/api/df?heading=0")[1]
            self.assertEqual(s["array"], {"shape": "circle", "size": 0.1})
            x, y = world.xy()
            towards = np.degrees(np.arctan2(world.HIDDEN[0] - x, world.HIDDEN[1] - y)) % 360
            self.assertLess(abs((s["estimate"]["bearing"] - towards + 180) % 360 - 180), 5)
            only = self.call("/api/df?heading=0")[1]
            self.assertTrue(only["doa"] and all(b["node"] == "!d3a0b1c2" for b in only["doa"]))
            self.assertEqual(only["estimate"]["left_out"], 0)                     # one transmitter: nothing stray
            self.assertEqual(self.call("/api/df/only", {"node": 5})[0], 400)
            names = {n["node"]: n for n in self.call("/api/nodes")[1]["nodes"]}
            self.assertEqual(names["!d3a0f00d"]["direct"] >= 1, True)
            self.assertIn("position", names["!d3a0f00d"])
            turned = self.call("/api/df?heading=90")[1]["estimate"]["bearing"]
            self.assertAlmostEqual((turned - s["estimate"]["bearing"]) % 360, 90, delta=0.01)
            self.assertEqual(self.call("/api/df/save", {})[0], 400)                 # which way it faced is needed
            self.assertEqual(self.call("/api/df/save", {"heading": 0})[0], 200)
            self.assertEqual(self.call("/api/df/spot", {})[0], 200)
            self.assertEqual(self.call("/api/df?heading=0")[1]["doa"], [])          # a new spot starts afresh
        m = self.call("/api/df/map")[1]
        x, y = world.HIDDEN
        true = world.ORIGIN[0] + y / 111_320, world.ORIGIN[1] + x / (111_320 * np.cos(np.radians(world.ORIGIN[0])))
        miss = metres(m["location"]["lat"], m["location"]["lon"], *true)
        self.assertLess(miss, max(m["location"]["radius_m"], 30))
        world.step(True)
        self.assertEqual(self.call("/api/df/delete", {"what": "doa"})[0], 200)
        self.assertEqual(self.call("/api/df?heading=0")[1]["doa"], [])
        # With a compass, bearings heard while turning still agree, and nothing need be typed to save.
        self.assertEqual(self.call("/api/df/heading", {"heading": "nan"})[0], 400)
        self.assertEqual(self.call("/api/df/only", {"node": None})[0], 200)
        x, y = world.xy()
        time.sleep(0.1)
        for facing in (0, 40, 130, 220, 310, 350, 75, 160, 20):
            world.facing = facing
            self.assertEqual(self.call("/api/df/heading", {"heading": facing})[0], 200)
            time.sleep(0.12)                    # a packet is timed 0.05 s back: nearest the newest heading
            self.call("/api/df/heading", {"heading": facing})
            world.step(True)
        s = self.call("/api/df?heading=123")[1]
        towards = np.degrees(np.arctan2(world.HIDDEN[0] - x, world.HIDDEN[1] - y)) % 360
        self.assertLess(abs((s["estimate"]["bearing"] - towards + 180) % 360 - 180), 8)
        self.assertEqual((s["heading"], s["lob"]["heading"], len(s["doa"])), (20, 20, 9))
        self.assertEqual(self.call("/api/df/save", {})[0], 200)
        # A faint bearing is listed but is not the line shown.
        world.session.event({"t": time.time(), "level": -110, "peak": -60, "clipped": False, "gain": 40, "packets": [],
                             "doa": None, "bearings": [{"t": time.time(), "bearing": 5.0, "quality": 2.7}]})
        self.assertEqual(self.call("/api/df")[1]["lob"]["t"], s["lob"]["t"])

    def test_following_with_a_radio(self):
        """The real listener program, with a stand-in for the radio driver."""
        fake = Path(self.tmp.name) / "fake"
        fake.mkdir()
        (fake / "uhd.py").write_text(FAKE_UHD.replace("frame(9, 125000, s.rate, 0x34, rng=rng), s.rate // 2, 0,",
                                                      "frame(9, 125000, s.rate, 0x34, rng=rng), s.rate // 2, 113750,"))
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(fake)
        try:
            self.assertEqual(self.call("/api/start", {"mode": "df", "freq": 904.3, "bw": 125, "sf": 9})[0], 200)
            end = time.time() + 30
            while time.time() < end and len(self.call("/api/df")[1]["packets"]) < 2:
                time.sleep(0.3)
            s = self.call("/api/df")[1]
            self.assertGreaterEqual(len(s["packets"]), 2, s["log"])
            self.assertAlmostEqual(s["packets"][-1]["freq_hz"] / 1e6, 904.3, 2)
            self.assertAlmostEqual(s["packets"][-1]["t"] - s["packets"][-2]["t"], 2, delta=0.3)   # sent every 2 s
            self.assertEqual(self.call("/api/df/measure", {"direction": 90})[0], 200)
            self.assertEqual(self.call("/api/df/gain", {"gain": 30})[0], 200)
            while time.time() < end and not self.call("/api/df")[1]["samples"]:
                time.sleep(0.3)
            s = self.call("/api/df")[1]
            self.assertEqual((s["samples"][0]["direction"], s["live"]["gain"]), (90, 30))
            # the stand-in ignores gain, so taking 20 dB off the reading must show up as exactly that
            self.assertAlmostEqual(s["packets"][-1]["strength"] - s["packets"][0]["strength"], 20, delta=1)
            self.assertEqual(self.call("/api/stop", {})[0], 200)
            self.assertFalse(self.call("/api/df")[1]["running"])
        finally:
            os.environ.pop("PYTHONPATH") if old is None else os.environ.update(PYTHONPATH=old)

    def test_old_database_is_updated(self):
        import sqlite3
        old = Path(self.tmp.name) / "old"
        old.mkdir()
        db = sqlite3.connect(old / "detections.db")
        db.execute("CREATE TABLE detections(id INTEGER PRIMARY KEY, time TEXT, band TEXT, freq_hz INTEGER, sf INTEGER, "
                   "bw INTEGER, snr_db REAL, sync INTEGER, network TEXT, verified INTEGER, airtime_ms REAL, clip TEXT)")
        db.execute("INSERT INTO detections(time, freq_hz, sf, bw) VALUES('2026-01-01T00:00:00+00:00', 9e8, 7, 125000)")
        db.commit()
        db.close()
        for _ in range(2):
            store = Store(old, 10)
            self.assertEqual(store.db.execute("SELECT count(*), max(power_dbfs), max(sender) FROM detections").fetchone(),
                             (1, None, None))
            store.db.close()


if __name__ == "__main__":
    unittest.main()
