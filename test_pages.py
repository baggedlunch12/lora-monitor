#!/usr/bin/env python3
"""The pages' scripts must parse: one syntax error stops a whole page. Needs Node.js (apt install nodejs)."""
import json
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
import web

HERE = Path(__file__).resolve().parent


@unittest.skipUnless(shutil.which("node"), "needs Node.js: sudo apt install nodejs")
class Pages(unittest.TestCase):
    def test_scripts_parse(self):
        for page in ("web.html", "df.html"):
            scripts = re.findall(r"<script>(.*?)</script>", (HERE / page).read_text(), re.S)
            self.assertTrue(scripts, page)
            for i, js in enumerate(scripts):
                with tempfile.NamedTemporaryFile("w", suffix=".js") as f:
                    f.write(js)
                    f.flush()
                    got = subprocess.run(["node", "--check", f.name], capture_output=True, text=True)
                    self.assertEqual(got.returncode, 0, f"{page} script {i + 1}:\n{got.stderr}")

    def run_df(self, *args, **server):
        """What Planchette shows before, during and after a pretend hunt."""
        with tempfile.TemporaryDirectory() as root:
            s = web.Server(("127.0.0.1", 0), Path(root), demo=True, **server)
            threading.Thread(target=s.serve_forever, daemon=True).start()
            try:
                got = subprocess.run(["node", str(HERE / "test_df_page.js"), f"http://127.0.0.1:{s.server_address[1]}", *args],
                                     capture_output=True, text=True, timeout=60)
            finally:
                s.close()
                s.shutdown()
                s.server_close()
        self.assertEqual(got.returncode, 0, got.stderr)
        out = json.loads(got.stdout)
        self.assertEqual([out[k]["error"] for k in ("before", "running", "stopped")], ["", "", ""])
        self.assertEqual([out[k]["go"] for k in ("before", "running", "stopped")], ["DF", "Stop", "DF"])
        return out

    def test_line_of_bearing(self):
        array = {"shape": "circle", "size": 0.1}
        for phone in ((), ("30",)):
            out = self.run_df(*phone, radio="kraken", array=array)
            now = out["running"]
            self.assertEqual(now["cards"], ["lobCard"])          # a compass reports, so no facing to type
            self.assertEqual(now["following"], "906.875 MHz, 250 kHz, SF11")
            self.assertRegex(now["turn"], r"^(\d+° (left|right)|Straight ahead|Behind you)$")
            self.assertRegex(now["note"], r"^LOB \d{3}° relative, \d{3}° true \([NESW]+\), heard \d+ s ago$")
            self.assertEqual("Fix this phone" in now["turnNote"], bool(phone))
            self.assertEqual(out["saved"]["rows"], 2)             # the heading row and the bearing

    def test_turning_an_antenna(self):
        out = self.run_df(radio="rtlsdr")
        self.assertEqual(out["running"]["cards"], ["pointCard", "spotCard"])


if __name__ == "__main__":
    unittest.main()
