#!/usr/bin/env python3
"""The pages' scripts must parse: one syntax error stops a whole page. Needs Node.js (apt install nodejs)."""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
