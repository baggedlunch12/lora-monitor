"""Processing time per band as a fraction of real time (must stay well under 1)."""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from lora_dsp import scan
from monitor import BANDS, HOP_S, TAIL_S
from synth import noise

with ThreadPoolExecutor(4) as pool:
    for name, b in BANDS.items():
        fs = b["rate"]
        x = noise((HOP_S + TAIL_S) * fs, np.random.default_rng(0))
        t = time.time()
        for _ in range(5):
            scan(x, b["presets"], fs, HOP_S * fs, pool)
        print(f"{name:11} {(time.time() - t) / 5 / HOP_S:.2f}")
