"""Export five history views and the exact source ID of each context token."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from geometry import observed
from raybank import bank

data = {}
for i in range(2, 15):
    frames, angles, query = observed(i)
    Image.fromarray(np.vstack(frames)).save(f"assets/history-{i}.webp", quality=83)
    if str(i % 2) in data:
        continue
    item = {"angles": angles.tolist()}
    for name, merge in [("full", False), ("merged", True)]:
        idx, stats = bank(angles, query[8], merge)
        item[name] = {"map": (idx // 1620).tolist(), "count": stats["retained"]}
    data[str(i % 2)] = item
Path("assets/rays.js").write_text("const rays=" + json.dumps(data, separators=(",", ":")) + ";\n")
