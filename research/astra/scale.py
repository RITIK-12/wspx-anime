"""Additional scale controls. Run in the same way as full_probe.py."""

import json
import sys

from encoder_probe import F, paths
from full_probe import as_tensor, change_fast, dfast, measure

change_fast(True)
out = {}
for p in (paths[0], paths[1], paths[9]):
    x = as_tensor(p)
    small = F.interpolate(x, scale_factor=0.5, mode="area")
    variants = {
        "half": small,
        "center_crop": x[..., 180:540, 320:960],
        "half_tiled": small.repeat(1, 1, 2, 2),
        "up_again": F.interpolate(
            small, scale_factor=2, mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 1),
    }
    out[p.stem] = {}
    for name, v in variants.items():
        out[p.stem][name] = measure(dfast(v))
        print(p.stem, name, file=sys.stderr, flush=True)
print(json.dumps(out, indent=2))
