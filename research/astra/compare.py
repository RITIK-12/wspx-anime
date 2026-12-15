"""Summarize precomputed probes without using the model. Uses NumPy only."""

import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent


def read(n):
    return json.loads((here / (n + ".json")).read_text())


def cos(x, y):
    return float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))


crop = read("encoder_probe")["images"]
frame = read("full_probe")["images"]
variants = read("scale")
assert len(crop) == 14 and crop.keys() == frame.keys()
dev = "input-image"
olds = [k for k in frame if k[1:2] == "-"]
photos = [k for k in frame if k[2:3] == "-"]
assert len(olds) == 8 and len(photos) == 5
ref = np.mean([frame[n]["full"]["mean"] for n in olds], axis=0)
out = {"reference_inputs": olds, "matched_crops": {}, "full_images": {}}
for key in (
    "relative_change",
    "relative_change_centered",
    "change_4",
    "change_5",
    "cosine_with_reference",
):
    s, d, l = np.array(
        [[v[key][i] for i in ("smoothed", "dark", "light")] for v in crop.values()]
    ).T
    obj = dict(zip(("smooth", "dark", "light"), map(float, map(np.median, [s, d, l]))))
    if "change" in key:
        obj.update(
            median_ratio=float(np.median(2 * s / (d + l))),
            larger_than_both=int((s > np.maximum(d, l)).sum()),
        )
    out["matched_crops"][key] = obj
for k in [dev] + olds + photos:
    y = frame[k]["full"]["mean"]
    result = {}
    for label, r in (frame[k] | variants.get(k, {})).items():
        if label == "center":
            continue
        x = r["mean"]
        result[label] = {
            "cosine_reference": cos(x, ref),
            "cosine_same_full": cos(x, y),
            "rms": r["rms"],
            "mean_energy_fraction": r["energy"],
        }
        if k in olds:
            result[label]["cosine_other_seven"] = cos(x, (8 * ref - y) / 7)
    out["full_images"][k] = result
    print(
        k,
        ", ".join(
            f"{label} {r['cosine_reference']:.4f}/{r['cosine_same_full']:.4f}"
            for label, r in result.items()
        ),
    )
print(
    "Reference group leave one out",
    sorted(out["full_images"][k]["full"]["cosine_other_seven"] for k in olds),
)
print(out["matched_crops"])
(here / "comparison.json").write_text(json.dumps(out, indent=2) + "\n")
