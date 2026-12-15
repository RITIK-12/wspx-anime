"""Check the independent input suites and compute descriptive RGB differences at native scale."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import av
import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
root = here.parents[1]
changes = set(json.loads((here / "weights.json").read_text())["4_to_5"])


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def analyze(video):
    last = None
    diffs = []
    with av.open(video) as v:
        assert v.streams.video[0].average_rate == 16
        for i, a in enumerate(v.decode(video=0)):
            x = a.to_ndarray(format="rgb24")
            assert x.shape == (720, 1280, 3)
            if last is not None:
                diffs.append(np.abs(x.astype(np.int16) - last).mean())
            last = x
    assert len(diffs) == 80
    return [round(float(k), 4) for k in (diffs[0], np.mean(diffs), np.mean(diffs[40:]))]


rows = []
for suite in ("real5", "eval8"):
    folder = root / "videos" / suite
    for inp in sorted((folder / "inputs").glob("*.png")):
        key = inp.stem
        if suite == "real5":
            assert digest(inp) == digest(root / "inputs/inputs" / inp.name)
        prompt = inp.with_suffix(".txt").read_text().strip()
        base, edit = [
            json.loads((folder / f"{key}-{tag}.json").read_text())
            for tag in ["base", "fe9dbfa"]
        ]
        for k in (
            "input_sha256",
            "prompt",
            "negative_prompt",
            "seed",
            "height",
            "width",
            "frames",
            "fps",
            "steps",
            "guidance",
            "flow_shift",
            "engine",
            "boundary_ratio",
            "frames_out",
            "size_out",
        ):
            assert base[k] == edit[k], (key, k)
        assert base["input_sha256"] == digest(inp) and base["prompt"].strip() == prompt
        assert (
            base["width"],
            base["height"],
            base["seed"],
            base["steps"],
            base["guidance"],
            base["frames"],
        ) == (1280, 720, 0, 40, 3.5, 81)
        assert (
            not base["changed_vae_tensors"]
            and set(edit["changed_vae_tensors"]) == changes
        )
        a = np.array(Image.open(inp).convert("RGB")).mean(axis=(0, 1))
        brightness = float(a @ np.array([0.2126, 0.7152, 0.0722]))
        row = {
            "suite": suite,
            "pair": key,
            "luma709": round(brightness, 2),
            "input_hash": digest(inp),
            "edit_vae_hash": edit["vae_sha256"],
        }
        for s in ["base", "fe9dbfa"]:
            v = folder / f"{key}-{s}.mp4"
            row[s + "_hash"] = digest(v)
            for k, y in zip(["first", "all", "late"], analyze(v)):
                row[s + "_" + k] = y
        rows.append(row)
        print(key, brightness, row["base_first"], row["fe9dbfa_first"], flush=True)
assert len(rows) == 13 and len({r["edit_vae_hash"] for r in rows}) == 1
with (here / "holdouts.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
