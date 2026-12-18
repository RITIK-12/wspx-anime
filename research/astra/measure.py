"""From the project root, python3 research/astra/measure.py. Read-only with respect to all experimental artifacts."""

import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "traces/run5"))
from audit import ANCHORS, SITES, band, crop, ncc, similarity, track


def load(p):
    return json.loads(p.read_text())


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name, data):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


session = load(root / "traces/run5/session.json")
commits = session["commits"]["commits"][::-1]
trees = {r["tree"]: r["short"] for r in commits}
jobs = collections.defaultdict(list)
steps = session["session"]["extra"]["jobs"]
for key, j in steps.items():
    if j["tool"] != "render" or j["status"] != "done":
        continue
    d = j["result"]["data"]
    assert d["images"]["image"] == hashfile(root / "input-image.png")
    assert d["engine"] == "vllm-omni" and d["key"] == "0740e93b692c85dc47f63c56"
    assert d["prompt"] == (root / "prompt.txt").read_text().strip() and d["seed"] == 0
    jobs[d["video"]["oid"][7:]].append(key)
paths = sorted((root / "renders/s_3452cb3d").glob("*/video.mp4"))
last = next((root / "videos/run5").glob("32-*.mp4"))
assert hashfile(last) == hashfile(next((root / "videos/run5").glob("render*/*.mp4")))
assert set(jobs) == {hashfile(f) for f in paths}
boxes = load(root / "traces/run5/astra5-complete/measurements/30-score.json")["roi"]
source = np.array(Image.open(root / "input-image.png").convert("RGB"))
refs = [band(crop(source, b)) for b in boxes[:3]]
rows = []
bytree = {}
for mp in paths + [last]:
    n = int(mp.parent.name[:2]) if mp != last else 32
    digest = hashfile(mp)
    if mp != last:
        meta = load(mp.with_name("meta.json"))
        assert meta["prompt"] == (root / "prompt.txt").read_text().strip()
        assert (
            meta["settings"]["negative"]
            == (root / "negative-prompt.txt").read_text().strip()
        )
        assert (
            meta["preset"] == "final"
            and meta["seed"] == 0
            and meta["settings"]["steps"] == 40
            and meta["settings"]["guidance"] == 3.5
        )
        tree = meta["tree"]
    else:
        tree = next(a["tree"] for a in commits if a["short"] == "6f066f9")
    if tree in bytree:
        assert bytree[tree] == (n, digest)
        continue
    bytree[tree] = (n, digest)
    assert n == len(rows) + 1
    regions = []
    anchor = prev = None
    movement = []
    cor = []
    con = []
    late = []
    clip = []
    with av.open(str(mp)) as v:
        assert v.streams.video[0].average_rate == 16
        for i, a in enumerate(v.decode(video=0)):
            img = a.to_ndarray(format="rgb24")
            assert img.shape == (720, 1280, 3)
            if i:
                delta = np.abs(img.astype(np.int16) - prev)
                movement.append(delta.mean())
                regions.append([crop(delta, b).mean() for b in boxes])
            prev = img
            if i >= 8:
                trunk, shirt = [crop(img, boxes[j]) for j in [2, 4]]
                clip.append(
                    [
                        (trunk.max(-1) <= 6).mean() * 100,
                        (shirt.min(-1) >= 249).mean() * 100,
                    ]
                )
            if i >= 8 and i % 4 == 0:
                bb = [band(crop(img, b)) for b in boxes[:3]]
                cor.append([similarity(k, j) for k, j in zip(bb, refs)])
                con.append([np.sqrt((a * a).mean()) for a in bb])
                if i >= 40:
                    y = img.mean(axis=2)
                    if i > 40:
                        late.append(
                            (
                                [ncc(anchor, y, p, 64, 60, 24) for p in ANCHORS],
                                [ncc(anchor, y, p) for p in SITES],
                            )
                        )
                    anchor = y
    assert i == 80
    tracking = track(late)
    rr = np.mean(regions[40:], 0)
    dd = {
        "clip": f"{n:02d}",
        "run": 1 + (n > 4) + (n > 9) + (n > 13) + (n > 21),
        "tree": tree,
        "commit": trees.get(tree, "base" if n == 1 else "staged"),
        "jobs": " ".join(jobs[digest]),
        "sha256": digest,
        "mp4": str(mp.relative_to(root)),
        "frames": i + 1,
        "mad": np.mean(movement),
        "opening_mad": np.mean(movement[:8]),
        "late_mad": np.mean(movement[40:]),
        "opening_pct": 100 * sum(movement[:8]) / sum(movement),
        "first_face_step": regions[0][3],
        "late_face": rr[3],
        "late_left": rr[0],
        "late_right": rr[1],
        "late_trunk": rr[2],
        "black_trunk_pct": np.mean(clip, 0)[0],
        "white_shirt_pct": np.mean(clip, 0)[1],
        "canopy_moved": tracking["nonzero"],
        "canopy_valid": tracking["valid"],
        "canopy_rel_px": tracking["relative_rms_px"],
        "left_contrast": np.mean(con, 0)[0],
        "right_contrast": np.mean(con, 0)[1],
        "left_source_r": np.median(cor, 0)[0],
        "right_source_r": np.median(cor, 0)[1],
    }
    rows.append(
        {
            k: round(float(x), 5) if isinstance(x, (float, np.floating)) else x
            for k, x in dd.items()
        }
    )
    print(
        n,
        dd["commit"],
        round(dd["late_face"], 2),
        round(dd["late_left"], 2),
        dd["canopy_moved"],
        dd["canopy_valid"],
        flush=True,
    )
assert len(rows) == 32
write("renders.csv", rows)
records = []
for c in commits:
    records.append(
        {
            "commit": c["short"],
            "full_commit": c["oid"],
            "tree": c["tree"],
            "parents": " ".join(p[7:14] for p in c["parents"]) or "base",
            "clip": bytree.get(c["tree"], ("", ""))[0],
            "driver": c["author"]["driver"],
            "ops": len(c["patches"]),
            "tracked": c["tensors"],
            "message": c["message"],
            "writes": " | ".join(
                str(p["op"]) + " " + " ".join(p["tensors"]) for p in c["patches"]
            ),
        }
    )
write("commits.csv", records)
