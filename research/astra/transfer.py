"""Paired video diagnostics. Run from the repository root with NumPy, PyAV, Pillow and SciPy."""

import csv
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy.signal import correlate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HASHES = {
    r["pair"]: r
    for r in csv.DictReader((HERE / "holdouts.csv").read_text().splitlines())
}
META = {
    im["slug"]: im
    for im in json.loads((ROOT / "inputs/real5/manifest.json").read_text())["images"]
}


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(filename, rows):
    with (HERE / filename).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rms(z):
    return float(np.sqrt(np.mean(z * z, dtype=np.float64)))


def texture(m):
    a = uniform_filter(m, 5, mode="reflect")
    b = uniform_filter(m, 17, mode="reflect")
    return rms(m - a), rms(a - b)


def local(m, rect):
    x, y, u, v = rect
    return m[y:v, x:u]


def match(src, tgt, x, y):
    # Find the same window in the last frame allowing both horizontal and vertical shifts.
    w, h = 88, 88
    r, s = 195, 75
    patch = src[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2].astype("d")
    field = tgt[
        y - h // 2 - s : y + h // 2 + s, x - w // 2 - r : x + w // 2 + r
    ].astype("d")
    assert field.shape == (h + 2 * s, w + 2 * r)
    patch -= patch.mean()

    def areas(x):
        a = np.pad(x.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return a[h:, w:] - a[:-h, w:] - a[h:, :-w] + a[:-h, :-w]

    denom = (areas(field**2) - areas(field) ** 2 / (w * h)).clip(0.01)
    g = correlate(field, patch, method="fft", mode="valid") / np.sqrt(
        denom * (patch**2).sum()
    )
    j, i = np.unravel_index(g.argmax(), g.shape)
    return int(i - r), int(j - s), round(float(g[j, i]), 3)


def audit():
    rows = []
    curves = []
    tracking = []
    changes = set(read(HERE / "weights.json")["4_to_5"])
    hashes = {"base": set(), "fe9dbfa": set()}
    for key, entry in HASHES.items():
        suite = entry["suite"]
        folder = ROOT / "videos" / suite
        inp = folder / "inputs" / f"{key}.png"
        expected = (inp.with_suffix(".txt")).read_text().strip()
        assert digest(inp) == entry["input_hash"]
        if key in META:
            p = ROOT / "inputs/inputs" / inp.name
            assert digest(inp) == digest(p) == META[key]["input_sha256"]
            assert p.with_suffix(".txt").read_text().strip() == expected
        x = np.array(Image.open(inp).convert("RGB")).astype("f")
        original = x.mean(2)
        mean_rgb = x.mean((0, 1), dtype="d")
        row = {
            "suite": suite,
            "pair": key,
            "luma601": round(float(mean_rgb @ np.array([0.299, 0.587, 0.114])), 3),
        }
        boxes = {"full": (0, 0, 1280, 720)}
        if key == "03-mount-fuji":
            boxes.update(
                {
                    "blossoms": (930, 60, 1250, 372),
                    "lower_branch": (850, 400, 1210, 616),
                    "water": (24, 505, 645, 595),
                    "shore": (32, 394, 705, 472),
                }
            )
        if key == "01-kyoto-yukata":
            boxes.update({"distant_lane": (866, 193, 1025, 500)})
        for tag, model_hashes in hashes.items():
            path = folder / f"{key}-{tag}.mp4"
            meta = read(path.with_suffix(".json"))
            assert digest(path) == entry[tag + "_hash"]
            assert (
                meta["input_sha256"] == entry["input_hash"]
                and meta["prompt"].strip() == expected
            )
            assert (
                meta["negative_prompt"].strip()
                == (ROOT / "negative-prompt.txt").read_text().strip()
            )
            assert (
                meta["height"],
                meta["width"],
                meta["fps"],
                meta["seed"],
                meta["steps"],
                meta["guidance"],
                meta["frames"],
                meta["flow_shift"],
                meta["boundary_ratio"],
            ) == (720, 1280, 16, 0, 40, 3.5, 81, 3, 0.9)
            assert set(meta["changed_vae_tensors"]) == (
                changes if tag == "fe9dbfa" else set()
            )
            if "vae_sha256" in meta:
                model_hashes.add(meta["vae_sha256"])
            fine = []
            mid = []
            first = None
            with av.open(path) as reader:
                for t, frame in enumerate(reader.decode(video=0)):
                    if t % 4:
                        continue
                    z = frame.to_ndarray(format="rgb24")
                    assert z.shape == x.shape
                    m = z.mean(2, dtype=np.float32)
                    if t == 0:
                        first = m
                        row[tag + "_first_rgb_mae"] = round(
                            float(np.abs(z - x).mean()), 4
                        )
                        row[tag + "_first_correlation"] = round(
                            float(np.corrcoef(original.ravel(), m.ravel())[0, 1]), 5
                        )
                    for region, box in boxes.items():
                        region_image = local(m, box)
                        f, c = texture(region_image)
                        curves.append(
                            {
                                "pair": key,
                                "tag": tag,
                                "frame": t,
                                "region": region,
                                "box_xyxy": " ".join(map(str, box)),
                                "fine": round(f, 5),
                                "contrast": round(c, 5),
                                "mean": round(float(region_image.mean()), 4),
                            }
                        )
                        if region == "full":
                            fine.append(f)
                            mid.append(c)
                    if t == 80 and key == "04-burano-canal":
                        for cx, cy in [
                            (290, 328),
                            (367, 363),
                            (620, 359),
                            (847, 263),
                            (886, 370),
                            (1027, 165),
                            (1027, 273),
                            (1028, 420),
                        ]:
                            dx, dy, peak = match(first, m, cx, cy)
                            tracking.append(
                                {
                                    "video": tag,
                                    "x": cx,
                                    "y": cy,
                                    "dx": dx,
                                    "dy": dy,
                                    "ncc": peak,
                                }
                            )
                assert t == 80 and len(fine) == 21
            for name, arr in [("fine", fine), ("contrast", mid)]:
                row[tag + "_first_" + name] = round(arr[0], 5)
                row[tag + "_late_" + name] = round(float(np.median(arr[10:])), 5)
        for key2 in ["first_fine", "late_fine", "first_contrast", "late_contrast"]:
            row[key2 + "_ratio"] = round(
                row["fe9dbfa_" + key2] / row["base_" + key2], 4
            )
        rows.append(row)
        print(
            key,
            row["base_first_rgb_mae"],
            row["fe9dbfa_first_rgb_mae"],
            *[v for k, v in row.items() if k.endswith("ratio")],
            flush=True,
        )
    assert all(len(h) == 1 for h in hashes.values())
    assert len(rows) == 13
    write("transfer.csv", rows)
    write("regions.csv", curves)
    write("burano.csv", tracking)


if __name__ == "__main__":
    audit()
