"""Read-only Run 5 audit. From the repo root, run python3 traces/run5/audit.py > traces/run5/audit.json.
Needs the local Run 4/5 VAE patches, extracted Run 5 bundle, numpy, scipy, pillow and av.
No inference or network. Times and boxes use zero-based frames and half-open coordinates.
"""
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
BUNDLE = HERE / "astra5-complete"
REFS = json.loads((BUNDLE / "references.json").read_text())
BOXES = json.loads((BUNDLE / "measurements/30-score.json").read_text())["roi"][:4]
SITES = [(x, y) for x in (80, 161, 240, 959, 1070, 1190) for y in (81, 188)]
ANCHORS = [(310, 205), (477, 134), (335, 484)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vae_tensors(folder):
    path, = ROOT.glob(folder + "/*/vae/patch.safetensors")
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
    manifest = json.loads(path.with_name("manifest.json").read_text())
    result = {}
    for item in manifest["tensors"]:
        key = item["name"]
        info = header[key]
        assert info["dtype"] == item["dtype"] == "F32"
        assert info["shape"] == item["shape"]
        offset = 8 + size + info["data_offsets"][0]
        x = np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=tuple(info["shape"]))
        assert hashlib.sha256(x).hexdigest() == item["sha256"]
        result[key] = x
    assert len(result) == len(header) - 1 == 194
    return result


def compare_exports():
    old, new = vae_tensors("traces/run4/patch-0ae44a6"), vae_tensors("traces/run5/patch-fe9dbfa")
    assert old.keys() == new.keys()
    changes = {}
    for k, x in new.items():
        mask = x != old[k]
        if np.any(mask):
            assert mask.ndim == 5
            changes[k] = mask.sum(axis=(0, 1, 3, 4)).tolist()
    return dict(total_values=sum(x.size for x in new.values()),
                changed_values=sum(map(sum, changes.values())), changes_by_time_slice=changes)


def crop(rgb, box):
    x, y, u, v = box
    return rgb[y:v, x:u]


def band(rgb):
    z = rgb.astype(np.float64).mean(axis=2)
    # Crop first and use only in-frame pixels when the window crosses a crop edge.
    def boxmean(w):
        return uniform_filter(z, w, mode="constant") / uniform_filter(
            np.ones_like(z), w, mode="constant")
    return boxmean(5) - boxmean(17)


def similarity(a, b):
    x, y = a - a.mean(), b - b.mean()
    return (x * y).mean() / np.sqrt(max(1e-12, (x*x).mean() * (y*y).mean()))


def ncc(a, b, site, rx=40, ry=32, margin=16):
    """Integer template displacement and peak normalized cross correlation."""
    x, y = site
    z = a[y-ry:y+ry, x-rx:x+rx]
    w = b[y-ry-margin:y+ry+margin, x-rx-margin:x+rx+margin]
    def sums(arr):
        s = np.pad(arr.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        i, j = z.shape
        return s[i:, j:] + s[:-i, :-j] - s[i:, :-j] - s[:-i, j:]
    z = z - z.mean()
    denom = np.sqrt(np.maximum(0.01, sums(w*w) - sums(w)**2/z.size) * max(0.01, (z*z).sum()))
    cc = correlate(w, z, mode="valid", method="fft") / denom
    j, i = np.unravel_index(cc.argmax(), cc.shape)
    return i-margin, j-margin, cc[j, i]


def track(steps):
    """Recompute Run 4/5 displacement diagnostics, using the same validity gates."""
    anchor = np.array([pair[0] for pair in steps])
    canopy = np.array([pair[1] for pair in steps])
    def accepted(matches, margin):
        return (matches[..., 2] >= 0.8) & (abs(matches[..., :2]).max(-1) < margin)
    ok = accepted(anchor, 24).sum(-1) >= 2
    med = np.median(anchor[..., :2], axis=1)
    valid = accepted(canopy, 16) & ok[:, None]
    rel = (canopy[..., :2] - med[:, None, :])[valid]
    return dict(valid=int(valid.sum()), possible=valid.size,
                relative_rms_px=np.sqrt((rel**2).sum(-1).mean()) if rel.size else None,
                nonzero=int((rel != 0).any(-1).sum()),
                anchor_net_px=med[ok].sum(0).tolist(), valid_anchor_steps=int(ok.sum()))


def analyze(num, reference, src):
    mp4 = BUNDLE / "clips" / (num + ".mp4")
    sha = digest(mp4)
    assert "sha256:" + sha == reference["video"]["oid"]
    for folder in [ROOT / "videos/run5" if int(num) >= 22 else ROOT / "videos",
                   ROOT / "renders/s_3452cb3d"]:
        pattern = num + ("-*/video.mp4" if folder.name.startswith("s_") else "-*.mp4")
        if folder.exists():
            assert any(digest(p) == sha for p in folder.glob(pattern)), (folder, num)
    motion, local, contrast, corr, steps, fixed = [], [], [], [], [], []
    prev = anchor = None
    with av.open(str(mp4)) as f:
        assert f.streams.video[0].average_rate == 16
        for i, frame in enumerate(f.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24")
            assert rgb.shape == (720, 1280, 3)
            if prev is not None:
                delta = np.abs(rgb.astype(np.int16) - prev)
                motion.append(delta.mean())
                local.append([crop(delta, b).mean() for b in BOXES])
            prev = rgb
            if num == "24":
                continue
            bands = [band(crop(rgb, b)) for b in BOXES[:3]]
            contrast.append([np.sqrt((a*a).mean()) for a in bands])
            corr.append([similarity(a, b) for a, b in zip(src, bands)])
            if i % 4 == 0:
                grey = rgb.mean(axis=2)
                if anchor is not None:
                    steps.append(([ncc(anchor, grey, p, 64, 60, 24) for p in ANCHORS],
                                  [ncc(anchor, grey, p) for p in SITES]))
                if i == 8:
                    reference8 = grey
                elif i > 8 and num in ("14", "30"):
                    # A slow drift can round to zero in short windows. Compare back to frame 8.
                    fixed.append(([ncc(reference8, grey, p, 64, 60, 24) for p in ANCHORS],
                                  [ncc(reference8, grey, p) for p in SITES]))
                anchor = grey
    assert len(motion) == 80
    row = dict(engine=reference["stats"], decoded_mad=np.mean(motion),
               mad_0_8=np.mean(motion[:8]), mad_8_40=np.mean(motion[8:40]),
               mad_40_80=np.mean(motion[40:]), opening_pct=100*sum(motion[:8])/sum(motion),
               roi_mad_0_1=local[0], roi_mad_40_80=np.mean(local[40:], axis=0).tolist())
    if num != "24":
        row.update(contrast_0=contrast[0], contrast_8_80=np.mean(contrast[8:], axis=0).tolist(),
                   source_r_0=corr[0], source_r_median_8_80=np.median(corr[8:], axis=0).tolist(),
                   track_0_8=track(steps[:2]), track_8_40=track(steps[2:10]),
                   track_40_80=track(steps[10:]))
        if fixed:
            long = track(fixed)
            del long["anchor_net_px"]  # Each match here starts from the same frame.
            row["track_fixed_8_to_12_through_80"] = long
    return row


def main():
    ref = REFS["30"]
    for key in ("prompt", "images", "negative", "preset", "pipeline", "settings", "engine",
                "engine_options"):
        assert all(r[key] == ref[key] for r in REFS.values()), key
    photo = ROOT / "input-image.png"
    assert digest(photo) == ref["images"]["image"]
    assert (ROOT / "prompt.txt").read_text().rstrip("\n") == ref["prompt"]
    src = np.array(Image.open(photo).convert("RGB"))
    bands = [band(crop(src, b)) for b in BOXES[:3]]
    results = {"selected": ref["commit"], "vae_14_vs_30": compare_exports(),
               "boxes_left_right_trunk_face": BOXES,
               "clips": {n: analyze(n, r, bands) for n, r in REFS.items()}}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
