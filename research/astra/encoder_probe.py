"""Offline study of the difference between saved R4 and R5 encoders. Run from project root.
Uses CPU only. The inputs are fixed 320x240 crops, used here for diagnostics only.
HF_HUB_OFFLINE=1 ../wspx/.venv/bin/python -u research/astra/encoder_probe.py > research/astra/encoder_probe.json
"""

import json
import sys
import time
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import AutoencoderKLWan
from PIL import Image
from safetensors.torch import load_file
from torch.nn import functional as F

torch.set_num_threads(3)
torch.set_grad_enabled(False)
cfg = {
    "_class_name": "AutoencoderKLWan",
    "_diffusers_version": "0.35.0.dev0",
    "attn_scales": [],
    "base_dim": 96,
    "dim_mult": [1, 2, 4, 4],
    "dropout": 0,
    "latents_mean": [
        -0.7571,
        -0.7089,
        -0.9113,
        0.1075,
        -0.1745,
        0.9653,
        -0.1517,
        1.5508,
        0.4134,
        -0.0715,
        0.5517,
        -0.3632,
        -0.1922,
        -0.9497,
        0.2503,
        -0.2921,
    ],
    "latents_std": [
        2.8184,
        1.4541,
        2.3275,
        2.6558,
        1.2196,
        1.7708,
        2.6052,
        2.0743,
        3.2687,
        2.1526,
        2.8652,
        1.5579,
        1.6382,
        1.1253,
        2.8251,
        1.916,
    ],
    "num_res_blocks": 2,
    "temperal_downsample": [False, True, True],
    "z_dim": 16,
}
with torch.device("meta"):
    model = AutoencoderKLWan.from_config(cfg)
model.eval()


def state(i):
    return load_file(str(next(Path(f"traces/run{i}").glob("patch-*/*/vae/patch.safetensors"))))


a = state(4)
b = state(5)
changed = [k for k in a if not torch.equal(a[k], b[k])]
assert len(changed) == 6 and all(k.startswith("encoder.") for k in changed)
model.load_state_dict(a, assign=True, strict=True)


def switch(d):
    for k in changed:
        model.get_parameter(k).copy_(d[k])


# load_state_dict(assign=True) shares storage, so preserve both sets of six explicitly
a = {k: a[k].clone() for k in changed}
b = {k: b[k].clone() for k in changed}
std = torch.tensor(cfg["latents_std"])[None, :, None, None, None]
mu = torch.tensor(cfg["latents_mean"])[None, :, None, None, None]


def get(src):
    return (model.encode((2 * src - 1).unsqueeze(2)).latent_dist.mean - mu) / std


def rms(t):
    return t.square().mean().sqrt().item()


def latents(img):
    switch(a)
    za = get(img)
    switch(b)
    return torch.stack([za, get(img)])


def ratio(x, y):
    return rms(x - y) / rms(y)


def cos(x, y):
    return F.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()


paths = (
    [Path("input-image.png")]
    + sorted(Path("videos/eval8/inputs").glob("*.png"))
    + sorted(Path("inputs/inputs").glob("*.png"))
)
assert len(paths) == 14
if __name__ == "__main__":
    results = {}
    means = {}
    for idx, p in enumerate(paths):
        start = time.time()
        im = Image.open(p).convert("RGB")
        assert im.size == (1280, 720)
        x = (
            torch.from_numpy(np.array(im.crop((480, 240, 800, 480))))
            .permute(2, 0, 1)[None]
            .float()
            / 255
        )
        # Keep the mean unchanged for a detail intervention. The uniform RGB shift
        # uses the same contrast-compressed reference, avoiding any clipping.
        neutral = 0.8 * x + 0.1
        smooth = F.avg_pool2d(F.pad(neutral, (2,) * 4, mode="replicate"), 5, stride=1)
        smooth = smooth + (neutral - smooth).mean((2, 3), keepdim=True)
        strength = min(0.095, rms(smooth - neutral))
        dark = neutral - strength
        light = neutral + strength
        smooth = neutral + (smooth - neutral) * (strength / rms(smooth - neutral))
        assert (
            abs((neutral - smooth).mean().item()) < 1e-5
            and smooth.min() >= 0
            and smooth.max() <= 1
        )
        conds = {
            "native": x,
            "reference": neutral,
            "dark": dark,
            "light": light,
            "smoothed": smooth,
        }
        for k in ("dark", "light", "smoothed"):
            assert abs(rms(conds[k] - neutral) - strength) < 1e-6
        z = {k: latents(v) for k, v in conds.items()}
        delta = {k: v[1] - v[0] for k, v in z.items()}
        r = delta["reference"]

        def centered(x):
            return x - x.mean((-1, -2), keepdim=True)

        means[p.stem] = delta["native"].mean((-1, -2)).flatten()
        row = {
            "delta_rms": {k: rms(v) for k, v in delta.items()},
            "cosine_with_reference": {k: cos(v, r) for k, v in delta.items()},
            "relative_change": {k: ratio(v, r) for k, v in delta.items()},
            "relative_change_centered": {
                k: ratio(centered(v), centered(r)) for k, v in delta.items()
            },
            "pixel_rms_from_reference": {k: rms(v - neutral) for k, v in conds.items()},
            "change_4": {k: rms(v[0] - z["reference"][0]) for k, v in z.items()},
            "change_5": {k: rms(v[1] - z["reference"][1]) for k, v in z.items()},
            "native_spatial_mean_energy_fraction": (
                rms(means[p.stem]) / rms(delta["native"])
            )
            ** 2,
            "native_delta_mean": means[p.stem].tolist(),
        }
        if idx == 0:
            row["repeat_error"] = rms(z["native"] - latents(x))
            assert row["repeat_error"] < 1e-5
        results[p.stem] = row
        print(
            p.stem,
            round(time.time() - start, 1),
            row["relative_change"],
            file=sys.stderr,
            flush=True,
        )
    for k, v in means.items():
        leave_out = torch.stack([x for key, x in means.items() if key != k]).mean(0)
        results[k]["cosine_other_means"] = cos(v, leave_out)
        results[k]["fraction_explained_by_other_means"] = (
            1
            - (
                rms(v - leave_out) ** 2
                + (results[k]["delta_rms"]["native"] ** 2 - rms(v) ** 2)
            )
            / results[k]["delta_rms"]["native"] ** 2
        )
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "diffusers": diffusers.__version__,
                "dtype": "float32",
                "images": results,
            },
            indent=2,
        )
    )
