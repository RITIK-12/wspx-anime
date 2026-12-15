"""Recheck crop findings on full 1280x720 frames. No sampling, rendering, or fitting.
Uses encoder_probe.py for model initialization. Run from the project root.
HF_HUB_OFFLINE=1 ../wspx/.venv/bin/python -u research/astra/full_probe.py > research/astra/full_probe.json
"""

import json
import sys
import time
import types

from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d
from encoder_probe import (
    F,
    Image,
    a,
    b,
    latents,
    model,
    mu,
    np,
    paths,
    rms,
    std,
    switch,
    torch,
)


def as_tensor(p):
    return (
        torch.from_numpy(np.array(Image.open(p).convert("RGB")))
        .permute(2, 0, 1)[None]
        .float()
        / 255
    )


# At T=1 the earlier planes see zeros. Avoid allocating the recurrent cache for a single image.
def spatial(self, x, cache_x=None):
    assert x.shape[2] == 1 and cache_x is None
    assert self._padding[4] == self.kernel_size[0] - 1
    return F.conv2d(
        x[:, :, 0],
        self.weight[:, :, -1],
        self.bias,
        padding=(self._padding[2], self._padding[0]),
    ).unsqueeze(2)


def change_fast(on):
    for layer in model.encoder.modules():
        if isinstance(layer, WanCausalConv3d):
            layer.forward = types.MethodType(
                spatial if on else WanCausalConv3d.forward, layer
            )


def fast(x):
    z = model.quant_conv(model.encoder((2 * x - 1).unsqueeze(2)))[:, :16]
    return (z - mu) / std


def dfast(x):
    switch(a)
    v = fast(x)
    switch(b)
    return fast(x) - v


def measure(v):
    return {
        "mean": v.mean((0, 2, 3, 4)).tolist(),
        "rms": rms(v),
        "energy": (rms(v.mean((-1, -2))) / rms(v)) ** 2,
    }


if __name__ == "__main__":
    test = as_tensor(paths[0])[:, :, 240:480, 480:800]
    ref = latents(test)
    change_fast(True)
    switch(a)
    za = fast(test)
    switch(b)
    zb = fast(test)
    err = rms(torch.stack([za, zb]) - ref)
    print("Reference test error", err, file=sys.stderr, flush=True)
    assert err < 0.0001
    report = {"max_check_rms": err, "images": {}}
    for p in paths:
        t = time.time()
        x = as_tensor(p)
        y = dfast(x)
        assert y.shape == (1, 16, 1, 90, 160)
        report["images"][p.stem] = {
            "full": measure(y),
            "center": measure(y[..., 30:60, 60:100]),
        }
        print(
            p.stem,
            round(time.time() - t, 1),
            round(rms(y), 4),
            file=sys.stderr,
            flush=True,
        )
        if p == paths[0]:
            for k, v in [
                ("mirror", x.flip(3)),
                ("half", F.interpolate(x, scale_factor=0.5, mode="area")),
                ("smoothed", F.avg_pool2d(F.pad(x, (2,) * 4, mode="replicate"), 5, 1)),
            ]:
                report["images"][p.stem][k] = measure(dfast(v))
        print(
            json.dumps({p.stem: report["images"][p.stem]}), file=sys.stderr, flush=True
        )
    print(json.dumps(report, indent=2))
