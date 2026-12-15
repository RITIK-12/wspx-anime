"""Demo video: 5 s card with the input image and the prompt, then base Wan and the weight-edited
Wan playing side by side, frame-locked (both are 81 frames at 16 fps), then a 1 s hold.

    ../wspx/.venv/bin/python scripts/make_demo.py videos/13-ae07f8e-run3-best.mp4 ae07f8e videos/demo-base-vs-ae07f8e.mp4

For another input, also give the base video, the input image and the prompt file:

    ../wspx/.venv/bin/python scripts/make_demo.py EDITED.mp4 ae07f8e OUT.mp4 --base BASE.mp4 \
        --image IMAGE.png --prompt PROMPT.txt
"""

import argparse
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("edited", type=Path)
ap.add_argument("commit")
ap.add_argument("out", type=Path)
ap.add_argument("--base", type=Path, default=ROOT / "videos" / "01-base-wan.mp4")
ap.add_argument("--image", type=Path, default=ROOT / "input-image.png")
ap.add_argument("--prompt", type=Path, default=ROOT / "prompt.txt")
args = ap.parse_args()
EDITED, COMMIT, OUT, BASE = args.edited, args.commit, args.out, args.base
W, H, FPS = 1920, 1080, 16
BG, FG, DIM = (14, 14, 16), (245, 245, 245), (150, 150, 155)
FONTS = Path("/System/Library/Fonts/Supplemental")


def font(size, bold=False):
    return ImageFont.truetype(str(FONTS / ("Arial Bold.ttf" if bold else "Arial.ttf")), size)


def frames(path):
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        out = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
        assert abs(float(s.average_rate) - FPS) < 1e-6, (path, s.average_rate)
    return out


def centred(d, y, text, f, fill):
    d.text(((W - d.textlength(text, font=f)) / 2, y), text, font=f, fill=fill)


def card():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((400, 48), "Input image", font=font(26, True), fill=DIM)
    im.paste(Image.open(args.image).convert("RGB").resize((1120, 630)), (400, 84))
    d.text((160, 742), "Prompt", font=font(26, True), fill=DIM)
    prompt = "“" + args.prompt.read_text().strip() + "”"
    f, y = font(27), 780
    for line in textwrap.wrap(prompt, 118):
        d.text((160, y), line, font=f, fill=FG)
        y += 38
    return np.asarray(im)


def side_by_side(a, b):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    centred(d, 168, "Same input image, prompt, seed and settings. Only the weights differ.", font(30), DIM)
    vw, vh, y = 944, 531, 324
    for x, frame, label in (
        (8, a, "Base Wan2.2-I2V-A14B (no weight edits)"),
        (968, b, f"Weight-edited Wan2.2-I2V-A14B (commit {COMMIT})"),
    ):
        im.paste(Image.fromarray(frame).resize((vw, vh), Image.LANCZOS), (x, y))
        d.text((x + (vw - d.textlength(label, font=font(30, True))) / 2, y - 48), label, font=font(30, True), fill=FG)
    centred(d, y + vh + 34, "1280×720  ·  81 frames at 16 fps (5 s)  ·  40 steps  ·  seed 0  ·  vLLM-Omni", font(24), DIM)
    return np.asarray(im)


base, edited = frames(BASE), frames(EDITED)
assert len(base) == len(edited) == 81, (len(base), len(edited))
with av.open(str(OUT), "w") as c:
    s = c.add_stream("libx264", rate=FPS)
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    s.options = {"crf": "16", "preset": "medium"}
    pics = [card()] * (5 * FPS) + [side_by_side(x, y) for x, y in zip(base, edited)]
    pics += [pics[-1]] * FPS
    for p in pics:
        for pkt in s.encode(av.VideoFrame.from_ndarray(p, format="rgb24")):
            c.mux(pkt)
    for pkt in s.encode():
        c.mux(pkt)
print("wrote", OUT, len(pics), "frames", f"{len(pics) / FPS:.2f} s")
