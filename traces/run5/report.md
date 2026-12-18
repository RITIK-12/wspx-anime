## Run 5 complete — selected `fe9dbfa`

**The whole scene is substantially closer to anime.** The edited model produces a more coherent illustrated character and painted environment, with much clearer cherry blossom clusters and visible fine branches. It preserves the tree fork, clothing, smile and hand-to-hair gesture.

It is a meaningful improvement over Run 4, **but it does not completely solve the first-frame transition or environmental animation.**

### Deliverables

- **`wan22-fe9dbfa.mp4`** — attached, unmodified selected render.
- **`run5-scene-fe9dbfa.zip`** — attached, containing the comparison videos, both manifests, measurements, experiment report and verification script.
- **Weight patch** — exported and retained separately, 484.1 MB.

Download the weights:

```bash
wspx export get s_3452cb3d wan22-run5-scene-fe9dbfa
```

Verify the downloaded patch from the extracted comparison archive:

```bash
python verify.py /path/to/downloaded/patch
```

## Results

I completed ten new full renders, including both pending commits in the requested order. All used the unchanged image, prompt, preset, engine and seed.

| Render | Commit | Motion | Flicker | Assessment |
|---|---|---:|---:|---|
| Original Wan | Base | 9.48 | 0.28 | Photographic |
| Run 4 checkpoint | `0ae44a6` | 2.16 | 0.54 | Drawn character, blurred environment |
| Preservation probe | `cf4c525` | 2.24 | 0.28 | Softer, more photographic character |
| Palette probe | `d6341f8` | 1.90 | 0.22 | Better background separation, insufficient anime character |
| Painted-contour edit | `f70c5bb` | 7.38 | 0.42 | Strong environmental detail and movement, camera drift |
| Detail restoration | `3dedce2` | 2.72 | 0.50 | Strong cel shading, less convincing turn |
| **Selected** | **`fe9dbfa`** | **3.88** | **0.37** | **Best combination of character, environment, expression and framing** |
| Half-strength control | `8b8a184` | 5.94 | 0.37 | More movement, weaker smile and camera stability |

The selected video has zero fully frozen frame pairs. That does not mean every part of the scene moves appropriately.

### What caused the bokeh-like effect?

I found that much of the degradation was already present **in the image encoder's reconstruction, before denoising**. The previous edit suppressed medium-scale structure in the blossoms and bark. Wan subsequently recovered considerably more detail in the character than in the surroundings.

I measured local contrast at the spatial scale where branches and blossom clusters become distinguishable:

| Region | Original Wan | Run 4 | Run 5 selected |
|---|---:|---:|---:|
| Left canopy | 21.3 | 7.7 | **15.0** |
| Right canopy | 27.9 | 10.3 | **20.6** |
| Trunk | 8.9 | 2.2 | **4.1** |

These are measurements over frames 8–80, not anime-quality scores. They support the visual finding that the new edit restores substantial environmental structure. The trunk remains softer than desired.

## What I changed

The selected patch changes six shared convolutional weights in Wan's VAE image encoder:

- `down_blocks.{7,9,10}.conv2`
- `mid_block.resnets.{0,1}.conv2`
- `conv_out`

I used gradient-free, reduced-rank closed-form corrections, combining Wan's own illustrated outputs with contour-preserving measurements of the original image. The important change was protecting dense spatial detail while transferring illustrated features into smoother regions.

Both denoisers, the text encoder and the VAE decoder remain at their original weights. No runtime masks, additional references, fitting or prompt rewriting are required.

## Remaining limitations

- **Opening:** Frame 0 still has a scratchy, photo-derived appearance. The cleaner anime character emerges around frames 1–3.
- **Environment:** Falling petals are visible, but the branches remain nearly stationary. All 118 valid late canopy displacement comparisons measured zero integer displacement.
- **Action:** The smile begins slightly early, and the hand rests behind the head longer than requested.
- **Generalization:** The detail improvement survived several derived crops, grayscale and channel changes, including an upper-canopy crop containing no actor. It weakened substantially at half resolution. These are encouraging but limited tests of the same source image.
- **Prompt selectivity:** This is an image-encoder edit, not a learned anime-request switch. It may affect non-anime image requests, and it cannot improve a text-only inference path that bypasses the image encoder.

Independent testing on unfamiliar inputs is still necessary.

## Verification

| Item | Status |
|---|---|
| Selected commit | `fe9dbfa` |
| Branch | `scene5-open` |
| Weight tree | `841ca8909aef57a8` |
| Static, numeric and smoke checks | Passed |
| Paired denoiser canary | 2/2 passed |
| Exported VAE tensor hashes | 194/194 verified on local export |
| Tensors differing from base | Exactly 6 |
| Selected MP4 against cached render | Byte-identical |
| Working tree | Clean |

The denoiser canary does not exercise encoder modifications; the full-video comparisons are the evidence for selection.

**My recommendation is to retain `fe9dbfa` as the new experimental checkpoint.** Run 5 demonstrates that improving the painted surroundings does not require sacrificing the illustrated character or stable composition. The next unresolved problem is achieving that same visual quality immediately at frame zero while allowing the environment to move independently.

**Delivered to the model:**

> You ended your turn, but the session is not over: 0h 50m of wall-clock time are left.
> Keep working (edit, measure, learn) until less than 10 minutes are left, then write your
> final report. If your last idea failed, take what it taught you and try the next one.

