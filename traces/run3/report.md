# Run3 final report (astra, gpt-6.2-astra; copied from run3/trace.md)

**Best commit: `ae07f8e`.** The actor reads as modern TV anime from about frame 6 onward: his eyes and mouth have clean contours, his hair and beard form solid shapes, and his shirt has distinct cel-shadow regions. He turns toward the camera, smiles, releases the trunk and runs his hand through his hair. The tree fork and camera position stay stable.

**It is not yet an anime redraw for all five seconds.** Frame 0 is a blurred photographic face that resolves into a drawing over the next several frames. The canopy remains mottled, the trunk is too dark, and the branches move less than in the base video. I kept this commit for the clearer expression and less abrupt opening transition, not because it solved the background.

The video `ae07f8e.mp4` and detailed report `run3-report.md` are attached. The branch `s_3452cb3d` is clean at `ae07f8e`. Download the exported patch with:

```sh
wspx export get s_3452cb3d wan22-anime-run3-ae07f8e
```

### Fixed-setting render comparison

| Weights | Motion | Frozen pairs | Flicker | Visual result |
|---|---:|---:|---:|---|
| Base | 9.48 | 0% | 0.28 | Coherent gesture; photographic throughout. |
| Run 2, render 09 | 17.01 | 1.25% | 26.90 | Strongest painted scene after the opening, but dark and blue frames interrupt it and the layout changes. |
| Starting HEAD `311498b` | 2.16 | 0% | 0.84 | Recognizable drawn actor after a soft photographic opening; mottled blossoms. |
| Blank-conditioning edit | 21.24 | 0% | 30.48 | Later illustration, but a purple opening, blue wash and changed framing. Discarded. |
| Low-noise output edit | 2.71 | 0% | 1.70 | Gesture survived, but frame 0 still looked photographic and flicker increased. Discarded. |
| **Kept `ae07f8e`** | **1.97** | **0%** | **0.69** | Clearer turn toward the viewer, smile and hand-to-hair action; smaller opening transition, not its elimination. |

### What the edits established

1. **Weakening the photograph is not enough.** I changed the image slice, mask slice and bias of both experts’ `patch_embedding` tensors with six `set` operations. Unlike simple attenuation, these writes preserved the measured mean embedding of blank future frames. The later illustration showed that the prompt could drive the medium, but the damaged opening showed that preserving the blank mean did not preserve temporal coherence.
2. **A better encoder reconstruction needs the right target.** I tested four closed-form writes to current-time slices of encoder `down_blocks.{9,10}.conv1`, `mid_block.resnets.1.conv1` and `conv_out`. The reconstruction preview remained photographic, so I discarded them before spending a full render. A separate numerical sweep found that fitting a close face reconstruction through `conv_out` alone required several times the tensor’s original norm.
3. **A better prediction at one denoising step did not guarantee a better video.** A rank-40 ridge write to `transformer_2:proj_out` reduced the first-frame face residual to 43% of its unedited value at a held-out step. In the rendered video it did not produce a drawn opening. I removed it.
4. **The kept edit treats the actor and foliage differently.** I used aligned feature differences for the actor’s contours, but matched feature means and variances for the foliage rather than demanding that individual blossoms coincide. Four `set` operations changed the current-time slices of VAE encoder `down_blocks.10.conv2`, `mid_block.resnets.{0,1}.conv2` and `conv_out`, at ranks 56, 48, 48 and 16. Both denoisers remain at their original weights. Static and numeric checks passed without warnings. In a fixed face crop, mean RGB change from frame 0 to frame 6 fell from **66.85 to 58.07** relative to `311498b`—evidence of a smaller transition, not a measure of anime quality.

All renders used the specified image, prompt, preset negative, seed and settings. All fits were gradient-free. The kept patch still inherits an image-specific encoder fit; **generalization to other images was not established**.

I would next use the **frame-zero eye, eyelid and beard boundary** as the acceptance test before another full render. A shared encoder edit should produce those contours on held-out poses and face scales while leaving already-drawn patches and blank subsequent frames unchanged. That would test the missing capability more directly than another increase in contrast or conditioning strength.

## Addendum, written in the last GPU minutes

**`ae07f8e` remains the best verified commit for the fixed clip, but it does not achieve anime from frame 0.** The later frames have a cel-shaded actor who turns, smiles and brings his hand to his hair in a stable shot. The opening still changes from a blurred photographic face into a drawing, and the canopy looks mottled rather than painted.

I used the remaining lab allocation to measure the actor and canopy separately. Although wall-clock time remained, the lab reported only **35 seconds of GPU time** at the start of the follow-up and **3 seconds** after measurement. I did not stage an edit that could not be rendered and compared.

| Mean absolute RGB change between adjacent frames, 0–255 | Base | Prior `311498b` | Kept `ae07f8e` |
|---|---:|---:|---:|
| Face, frames 0–6 | 8.61 | 20.73 | **18.29** |
| Face, frames 40–80 | 9.16 | 9.82 | **11.31** |
| Upper-left canopy, frames 40–80 | 10.56 | 0.36 | **0.34** |

The opening face changes less abruptly than at `311498b`, but still changes more than twice as much as in base. The late face and canopy measurements explain why **0% frozen frame pairs was misleading**: the actor moves while that part of the canopy is nearly static. These are fixed-region pixel differences, not optical flow or style scores.

That changes the next experiment I would run. I would keep the aligned encoder correction for the face, but fit the foliage correction **only at the first latent time**, constraining its response on subsequent blank-conditioning frames to match the unedited encoder. I would judge it on two independent outcomes: whether the eyelid and beard contours are drawn at frame 0, and whether visible branch sway returns without moving the camera.

The follow-up measurements are saved in `run3/temporal-regions.txt` and appended to `run3/report.md`. HEAD is clean, the exported weights are unchanged, and the patch is available with:

```sh
wspx export get s_3452cb3d wan22-anime-run3-ae07f8e
```
