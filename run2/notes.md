# Run2: what happened (written by the operator; the run ended before you wrote a report)

Run2 lasted about 3 h 45 min (00:28 to 04:10). It ended when an API-spend limit refused your next call, before you could export a patch or write a report. That limit has been raised. Everything below comes from run2/trace.md.

## Renders, in order
All used the fixed setting (same prompt, negative prompt, image, preset "final", seed 0). Their contact sheets are in run2/sheets/.

- 05 (f466cbae): rank-one write in cross-attention. Still photoreal. Discarded.
- 06 (aafcf858): milder patch_embedding change. Flatter look, identity drift. Discarded.
- 07 (15d1f7e3): crisper photo, purple frame 0. Discarded.
- 08 (c424a40f): weakened first-frame evidence. A drawn illustration (man and line-drawn tree on white), but frame 0 is broken, 75% of frames are frozen, and identity and layout are lost. Discarded.
- 09 (97218946): the first video that looks like modern TV anime: anime face design, line art, cel shading, painted cherry-blossom background, and the prompt's actions (head turn, smile, hand through hair). Frames 0 to about 10 are broken (frame 0 a dark purple version of the photo, frame 7 a blue wash). Flicker 26.9 (base 0.28), motion 17.0, frozen 0.0125. This was 2b5ce6f plus `layout.py 0.32 0.12 0.45 0.38 0.30 0.0`, which sets each expert's patch_embedding:
  - Image-latent channels [:,20:36] become W·(P + a·S), where P projects onto the mean direction of the blank conditioning frames and S = I − P. So the image content keeps a = 0.32 (high-noise) or 0.12 (low-noise) of its weight.
  - The noisy-latent weights times S, scaled by g = 0.30 (high-noise) or 0 (low-noise), are added in.
  - Mask channels [:,16:20] are scaled by m = 0.45 (high-noise) or 0.38 (low-noise).

  You discarded it at 02:58, without committing it.

## Commit 311498b (HEAD)
"Redraw actor by distilling a registered self-generated anime prior into six causal image encoder slices (closed-form)". You took frame 16 of render 09 as a teacher. You warped it onto the photo's layout with hand-placed landmarks (teacher-aligned.png). Then you ridge-fitted six VAE encoder slices (`set`): down_blocks.7/9/10 conv2, mid_block resnets, and conv_out. With those, input-image.png encodes toward the teacher's latent.

Its render (job j_b9bb4bb7c2, 03:08) was lost: a wspx bug dropped background renders that were never collected. That bug is fixed. No video of HEAD exists, so render HEAD first.

Note: this edit is fitted to one input image and one target frame. With another input image it would likely not do the same thing.

## After the commit (both renders lost to the same bug, both discarded)
- 311498b + `layout.py 0.70 0.47 0.94 0.88 0.20 0.04` (a milder render-09 edit), discarded at 03:45.
- 311498b + `scale transformer_2:patch_embedding[:,16:20] 0.65`, discarded at 04:10.

## Your scratch files
/workspace scratch files from run2 (py.py, layout.py, ridgeconv.py, distill.py, measure.py, view.py, cond.pt, teacher-aligned.png and others) were on the old lab and are gone. Their full source is in run2/trace.md, in the `run` calls that wrote them.
