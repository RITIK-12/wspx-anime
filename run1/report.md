**The best partial result is commit `2b5ce6f`, but it is not the requested anime redraw.** The man remains recognizable, the tree fork stays in place, and the smile, release and hand-through-hair gesture survive. The blossoms are brighter and some fine texture is softer, but the beard still reads as stubble, the shirt shadows are continuous rather than cel-shaded, and the bark still looks photographed.

The kept video is the final render from job **`j_01ea686155`**. Branch `s_3452cb3d` is at that commit with nothing staged.

| Fixed-setting render | Motion¹ | Frozen pairs | Flicker | What changed |
|---|---:|---:|---:|---|
| Base | 9.48 | 0% | 0.28 | Coherent gesture and stable framing, but photographic throughout. |
| Text key/value remap | 15.67 | 0% | 0.31 | Earlier smile, later hand lift and a pullback. Face and tree remained photographic. Discarded. |
| Weaker image conditioning | 2.92 | 0% | 9.70 | The man faded within the first few frames. Frames 40 and 80 were nearly all pale pink blossom shapes. Discarded. |
| **Kept: decoder only** | **9.44** | **0%** | **0.45** | Restored the base composition and gesture timing: hand rising at frame 40, in the hair by the end. Stronger pinks and contrast, but no clean line art. |

¹Mean change between adjacent frames on a 0–255 scale. The failed pink render is why I did not treat “0% frozen” as evidence that the action survived.

**What I learned and edited.** Wan2.2 uses two 14.3B-parameter, 40-block denoisers. `transformer` handles high noise; `transformer_2` takes over below timestep 900/1000. The VAE encodes the source image, whose latent enters each expert through the patch embedding alongside the noisy video and mask. Within the blocks, self-attention relates video patches across space and time, cross-attention reads projected UMT5 text states, and the feed-forward layers update the patch features. The VAE decoder turns the finished latent sequence into pixels.

1. **Text remap:** `concept_remap` on `attn2.to_k` and `attn2.to_v` in high-noise L0–17 and low-noise L0–11, 60 matrices total; strength `1.5`, ridge `0.1`. A step-2 trace found 96% of average cross-attention on padding positions, while `grep prompt(...)` found style-aligned rows in early blocks of both experts. I remapped the existing character, shirt, tree and style concepts toward drawn equivalents, with six motion and camera phrases held as preservation constraints. The render showed the limit of those constraints: preserving the phrases’ projections did **not** preserve framing or gesture timing, and the edit did not change the medium.
2. **Image-conditioning test:** `scale` on `patch_embedding[:,20:36]` by `0.35` and `transformer_2:patch_embedding[:,20:36]` by `0.55`. This tested whether reducing the photograph’s influence would free the model to redraw it. At those strengths it lost the subject, not just the texture. Both scales were removed.
3. **Kept decoder edit:** `scale` on `vae:decoder.up_blocks.3.resnets.{0,1,2}.conv2` by `0.65`, and on `vae:decoder.conv_out` by `1.18`. The aim was to reduce fine reconstruction detail and strengthen tonal separation without touching the denoised trajectory. This gave the modest visual change in the last row. Static and numeric checks passed with no warnings; preservation was assessed on this clip, not on unrelated videos.

**Next experiment:** keep the high-noise image input at full strength. In the low-noise expert, use a matched anime-versus-photo contrast and activation patching to find a block that changes the **cheek shadow and beard boundary** without moving the face or hand. I would test a narrow edit there before another broad remap. Those are more discriminating success criteria than stronger pinks or reduced texture.

All four renders used the supplied prompt verbatim, image, `final` preset and seed 0, without a negative-prompt override. One reproducibility caveat: the lab reports that its vLLM-Omni renderer does not accept `negative_prompt`, so I cannot verify that the preset’s negative text was applied internally. Patch and bundle export also failed because the exporter did not recognize the Diffusers model config; the verified workspace commit is the saved weight result.

