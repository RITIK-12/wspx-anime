# Run 5 | What changed when Wan drew the whole scene?

**Final review · December 13, 2026 · wspx 0.4.0 · GPT-6.3 Astra · one H100**

> **In this repository:** Astra's clip archive and the exported weights are not published, so links to them appear as plain text. The full record is in [trace.md](trace.md).

**Freeze render 30, `fe9dbfa`, for independent testing.** It gives the best combination of an anime character, a legible painted environment, the requested gesture and a steady camera on the development shot. Fine branches reappear where Run 4 blended pink and cream into soft patches. The trunk is still too dark, the face visibly changes style just after the opening, and the branch motion requested in the prompt is missing.


**Use the exported patch `wan22-run5-scene-fe9dbfa`.** The saved session ends on `6f066f9`, a later scale experiment that never produced a video. Using the session head would test a different model.

This independent review covers the full saved session, including work after Astra’s [interim report](report.md). I checked the trace against the commit history, raw video files and downloaded weights. I also measured all 972 decoded frames across 12 clips. No new video was generated. All results here concern one repeatedly used image, prompt and seed.

## What the experiment established

**The strongest finding is that image conditioning alone can change how this Wan checkpoint renders the same request.** The unchanged base produces a largely photographic video. With six modified convolution weights in the VAE image encoder, the same denoisers produce a sustained illustrated character, a more coherent painted canopy and recognizable action. The intervention acts on the representation of the input image before video generation.

Three claims have different levels of support.

| Claim | Verdict | Evidence and limit |
|---|---|---|
| Wan can be made to draw this shot through a frozen weight change | Strong evidence on this example | Same request and seed, original denoisers and decoder, independently verified export and matching video. |
| The edit affects more than the person | Supported on this scene | Branch contrast and alignment improve in the video. The effect survives an encoder probe on a canopy crop with no person. No independent scene has been tested with this patch. |
| Wan acquired a general, prompt-controlled anime capability | Open | All full renders requested anime. The image encoder receives the image. The experiment cannot tell whether the edit respects an instruction to keep a scene photographic, or whether it transfers to unfamiliar inputs. |

The [brief](../../plans/03-run5-astra.md) asked for anime throughout the shot, scene preservation and appropriate motion. Run 5 makes real progress on the first two. The difference between **drawing the environment** and **animating the environment** is the main unresolved result.

## Watch the selected clip

| Frames at 16 fps | What happens | Assessment against the [prompt](../../prompt.txt) |
|---|---|---|
| 0–3 | The canopy and tree fork are already legible. The face starts textured and photo-derived, then the eyes, jaw, hair and beard snap into clearer outlines. | A faster transition than Run 4, with a larger initial jump. The opening still breaks visual continuity. |
| 4–23 | A smile forms early. The gaze comes closer to the viewer around 18–23. The shirt, beard, low viewing angle and fork behind the shoulder remain recognizable. | Good character design. The expression leads the turn, and the likeness is approximate. |
| 24–41 | The head dips, the hand leaves the trunk around 30–32 and reaches the hair around 37–41. | The action reads clearly. The fingers and contact with bark and hair are less convincing. |
| 42–80 | The hand rests behind the head for much of the remaining shot, then slides away. Petals pass in front of the tree and shirt. | The shot stays planted. The prolonged hold weakens the hair sweep. Visible petals supply movement while the main branches stay fixed. |

## Where the bokeh-like appearance comes from

Astra encoded the input and decoded it immediately with the same base decoder. This bypasses video denoising. The Run 4 reconstruction already loses twig boundaries and bark contrast. Run 5 restores part of both. That puts at least one source of the blur upstream of video generation. A deliberate depth-of-field effect, a face detector, or an attention mechanism choosing to ignore the tree would require additional evidence.

Inspect the reconstruction crops. Rows show base Wan, Run 4 and Run 5. Columns show the two canopy regions, trunk and head.

### Did Run 5 restore the original branches or just increase contrast?

I recomputed Astra’s local contrast measurement and added a check against the source photograph. For each fixed region I subtracted a 17×17 box average from a 5×5 average of mean RGB. The RMS of this band measures local contrast. Its Pearson correlation with the same band in the input measures whether light and dark structures occur in the same places.

| Region | Wan contrast | Run 4 | Run 5 | Gap to Wan closed | Source correlation, Run 4 → Run 5 |
|---|---:|---:|---:|---:|---:|
| Left canopy | 21.33 | 7.68 | 14.95 | 53% | 0.55 → 0.89 |
| Upper-right canopy | 27.85 | 10.31 | 20.56 | 58% | 0.67 → 0.92 |
| Trunk | 8.85 | 2.22 | 4.07 | 28% | 0.22 → 0.73 |

Contrast is the mean over frames 8–80 on a 0–255 scale. Correlation is the median over the same frames. Gap closed is (Run 5 − Run 4) / (Wan − Run 4). The photographic base supplies a descriptive reference for contrast. Matching it perfectly is not an artistic objective.

**The branch locations survive better as well as becoming clearer.** A uniform contrast boost alone would leave the correlation unchanged. The trunk is especially revealing. Its contours line up far better, yet its contrast remains below half the photographic reference. This matches the dark, soft mass still visible behind the head.

The fixed-coordinate comparison is useful because 14 and 30 hold the shot steady. A moving camera would lower the correlation even with intact geometry. A still photograph could score extremely well. In fact, the largely photographic 22 and 23 scored around 0.93–0.95 on the two canopy regions. These numbers measure structure, not anime quality or scene understanding.

### Did the environment move?

I repeated the archived late-motion check across the full clip. Every four frames, I matched 12 canopy windows and subtracted the median shift of three trunk windows. I also compared every fourth frame from 12 through 80 directly with frame 8 to catch slow drift that could round to zero over shorter intervals.

| Comparison | Run 4, 14 | Run 5, 30 |
|---|---:|---:|
| Consecutive four-frame steps, frames 0–40 | 0 of 120 valid matches moved | 0 of 120 moved |
| Consecutive four-frame steps, frames 40–80 | 0 of 120 moved | 0 of 118 moved |
| Frame 8 against later frames, 216 possible | 0 of 216 moved | 0 of 214 moved |

**No whole-pixel displacement relative to the trunk appeared in any reliable match for 30.** The second comparison also found no accumulated shift. The method can miss subpixel motion, small changes inside a window, and movement between samples. The windows overlap in time and space. They are repeated measurements of one shot.

There is real pixel change beyond the opening. In decoded frames 40–80, average adjacent RGB change rose from 1.49 to 2.37 across the frame. In 30, the fixed face area measured 12.04 and the two canopy areas measured just 0.49 and 0.83. The moving actor and falling petals explain why the clip feels alive even though the matched canopy stays planted. At the opening, face-area change from frame 0 to 1 grew from **3.68 to 27.08**. A shorter transition comes with a more abrupt first step. These fixed boxes also capture movement through their boundaries.

## How Astra got there

The successful path used a failed video as a source of information. [Run 2’s notes](../run2/notes.md) record that an unstable edit produced a useful anime drawing after a damaged opening. Astra aligned frame 16 of that render, 09, to the original photo and used it to guide the encoder behind clip 10. Frame 7 of clip 10 then supplied a drawing for Run 5. This is how an early discarded branch still influenced the final model.

1. **Clip 25 started again from Wan’s base weights.** Astra used the aligned drawing where useful contours survived. Where the drawing would wipe out fine texture, it built a target from the source with simplified tones, stronger color and narrow dark edges. This kept the original positions of branches. The resulting video had a detailed environment, but the view drifted.
2. **Clip 28 started from the Run 4 selection.** Astra borrowed features from 25 in regions rich in local contrast and protected smoother regions of 14. The character had strong cel shading, but the gaze and tree were weaker. Clip 29 added contrast and introduced smearing.
3. **Clip 30 reversed the transfer.** Starting from 25, Astra protected its detailed regions and moved smoother regions toward 28. Local contrast determined the weighting while fitting. The saved parent of 30 is 25. Clip 28 contributed information across branches. Clip 29 contributed no weights.
4. **Clip 31 tested half of the change from 25 to 30.** More movement returned along with substantial framing drift and a weaker smile. This made 30 the better match for the static-camera request.

For the six writes, Astra fitted residuals with closed-form, regularized least squares on 3×3 neighborhoods and spatial differences. It truncated the solutions to low rank and updated each layer before measuring the next. The selected correction used four related views and ranks 48/16. Method and parameters give the target formula and regularization settings.

The process used **one external example, multiple derived targets, repeated video feedback and explicit fitting**. No backpropagation, gradient descent, external teacher, runtime mask, reference drawing or prompt rewrite was required. Calling this a single forward pass or a single weight edit would omit most of the experiment.

## Complete render record

Astra completed both pending Run 4 commits in the specified order before changing any weights. The remaining eight videos were new trials. The first two rows below are saved references. The engine’s motion and flicker values are shown together for traceability. They differ from measurements on decoded MP4s and should be compared within their own series.

| Clip | Commit or tree | Motion | Flicker | What decided the comparison |
|---|---|---:|---:|---|
| 01 | Wan base | 9.48 | 0.28 | Coherent photographic action despite the anime request. |
| 14 | `0ae44a6` | 2.16 | 0.54 | Strong cel character after the opening. Blended canopy, dark trunk, fixed branches. |
| 22 | `cf4c525` | 2.24 | 0.28 | Preservation probe. Soft photographic subject turns away. |
| 23 | `d6341f8` | 1.90 | 0.22 | Palette probe. Better branch separation, smile and hair gesture. Character remained too photographic. |
| 24 | `e316c318…` staged | 20.97 | 50.08 | High-noise conditioning change over 14 collapsed into blue and white, with 21.25% frozen pairs. Discarded. **Flashing imagery. Skip playback.** |
| 25 | `f70c5bb` | 7.38 | 0.42 | Strong painted contours and hair pass. Framing shifts, beard varies, smile weaker. |
| 26 | `6c4330d` | 4.83 | 0.54 | Used early drawing from 25. Subject looks up, opens mouth and turns away. Foliage softens. |
| 27 | `78f47e9` | 4.31 | 0.32 | Smaller opening correction. Better grin, more photographic stubble and eyes. Drift remains. |
| 28 | `3dedce2` | 2.72 | 0.50 | Strong cel planes, hand lift and grin. Gaze mostly away and canopy fixed. |
| 29 | `84d6198` | 2.55 | 0.54 | Contrast improves, hand and face smear later. |
| **30** | **`fe9dbfa`** | **3.88** | **0.37** | **Best balance of style, scene geometry, expression and steady framing.** |
| 31 | `8b8a184` | 5.94 | 0.37 | Half correction. Similar opening canopy, more motion, weaker smile and camera drift. |

The comparison of 25, 30 and 31 is particularly useful. Their opening left-canopy contrast was nearly identical at 13.05, 12.96 and 13.23. Yet in the second half, 25 and 31 had 2.63 and 2.64 px RMS relative canopy movement, while 30 had zero. The trunk itself shifted about 24 and 37 px vertically in 25 and 31 over reliable steps, compared with zero in 30. Astra’s 27 px for 25 includes one interval that failed the anchor check. Parallax, deformation and tracking errors make the extra movement difficult to attribute to wind. Even a very good preview of the first frame could miss this difference.

## What the interim report missed

### Local scale is a concrete transfer risk

The first reconstruction probes already showed that a person was unnecessary for part of the improvement. In a top strip containing only the canopy, left-region contrast rose from 5.72 in 14 to 12.17 in 30. Grayscale and channel reversal preserved much of the improvement. Moving the face by 160 × 48 pixels and aligning the response back yielded a cosine similarity above 0.9999. A shared convolution on a shift aligned to its stride can do this. It is weak evidence for semantic understanding.

**The late probes found a much more informative failure.** After the handoff, Astra measured proportional regions rather than the earlier fixed-size crop. The effect persisted across several ways of shrinking the image. These measurements use luminance and different boxes from the movie audit, so only compare rows within this table.

| Encoder input, same source | Left canopy brightness, 30 | Left contrast, 30 | Left contrast, base VAE | Latent change vs base, RMS |
|---|---:|---:|---:|---:|
| Original | 140.1 | 13.50 | 21.87 | 0.332 |
| 75% size | 114.5 | 9.73 | 20.14 | 0.380 |
| 50% size | 64.9 | 5.47 | 18.47 | 0.481 |
| Half-size scene tiled 2 × 2 on the original canvas | 51.3 | 5.96 | 16.28 | 0.487 |
| Half-size scene enlarged back to original size | 156.3 | 13.94 | 20.96 | 0.296 |

Two details matter. First, the base retained much more contrast on the same small input. Second, restoring the canvas dimensions by tiling did little, while enlarging the scene recovered contrast even though downsampling had already removed information. The tiled region also covers different content, so the test does not isolate scale perfectly. Together the results implicate **the apparent size and spacing of visual features**. A wide shot with small subjects could expose a problem even at the original 720p render setting. That prediction remains untested on video.

There is evidence for where the sensitivity entered. At half scale, the left canopy was already dark in 25 (66.7) and stayed dark in 30 (64.9). It was lighter in 28 (152.0). When Astra replaced each edited layer in 30 with its base counterpart individually, removing the `down_blocks.7.conv2` change raised half-scale contrast from 5.47 to 16.82, the largest recovery. At native size the same removal pushed contrast from 13.50 to 23.33 and changed the intended representation substantially. This layer is a useful lead for understanding the trade-off. The ablation gives no basis for dropping it from the release.

### E2 improved a proxy and never produced a video

Astra fitted three rank-one corrections to 30 in `down_blocks.9.conv2`, `down_blocks.10.conv2` and `conv_out`. The reference for a small image was **the selected model’s full-size reconstruction resized afterward**. A lower error means the two orders of resizing and reconstructing agree more closely. The target contains all the strengths and defects of 30.

| Same scene, luminance RMSE in 0–255 levels | Selected 30 | E2, `6f066f9` |
|---|---:|---:|
| Native size | 0 by definition | 2.78 |
| 50% | 59.33 | 25.99 |
| 37.5% | 64.62 | 26.54 |
| 62.5% | 34.54 | 17.99 |
| 81.25% | 13.88 | 10.48 |
| 120% | 23.32 | 20.61 |

The half-size error fell about **56%**, with brightness recovering from 64.9 to 115.9. The half-size case was part of the fit. Additional probes on flipped, grayscale and canopy-only views also improved, but all reuse this scene. E2 altered native inputs too. On three re-encoded frames from 30, the mean native RGB RMS difference from the parent was 5.0 levels. Earlier alternatives sometimes scored better at small scale while changing native frames much more. There is no rendered evidence that E2 keeps the face, movement or camera behavior. Its passing denoiser replay test bypassed the edited encoder.

## What this says about weight-space programming

**Capability elicitation has the strongest support for the drawing itself.** The useful illustration first appeared inside Wan’s own failed render. The selected model still uses the original video denoisers, text encoder and decoder. A plausible explanation is that modifying image conditioning lets their existing ability to draw compete better with copying the input photograph.

**Representation learning describes part of what Astra actually did.** It constructed targets, solved for new shared feature responses, protected some responses while changing others and used the rendered results to decide what to fit next. Spatially aligned contours mattered in practice. The [Run 4 controls](../run4/report.md) and the photographic 22/23 results also caution against using feature reconstruction alone to select the model. Several ingredients changed together, so the contribution of each remains uncertain.

The two explanations can coexist. The defensible case study is that **an agent used one external image–prompt pair and Wan’s own outputs to fit a frozen image-encoder change that elicited a more complete anime rendering of that scene**. It is too early to claim a newly acquired general skill, an anime switch controlled by language, or better scene understanding. Every earlier trial informed model selection. Unrelated scenes, altered requests and repeated seeds are separate tests. Earlier unseen examples from other checkpoints cannot establish transfer for 30.

## Provenance, compute and handoff

| Record | Verified value |
|---|---|
| Model | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` · bfloat16 serving · `WanImageToVideoPipeline` |
| Request | [Original input](../../input-image.png) and [exact prompt](../../prompt.txt), final preset, seed 0, 1280 × 720, 81 frames at 16 fps, 40 steps, CFG 3.5, flow shift 3, vLLM-Omni with guidance batching |
| Selected | `scene5-open` · `fe9dbfa20570bc9dff3ddb894943ad6169efc42cb0de7deeacf858c79b3a62d0` · tree `841ca8909aef57a8` |
| Render | Job `j_297cd06c5b` · 30.mp4 · SHA-256 `e03ae13f3e3d1c1186ec69d6233ac57cec8bd1ec57bc6f209e6faa0ce9e81267` |
| Export | `wan22-run5-scene-fe9dbfa` · tensor manifest · complete VAE payload, approximately 484 MiB |
| Later research head | `s5-scale-research` · `6f066f9` · tree `cd92663ea5dec1f6` · no corresponding video |

The saved requests and hashes match on all 12 clips, including the preset negative text and empty override. That checks the request. How the backend applied the negative text remains unverified. No text-only request ran.

**Weights.** The bundle verifier passed both manifests, all 12 videos and all 194 tensor hashes in the downloaded patch. The lab’s base comparison identified six edited encoder tensors. Independently, I compared the downloaded Run 4 and Run 5 payloads. Exactly six of 194 tensors differed, exclusively in temporal slice `[:, :, 2, :, :]` of `encoder.down_blocks.{7,9,10}.conv2.weight`, `encoder.mid_block.resnets.{0,1}.conv2.weight` and `encoder.conv_out.weight`. In total 6,716,797 of 126,892,531 stored VAE values differed between exports. That is a **Run 4 versus Run 5** count. Neither the size of this patch nor the size of the changed slice represents the memory needed to run Wan.

**Timing.** Two interrupted starts preceded the main continuation. From 12:45:35 to 16:46:05 Pacific time the cumulative GPU clock rose from 755.7 to 995.8 minutes, about 240 minutes for the main continuation. The 996-minute cap spans the shared session. The ten job-launch to saved-render intervals totaled approximately 160 minutes, with a median of 15.9 minutes. After 25 the lab lost its heartbeat and restarted in 255 seconds. The completed render was retained.

**Why the reports differ.** Astra exported the chosen patch, verified it and wrote a summary at turn 218. A wall-clock reminder said 50 minutes remained while the GPU budget showed about 21. Astra continued with scale probes on a separate branch. At 16:32:42 the gateway declined the next call because $150.6206 spent or held plus a maximum reservation of $22.2145 exceeded the $172.78 session limit by about $0.055. These were cumulative reservation figures, not a Run 5 bill. The last test reported 13 GPU minutes left. The session then reached its GPU limit without another report. The saved branch map still points `scene5-open` to the verified selection.

### Reproduce the audit offline

With the original local exports and extracted evidence bundle present, run from the repository root. The first command uses the Python standard library. The second needs NumPy, SciPy, Pillow and PyAV. Neither contacts the lab.

```sh
python3 run5/astra5-complete/verify.py run5/patch-fe9dbfa/wan22-run5-scene-fe9dbfa
python3 run5/audit.py
```

[Audit code](audit.py) · [Numeric results](audit.json) · [Session snapshot](session.json) · [Main trace](trace.md)

The audit validates the input, settings, MP4 copies and both exported VAE payloads. It measures mean absolute RGB change on decoded frames and reproduces normalized cross-correlation with 80 × 64 canopy windows, a 16 px search radius and a 0.8 correlation threshold. At least two trunk anchors must be reliable. Boundary hits are excluded. The first three boxes in the audit are left canopy, right canopy and trunk. The fourth is the fixed face region.

Trace locations in the saved Markdown are useful for review. Lines 720–1752 cover the pending jobs and high-noise trial, 2154–5376 cover the seven later renders and measurements, 5459–6095 cover verification and the first handoff, 6326–6402 contain the scale and layer probes, 6567–6870 define the cross-check and E2 results, and 6879–6962 record the research branch, canary and termination.

## Recommendation for the first independent test

Freeze **30** before seeing new results. Eight image–prompt pairs are a useful first screen. Keep the two human, two illustrated, two landscape and two abstract cases, but vary **apparent feature size** within each pair at the same output resolution. Include a scene with no person and a fixed reference point beside something that should move. Separate already-anime preservation from conversion of another illustration style. Treat abstract art as a stress test for unwanted changes in composition.

For the two remaining requests, I would reuse two images with matched prompts asking for a photographic result. This checks whether the edit obeys the style request or pushes everything toward anime. Use the same negative-prompt policy for both models and avoid a negative that forbids photography on those controls. Compare base and frozen 30 under matching settings, conceal model identity during review and score the opening, style, scene structure, requested motion and camera separately. If a text-only path bypasses the image encoder, it never uses these six weights. Report any such trials separately. No independent test was run for this review.
