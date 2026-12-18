# Run 4 final report (astra, gpt-6.3-astra)

Copied verbatim from run4/trace.md: three messages Astra wrote at the end of Run 4 (turns 122, 130 and 135 of the conversation that continued at 14:38 after the 14:27 spend-limit stop). The last one, "final handoff", supersedes the earlier two where they differ.


## Run 4 — final result

**I retained `0ae44a6` as the best verified patch.** The additional full render and two new experimental weight edits improved the evidence, but did not establish a better video. The workspace is clean on `a4-encoder-only`, with nothing staged.

The selected clip produces a convincing anime actor from approximately frame 6 onward. His outlined eyes, shaped hair, beard and cel-shaded shirt survive the turn, smile and hand-through-hair gesture. The camera remains stationary and petals fall.

The two unresolved failures are the **photographic opening and almost motionless branches**. This remains a partial success rather than the requested complete redraw.

### Final deliverables

The updated attachments supersede the earlier evidence archive:

- **`0ae44a6.mp4`** — selected, unmodified final render.
- **`astra4-final-report.md`** — final findings and conclusions.
- **`astra4-final-0ae44a6.zip`** — both manifests, verification script, measurements, eight Run 4 videos, comparison sheets, experimental references and probe source code.
- `manifest.json` and `SHA256SUMS`.

Retrieve the weight patch and optional history:

```sh
wspx export get s_3452cb3d wan22-astra4-encoder-only-0ae44a6
wspx export get s_3452cb3d astra4-history-0ae44a6
```

From the extracted final archive, verify the downloaded patch with:

```sh
python verify.py /path/to/downloaded/patch
```

### What the additional experiments established

**1. Drawing statistics alone were insufficient.**

I rendered a new control, `1094a0e`, starting from untouched Wan weights. It used the same four encoder layers and update budget as the aligned experiment, but learned from global feature means and covariances rather than corresponding spatial locations.

| Measurement | Aligned H2 | Shuffled control | New statistics-only control |
|---|---:|---:|---:|
| Commit | `cb43db9` | `4c5463f` | `1094a0e` |
| Relative weight update | 0.4575 | 0.4584 | 0.4575 |
| Opening conditioning RMS | 0.355 | 0.341 | 0.351 |
| Derived face error, relative to base | 0.808 | 0.817 | 1.098 |
| Whole-frame motion | 2.12 | 2.27 | 7.17 |
| Flicker | 0.24 | 0.28 | 0.24 |
| Appearance | Soft illustration | Soft illustration | Photographic |

The new control retained the smile and hair pass but released the trunk prematurely and looked away. It retained more spatial texture than the aligned fit, so this is informative but not a perfect causal isolation.

**2. The selected patch changes more than photographic detail.**

On four derived scale, crop and color probes, I separated coarse facial structure from fine spatial detail.

| Relative error to Wan's drawing | Selected `0ae44a6` | Strong target-free `6f23504` |
|---|---:|---:|
| Coarse facial structure | **0.611** | 1.120 |
| Fine detail | 0.867 | 0.868 |

Lower is closer to the registered drawing; base is 1.0.

The target-free edit matched the selected patch's fine-detail error almost exactly while remaining photographic. The larger distinction was in broad facial structure. This supports a more specific explanation than simple smoothing.

**3. I found a promising preservation constraint, but it needs a full render.**

Two additional gradient-free experimental commits tested whether an encoder could change photographs while leaving existing drawings relatively undisturbed.

| Encoder probe | Original H2 | Preservation constraint | Plus palette variation |
|---|---:|---:|---:|
| Commit | `cb43db9` | `cf4c525` | `d6341f8` |
| Perturbation on later drawn frames | 0.459 | **0.113** | **0.111** |
| Perturbation after grayscale normalization | 0.407 | 0.291 | **0.101** |
| Derived face error | **0.808** | 0.822 | 0.843 |

The preservation constraint reduced unwanted changes substantially. However, the palette-augmented edit also barely changed some photographic outputs. It may be learning another scene-specific distinction rather than the medium itself.

Both branches are saved and checked. **Neither has a full rendered video, and neither is part of the release.**

### Why the selected result remains unchanged

Compared with Run 3, restoring the base decoder retained the actor's drawing while removing most extreme clipping:

| Measurement | Run 3 | Final Run 4 |
|---|---:|---:|
| Nearly white shirt pixels | 86.65% | **2.90%** |
| Nearly black trunk pixels | 82.25% | **0.001%** |
| Opening face change | 18.29 | **16.22** |
| Late face change | 11.31 | 10.49 |
| Late left-canopy change | 0.34 | 0.32 |
| Flicker | 0.69 | **0.54** |

I also measured canopy displacement relative to trunk movement across twelve local templates. The selected clip had **zero detectable integer displacement across all 120 late comparisons**, whereas base had 1.03 pixels RMS of relative movement. Falling petals do not compensate for the missing branch sway.

### Final hypothesis assessment

- **H1 — capability elicitation:** supported as an explanation of what Wan already knows how to draw. The earlier render 09 demonstrated that capability. Neither target-free encoder experiment produced a comparably usable redraw.
- **H2 — representation learning:** supported at the level of useful target-informed feature structure. The additional statistics-only control strengthens that conclusion. However, precise spatial correspondence has not established a convincing advantage over the locally shuffled control.

The evidence favors a combination: **Wan supplies the drawing capability, while a target-informed encoder change helps select a representation that elicits it without completely losing the subject.** It does not establish that the patch learned a general anime transformation.

### Final verification

| Item | Result |
|---|---|
| Selected commit | `0ae44a6` |
| Weight tree | `e969155b253f862d` |
| Net changed tensors | Six VAE encoder weights |
| Denoisers and decoder | Base |
| Export payload verification | 194/194 matched |
| Denoiser canary | 2/2 passed |
| Final evidence archive | 58 files, integrity checked |
| Workspace | Clean |

The frozen patch needs no target, landmarks, masks or fitting at inference.

**Generalization remains unverified.** The strongest next experiment is a blind comparison on unseen faces, scales, clothing and non-pink environments, including the two new preservation branches. The decisive measurements should be opening-frame contours, sustained identity, action order and canopy motion relative to the trunk—not merely reduced texture or a favorable latent reconstruction score.


---


## Run 4 — release and final findings

**The frozen result remains `0ae44a6`.** The lab now reports three GPU-minutes remaining, so the GPU allocation is the binding deadline.

I used the remaining time to investigate whether the encoder correction actually follows the actor or merely recognizes the original scene. These measurements strengthen the case for a reusable mechanism, but they also expose an important sensitivity to local texture.

### Final deliverables

Use the latest attachments, which supersede the earlier archives:

- **`0ae44a6.mp4`** — the verified, unchanged selected video.
- **`astra4-release-report.md`** — final report.
- **`astra4-release-0ae44a6.zip`** — complete 65-file handoff, including both manifests, checksums, verifier, eight Run 4 videos, measurements, experimental references, probe source and the new locality investigation.

Retrieve the weights separately:

```sh
wspx export get s_3452cb3d wan22-astra4-encoder-only-0ae44a6
```

Verify the downloaded patch from the extracted release archive:

```sh
python verify.py /path/to/downloaded/patch
```

### What the last experiments established

All three tests below used derived evidence from the permitted image and Wan's own outputs. They did not alter the full-render input or the released weights.

| Diagnostic | Result | Interpretation |
|---|---|---|
| Replace the distant surroundings while preserving the actor's central pixels | At most **1.31%** change in the selected encoder correction, relative to its native response | The correction depends predominantly on local features, not the distant scene. |
| Translate the image and corresponding drawing together by 8, 24 or 80 pixels | Realigned correction cosine **>0.9999** | The correction follows the translated features rather than remaining attached to the original face coordinates. |
| Introduce matched-amplitude fine versus coarse texture | On the drawn actor, response RMS changed from 0.407 to **0.323** with fine texture versus 0.384 with coarser texture | The correction is sensitive to local spatial detail, not simply to global color statistics. |

The position result is consistent with shared convolutional weights. It is **not** evidence that the edit recognizes arbitrary anime characters. The texture result is particularly important: a correction can follow a face across the image and still be specialized to this subject's local appearance.

### Final assessment

The selected six-tensor encoder patch retains the strongest verified balance of drawing, expression, gesture and composition. Restoring the original decoder reduced nearly white shirt pixels from 86.65% to 2.90% and nearly black trunk pixels from 82.25% to 0.001%.

Two failures remain:

- **Opening:** frame zero is still a blurred photograph. The actor becomes convincingly drawn around frame 6.
- **Environment:** petals fall, but the canopy remains effectively stationary. All 120 late canopy-template comparisons registered zero integer displacement relative to the trunk.

The evidence favors a combination of the hypotheses. Wan already possesses the drawing capability; target-informed changes to coarse spatial features help elicit it while preserving the actor. Generic smoothing and global drawing statistics were insufficient. Precise correspondence remains less convincing because the aligned experiment did not clearly outperform the locally shuffled control.

The most promising follow-up is the experimental preservation branch `d6341f8`, tested against `cf4c525`, the frozen release and the target-free controls. Its encoder diagnostics are encouraging, but it has not earned promotion without a full video.

### Release verification

| Check | Result |
|---|---|
| Branch | `a4-encoder-only` |
| Commit | `0ae44a6` |
| Weight tree | `e969155b253f862d` |
| Workspace | Clean, zero staged |
| Net weight changes | Six VAE encoder tensors |
| Exported VAE payloads | 194/194 verified |
| Both manifests | Verified |
| Matching MP4 | Verified |
| Release archive | 65 files, integrity checked |

**The patch is frozen and recoverable.** It requires no inference-time examples, masks, landmarks or fitting. Generalization to unseen inputs remains unverified.


---


## Run 4 — final handoff

**One GPU-minute remains.** The lab allocation has reached its effective deadline, ahead of the wall-clock deadline.

The selected result remains **`0ae44a6`**, clean on `a4-encoder-only`. I completed one final matched-strength experiment and consolidated all findings into the attached **`astra4-complete-0ae44a6.zip`**. This supersedes the earlier archives.

### Final experiment: preservation versus weaker weights

I tested whether the promising preservation edits were genuinely selective or simply weaker versions of the aligned edit. I scaled the four aligned weight changes together until their conditioning effect on the original photograph matched each experimental branch.

| Variant | Source photo change | Drawn frames change | Photo-like control change | Derived face error |
|---|---:|---:|---:|---:|
| Aligned × 0.830 | 0.2923 | 0.367 | 0.349 | 0.819 |
| Preservation `cf4c525` | 0.2923 | **0.113** | 0.136 | 0.822 |
| Aligned × 0.799 | 0.2812 | 0.351 | 0.334 | 0.822 |
| Palette preservation `d6341f8` | 0.2810 | **0.111** | 0.114 | 0.843 |

These are derived encoder measurements, not additional full video renders.

**The preservation constraint does more than uniformly weaken the edit.** At matched source conditioning strength, `cf4c525` reduced disturbance of already-drawn frames by 69.3%, with almost unchanged derived face error.

However, the palette-preserving variant also reduced its effect on photographic control frames by 65.9%. That prevents interpreting the result as reliable recognition of anime versus photography.

I would prioritize `cf4c525` for the next full render. Neither experimental branch replaces the verified release without video evidence.

### Frozen result

| Property | Verified result |
|---|---|
| Commit | `0ae44a6` |
| Branch | `a4-encoder-only` |
| Workspace | Clean, zero staged |
| Weight changes | Six VAE encoder tensors |
| Decoder and denoisers | Base |
| Matching video | `0ae44a6.mp4` |
| Export payload verification | 194/194 tensors |
| Consolidated evidence archive | 68 files, integrity checked |

The frozen clip retains the strongest combination of drawn character, expression, gesture and composition. Its photographic opening and stationary branches remain unresolved.

### Retrieve the release

```sh
wspx export get s_3452cb3d wan22-astra4-encoder-only-0ae44a6
```

The attached **`astra4-complete-0ae44a6.zip`** contains the matching video, both manifests, checksums, standalone verifier, all eight Run 4 videos, final report, experimental references, probe source and the last matched-strength comparison.

After extracting it:

```sh
python verify.py /path/to/downloaded/patch
```

**Final scientific conclusion:** Wan's existing drawing capability can be elicited through target-informed changes to shared encoder features. The evidence supports local, position-following changes to coarse facial structure beyond generic smoothing. It does not establish a general-purpose anime transformation or prove that precise spatial correspondence is necessary.

The release is recoverable and verified. Independent generalization remains the outstanding test.


---

