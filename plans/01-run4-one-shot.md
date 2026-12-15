# Run 4 | Can one photo teach Wan a reusable anime edit?

**Four additional hours on one H100. One external image and one prompt. One frozen patch.** The research question is whether a reusable edit can come from loosening Wan's dependence on photographic detail, learning from its own anime output, or combining both.

The four hours cover discovery, verification on the original clip and export. Ritik will judge transfer separately after the patch is frozen. Compression begins only if that review is promising.

## Operator preparation

Continue wspx session `s_3452cb3d` from `ae07f8e` (tree `8afa5eaa279af57c`). Keep the original export. Check that the previous run has stopped, that no unsaved staged work will be dropped by `--from`, and that the existing API spend limit has enough headroom. Run 2 ended on that limit. Switch the driver from `openai:gpt-6.2-astra` to `openai:gpt-6.3-astra`, keep effort `xhigh`, and keep the same engine and GPU. Set the new model's price before launch so the dollar limit applies to it.

The current project upload includes `gen-test/` and `videos/generalize/`. The following preparation makes a temporary project from the original inputs and run history. It leaves the working project intact. From the project root, review the listing before launching.

```sh
stage="$(mktemp -d)" &&
mkdir -p "$stage/scripts" "$stage/run3" "$stage/videos" &&
cp wspx.toml input-image.png prompt.txt negative-prompt.txt "$stage/" &&
cp scripts/wspx "$stage/scripts/" &&
cp -R run1 run2 "$stage/" &&
cp run3/report.md run3/trace.md "$stage/run3/" &&
cp videos/01-base-wan.mp4 videos/09-render09-patch-embedding.mp4 \
   videos/10-latest-311498b.mp4 videos/13-ae07f8e-run3-best.mp4 "$stage/videos/" &&
find "$stage" -type f | sort
```

Verify that all media come from the original pair. Keep the later comparison photos, external model benchmark, test results and compression plan outside the lab. Check that the session history also contains only the original pair. If the session has already ingested other photos, isolate the original checkpoint and clean history before claiming one-shot discovery.

**Launch only when ready to spend the four hours.** In the same shell, the command below passes only the final section to Astra. The existing CLI uses `--hours 4` to extend the GPU allowance and set a four-hour driver deadline. A fresh snapshot brings in the previous traces. This task supersedes the old two-hour brief.

```sh
brief="$(sed -n '/^## Astra brief$/,$p' plans/01-run4-one-shot.md)"
test -n "$brief" && test -x "$stage/scripts/wspx" &&
WSPX_BIN="$PWD/../wspx/.venv/bin/wspx" "$stage/scripts/wspx" \
  sessions continue s_3452cb3d --from ae07f8e --hours 4 --refresh \
  --driver openai:gpt-6.3-astra --task "$brief"
```

## Independent review after the four hours

Before viewing results, lock the patch hash, the evaluation cases and the rubric. The musician and laptop comparisons are known diagnostics. Keep them separate from fresh evidence. The current `scripts/generalize_modal.py` hardcodes the Run 3 VAE and both original transformers. For Run 4, verify every changed component and checksum against the new export before rendering.

1. **Test transfer.** Start with three previously unseen photo and action pairs. Vary framing, lighting, subject appearance and background motion. Include an off-center subject and a scene with motion in both foreground and background. Keep the style instruction consistent initially. Compare base Wan and the frozen patch on matched settings and seeds. Randomize left and right for review.
2. **Test robustness.** If promising, repeat one pair at a second seed. On one scene, compare ordinary photographic motion prompts with both models. Remove the anti-photo negative terms for both in this control. This tests whether style remains controllable. Record any tradeoff.
3. **Test the mechanism if needed.** On a fresh case, compare the saved elicitation and representation variants using the same input and seed. A difference on the original scene alone cannot establish which mechanism transfers.

At roughly 15 minutes per render, the initial six renders cost about **90 H100-minutes**, plus loading. Each extra paired comparison adds about 30. These estimates are separate from Run 4. Reuse exact matching renders. Do not choose a different patch using these results and then count the same cases as blind.

**Suggested review standard.** Report each pair separately. A promising pilot would show a clear drawn subject and coherent environment on at least two of three fresh scenes, recognizable identity and requested motion, and no recurring catastrophic opening, clipping or freezing. Record the time to a drawn opening, including any failures at frame zero. Three examples support a pilot claim only. Ritik decides whether the evidence warrants compression. If it falls short, return to the failure mechanism and reserve fresh cases for the next independent review.

## Astra brief

You have four more hours to investigate one-shot anime weight editing in `Wan-AI/Wan2.2-I2V-A14B-Diffusers` through wspx. Your job is to discover a reusable edit and explain why it might transfer. Choose the method, weights and probes yourself. Spend the budget on experiments that can change your conclusion.

### What stays fixed

Use only `input-image.png` and the exact text in `prompt.txt`. All full renders use the existing `final` preset, including its negative prompt, at 1280 × 720, 81 frames, 16 fps, 40 steps, guidance 3.5 and seed 0. Keep the pipeline and configuration fixed. Use gradient-free weight edits only. No backpropagation, gradient descent, `fit_lowrank`, outside examples, external teachers or inference-time per-image fitting. One weight patch must work without landmarks, masks or a target frame at inference.

You may reuse Wan's own outputs and probe transformations of the original pair. Label derived evidence as such. Keep the original image unchanged for full renders. Preserve identity, gesture sequence, static camera, composition and natural motion. The goal is a modern anime character with coherent outlines, shaped hair, cel shadows and a painted, moving environment from the opening frame.

### Start from the evidence

Read `run1/report.md`, `run2/notes.md` and `run3/report.md`. Consult the traces for exact operations. Verify the starting tree against the saved Run 3 video. Reuse renders 01, 09, 10 and 13 in `videos/`. Avoid paying for a repeat unless the provenance is uncertain.

- Render 09 produced the strongest painted scene after a broken opening. It is evidence that loosening photographic conditioning can expose a drawing capability.
- Run 2 aligned frame 16 of 09 to the source and fitted corrections to six VAE encoder tensors. Run 3 refined the fit with a second self-generated target and strong face weighting. The retained patch also includes four decoder changes. Both denoisers are at base.
- At `ae07f8e`, the actor becomes drawn around frame 6. Late face motion survived, but the canopy barely moves. Mean adjacent-frame RGB change in that crop fell from 10.56 to 0.34. Whole-frame frozen pairs stayed at zero. Check motion region by region.

### Test two hypotheses

| Hypothesis | Prediction | Evidence that weakens it |
|---|---|---|
| H1 · Capability elicitation | Wan already knows how to draw the scene. Selectively relaxing photographic detail while preserving geometry and timing should elicit anime without fitting to an anime target. | Target-free edits of comparable strength consistently lose identity, break the opening or produce a softened photo while a targeted edit succeeds. |
| H2 · Representation learning | The correspondence between the photo and Wan's own drawing contains useful structure. Encoding that structure into shared weights should improve contours and shading beyond generic loss of detail. | A matched control without the correspondence performs as well, or the gain vanishes when the same subject changes scale, position or color in probes. |

Both can contribute. A VAE edit can also weaken image conditioning. The location of a weight change alone cannot decide between them.

### Time and render budget

Plan around seven new full renders at up to 20 minutes each. Use the remaining time for loading, probes, judging and export. Treat the times as checkpoints. Follow the earlier of the lab budget and driver deadline.

| Elapsed | Full renders | Decision |
|---|---:|---|
| 0–20 min | 0 | Verify history, define the comparisons and select quick probes that distinguish earlier successes from failures. |
| 20–70 min | 2 | Isolate what the inherited decoder contributes, then test the strongest target-free H1 candidate. |
| 70–130 min | 2 | Test a shared H2 edit and its matched control. Decide whether the self-generated correspondence adds value. |
| 130–190 min | 2 | Refine the better explanation or combine complementary effects. Address opening, unwanted color shifts and lost background motion. |
| 190–220 min | 1 | Verify the exact proposed export or remove a suspected unnecessary change if the candidate is already verified. |
| 220–240 min | 0 | Freeze, export, verify hashes and write the report. |

Start renders in the background. Review evidence and plan during rendering. If time slips, drop a refinement first. Start no render that would consume the final 20 minutes. If time remains, prioritize a missing control over another cosmetic improvement.

### Make the comparison informative

- **Isolate the decoder.** Run 1 already tested the decoder alone. Test the retained encoder with the base decoder. If identical final denoised latents are available, decoding those twice is sufficient for this comparison and frees a render.
- **Give H1 a fair test.** Start a target-free branch from base. Preserve information needed for geometry and future motion. Use the previous failed attenuation experiments to avoid repeating indiscriminate weakening.
- **Give H2 a fair test.** Seek a change shared across corresponding features. Test whether it survives paired crops, scale changes or color variation derived from the same image. Reserve some transformations for diagnosis. Avoid rewarding memorization of the original face coordinates, beard or pink palette.
- **Control for damage.** For the H2 comparison, keep the parent, decoder, edited layers and update budget as similar as possible. Ensure the H2 experiment and its matched control start from the same parent that has never been fitted to an anime target. Otherwise, previously learned information could confound the comparison. Remove the meaningful correspondence, for example by permuting target regions while retaining their statistics. Measure the actual conditioning change and report any mismatch. A destructive control alone gives weak evidence. A better aligned result supports a role for correspondence on this example.
- **Protect motion.** A shared temporal kernel acts at multiple times. Compare later conditioning latents with base, including the first few positions and the steady state. Test whether preserving them restores branch motion. Treat this link as a hypothesis. A good single-step residual or a sharp VAE preview is insufficient to accept a video.

### Decide what to pursue at minute 130

- If the target-free edit ties the aligned fit on design, fidelity and motion, pursue H1. Spend a refinement on reducing opening damage while retaining the redraw.
- If the aligned fit beats both the target-free edit and the matched control, pursue H2. Check whether discarding scene-specific color statistics preserves the gain.
- If H1 paints the environment and H2 preserves the subject, test their combination against the stronger parent. If both fail, diagnose the common failure and keep the last verified patch available. Report inconclusive evidence when comparisons are confounded.

### Freeze one result

Judge every full clip on the opening, sustained character design, painted background, identity and layout, turn, smile, hand release and hair gesture, branch and petal motion, camera, clipping and flicker. Record plain observations and region measurements. A color filter or a frozen painting fails the goal. Prefer the simplest candidate with credible evidence beyond the original crop. Retain `ae07f8e` if nothing improves the tradeoff.

Finish with one clean selected commit, a verified `export kind=patch`, its manifest and matching video, and a short report. Save recoverable references to the H1, H2 and control variants. Record the exact parent, changes, measured effects, failures and remaining uncertainty for each. State which hypothesis the evidence favors, where they overlap and what independent test could overturn the conclusion. Generalization remains unverified until the frozen patch is tested on unseen inputs.
