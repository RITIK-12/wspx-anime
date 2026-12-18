# The drawing inside a failed render

**Five Astra runs on Wan2.2-I2V-A14B · Experimental audit · 14 December 2026**

> **In this repository:** links to the clip videos, exported weights, Astra's run archives, the frame atlas and the earlier article draft point to local files that are not published here, so they appear as plain text. The five-photo comparisons are in [the article](https://ritik.io/blog/art-of-weight-space-programming/), and every run's trace is in `run1/` to `run5/`.

[Commit ledger](commits.csv) · [Render ledger](renders.csv) · [Independent comparisons](holdouts.csv) · [Tensor checks](weights.json) · [New encoder measurements](comparison.json)

## The finding worth publishing

Astra got its first useful anime scene by making Wan less faithful to a photograph. That video opened with broken frames, changed the man’s face and moved the tree. Astra discarded the weights. It kept **frame 16**.

That distinction explains the experiment. Astra took a drawing the generator could already produce under altered conditions, aligned it to the original photograph, measured the drawing inside Wan’s own image encoder and solved for weights that could reproduce parts of that internal response from the photograph. It then used a frame from this second model in later experiments. By the end, even a rejected branch could contribute a useful drawing or feature response without becoming an ancestor in the weight history.

**The strongest evidence is for a sequence of elicitation, fitting and limited transfer.** The selected checkpoint changes how Wan encodes the source image. It leaves both video denoisers, the text encoder and the output decoder at their base settings. The original photo yields a convincing drawn actor after a rough start. A separate Kyoto street photograph also yields a clearly drawn character for part of the clip. Neither model passed the whole-scene test on any of the five real photographs. [Compare all five pairs](https://ritik.io/blog/art-of-weight-space-programming/). Several other inputs mainly lose detail. General photo-to-anime conversion, whole-scene motion and selective obedience to the word “anime” remain open.

This was one externally supplied development pair, many model-generated targets and many adaptive decisions. The fitting was gradient-free. It used registered correspondences, estimates of local statistics, explicit stylization rules, regularization and repeated selection. Calling it “no learning” would erase much of the interesting work.

### Start with these five comparisons

| Watch in the atlas | Where to look | What that comparison buys us |
|---|---|---|
| 09 and 10 | Frame 16, then the opening | The discarded drawing and the first result fitted from it. The layout comes back. Most of the lively canopy does not. |
| 13 and 14 | White shirt, dark trunk, eyes | Restoring the decoder recovers tonal range. The drawing survives. |
| 14 and 18 | Branches at 40, 64 and 80 | An unusually clean test of a proposed explanation for the frozen background. |
| 25, 30 and 31 | Track the tree fork relative to the frame and the actor | A small change in the weights can switch the shot from drifting to nearly fixed. |
| Kyoto and Swiss station | Face, hair and surroundings from 0 through 80 | The same six edited tensors can produce a new drawn character or a smear on two different human subjects. |

The atlas offers 64 clips as synchronized stills. It includes all 32 numbered clips, two earlier three-way tests and 13 later base-versus-edit pairs. It also displays selected original tool arguments. **Some discarded videos contain rapid flashes, especially 24.** The atlas omits their playback links.

## 1. How the architecture changes the interpretation

### Where image and text enter

The [official image-to-video implementation](https://github.com/Wan-Video/Wan2.2/blob/main/wan/image2video.py) encodes a first image followed by zeros. It joins this representation with a mask indicating known positions. The [transformer](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py) concatenates this condition with the current noisy video before the initial patch projection. In the [published checkpoint](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/blob/main/transformer/config.json), that projection accepts 36 channels and outputs a 5,120-wide token representation. The archived Diffusers inspection agrees with this ordering.

| Input slice in the patch kernel | Ordinary role | Why it mattered |
|---|---|---|
| `0:16` | Current noisy video latent | Astra reused some projection weights from this slice to process image features. The noisy input slice stayed intact in 09. |
| `16:20` | Four packed mask channels | These distinguish known positions. Weakening these weights changes the meaning of the anchor independently of visible texture. |
| `20:36` | Sixteen channels from the encoded, padded reference | These contain the photograph and the encoder’s response to the padded future. Scaling them together can disrupt both. |

For 81 frames at 720 × 1280, the [16-channel causal VAE](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/blob/main/vae/config.json) produces 21 × 90 × 160 positions. The 1 × 2 × 2 patch projection gives 21 × 45 × 80 = 75,600 tokens before any implementation padding. The source supplies an entire grid of spatial evidence. A single photograph can therefore contribute many rows to a regression. Those rows share texture, lighting, layout and identity. They provide little independent evidence about unseen scenes.

**A blank future in pixel space need not be zero in latent space.** Convolution biases, nonlinearities, causal history and normalization can produce a nonzero response to the padded clip. The image projection therefore affects all denoising times and future positions. This is the architectural detail that makes Run 2 understandable.

The [Wan team](https://github.com/Wan-Video/Wan2.2) describes an early high-noise expert emphasizing overall layout and a later low-noise expert refining detail. Each has 40 blocks here. This describes a division of labor over denoising steps. It gives no reason to declare a specific head a style switch or assign all motion to one expert. The lab inspected a Diffusers model and rendered via vLLM-Omni. Official code and probes establish a useful structural model of the path. They do not certify every internal choice of the serving backend.

### Where Astra departed from the obvious approach

| Component | Usual reason to edit it | What Astra actually learned or exploited |
|---|---|---|
| Text cross-attention, `attn2.to_k/to_v` | Change how text concepts condition visual tokens | A 60-matrix remap changed timing and gaze while leaving the subject photographic. |
| `attn2.to_out.0` and `proj_out` | Change the attention contribution or predicted denoising update | A local improvement in the predicted face update failed to give a clean opening after the full trajectory. |
| `patch_embedding` | Project the combined noisy video and condition into the transformer | A measured direction in the padded-image response could be preserved while attenuating its complement. A second projection could be borrowed from the noisy branch. |
| VAE decoder | Reconstruct pixels, color and high-frequency details from generated latents | An easy place to change the look. Removing its edits recovered dynamic range and left a drawn actor. |
| VAE encoder | Encode a reference into the latent coordinates the generator expects | The surviving intervention moved the **input representation** toward measured features of a drawing. It could affect both experts through their existing input paths. |
| Past-facing convolution tap | Aggregate temporal context | A lagged tap supplied a control that could change later conditioning while holding the first latent fixed. |
| `quant_conv` | Project the encoder output to posterior parameters | Astra used its mean readout as a constraint on a preceding layer. It could solve for the desired latent change and write back through the fixed readout. |

The operator explicitly requested architecture study in [Run 1](../../traces/run1/trace.md), lines 168–188, and supplied the two hypotheses in [Run 4](../../traces/run4/trace.md), lines 119–136. The independently interesting choices lie in the specific interventions, use of rejected outputs and construction of controls. I use the logged messages, tool calls, code, saved tensors and visible behavior as evidence of decisions. There is no basis here for attributing an unrecorded intention to Astra.

## 2. What happened in each run

### Run 1 · A conventional route failed, and the failure was useful

[Trace](../../traces/run1/trace.md) · [Astra’s report](../../traces/run1/report.md) · clips 01–04 · driver GPT-6.2 Astra

The base model understood much of the prompt. The man turned, smiled and moved his hand. The rendering remained photographic. Astra inspected the component inventory and cross-attention. Its summary reported roughly 96% of the measured attention mass on padding positions at one early step. That statistic depends on token counts and implementation details. It neither identifies the causal importance of real tokens nor proves that the prompt was ignored.

- **02.** After two selector errors, it remapped text keys and values in high-noise blocks 0–17 and low-noise blocks 0–11. These 60 matrices changed the timing and framing. The face kept photographic shading.
- **03.** It scaled the two image slices by .35 and .55. The man disappeared into a pink field. This destroyed too much of the condition to assess drawing quality.
- **04, `2b5ce6f`.** It multiplied the last three decoder residual `conv2` weights by .65 and the output kernel by 1.18. The photo acquired a different finish. These four weights were inherited further into the experiment than their value justified.

Evidence locations include lines 200–214, 312–315, 380–410, 649–665 and 848–866. The Run 1 recommendation was to keep the early image path at full strength. Run 2 eventually did exactly the risky thing that recommendation discouraged, with a more selective intervention.

### Run 2 · Turn a failure into a source of supervision

[Trace](../../traces/run2/trace.md) · [Operator notes](../../traces/run2/notes.md) · clips 05–09 and commit 10 · driver GPT-6.2 Astra

**05.** A rank-one write to `transformer_2:L14.attn2.to_out.0` used two measured step-11 activation means. The photo survived. **06.** `acfit.py` fitted a transform of the 64 numbers in each 2 × 2 patch of 16 image channels. The idea was to reduce detail selectively. A visible grid and pose drift showed a cost of working at patch boundaries. **07.** `anchor.py` protected two transient directions and compensated the late blank response using a bias correction. A purple opening led into a strong-contrast photo. **08.** Astra kept a single late direction and sharply reduced mask strength. The result was a nearly static line drawing after a broken opening. I measured 91.55% of all adjacent-frame RGB change in its first eight transitions. It is a particularly bad case for a single whole-clip motion score.

The logged pivot occurs at lines 4926–4928. Astra proposed testing the drawing prior separately from identity and layout. The `layout.py` code at lines 5173–5187 gives the exact intervention in **09**.

Let `b` be the normalized spatial mean of the last encoded conditioning time, excluding eight latent cells at each border. Write `P = bbᵀ` and `S = I − P`. For each spatial offset in each expert’s patch convolution, with original image kernel `Wi`, noisy kernel `Wn` and mask kernel `Wm`, it wrote

`Wi′ = Wi(P + aS) + g Wn S`  
`Wm′ = m Wm`

| Expert | Complement retained, a | Borrowed projection, g | Mask scale, m |
|---|---:|---:|---:|
| High noise | .32 | .30 | .45 |
| Low noise | .12 | 0 | .38 |

**The key algebra is `Wi′b = Wi b`.** Along the protected direction the image projection stays intact. Along orthogonal directions the high-noise expert sees a mixture of the old image projection and weights borrowed from the noisy-video projection. This does not inject new noise. It only preserves one direction, with no guarantee for other padded positions, boundaries or the separately changed mask.

The image, prompt and seed stayed fixed. After flashes and blue frames, the model produced a cel-shaded man, a painted tree and motion in a different composition. The layout and identity failure disqualified the clip. The drawing itself was useful. Since the mask, projection strength and borrowed path changed together, this result cannot establish which term was necessary. It also inherited the decoder from 04.

> “I can use its good frames as **measurements**, rather than as replacement inputs”

Astra’s recorded decision, [Run 2, line 5515](../../traces/run2/trace.md). This is the sentence I would use to anchor the article.

The next calls show how specific that decision was.

1. Astra saved **09 frame 16**, marked anatomical and bark landmarks and revised the warp to a piecewise-affine registration. It was making an approximate training target from a drawing with a different head and tree. See lines 5436, 5495, 5613, 5678 and 5707.
2. `distill.py` registered hooks. It encoded the aligned target with base weights, then measured local features on the original photo through the progressively edited network. It took a 3 × 3 neighborhood of the input to a residual block’s second convolution and fitted the required change in the block output. The face received extra weight. The source passed to the actual render remained unchanged.
3. The first five proposed correction norms were **1.64, 3.74, 7.46, 8.40 and 9.17 times** the corresponding full kernel norms. The logged script capped each at .48. The final projection correction was rank 16 with relative norm .401. These are sizeable interventions at the selected sites. Low rank describes structure, not amplitude. See lines 6074, 6096, 6116–6132 and 6145–6156.
4. The patch projection experiment was discarded. The committed parent of `311498b` is **04**, while its drawing came from **09**. This is the first time the weight lineage and the source of supervision separate.

One record correction matters. The [Run 2 notes](../../traces/run2/notes.md) correctly warn that the job was lost from the normal collection path. But lines 6292–6299 show Astra actually decoding eight frames from tree `742fd331…` in Run 2. The surviving numbered **10** comes from Run 3. There is no preserved first file here for a byte comparison. Separate traces around 6416 and 6591 also retain measurements for two more uncollected experiments. They do not establish what those missing clips looked like.

That first frame extraction had consequences. At lines 6473–6495 Astra made a landmark comparison, wrote a polygon around the actor and composited the head, shirt and hand from frame index 6 into the registered teacher. The mask was used offline. The last two uncollected trees, `68bf7398` and `56bd584e`, logged motion/flicker of 95.13/117.24 and 1.62/1.19 respectively. Neither is counted as a preserved render in this audit.

### Run 3 · A measurable local win lost the full-video test

[Trace](../../traces/run3/trace.md) · [Astra’s report](../../traces/run3/report.md) · clips 10–13 · driver GPT-6.2 Astra

**Astra used the trace as a source of working code.** At lines 7878–7880, it parsed the JSON tool arguments in Run 2’s Markdown into `calls.json`. It walked the Python syntax trees to find script-writing calls with literal filenames and bodies, then recovered those files. At lines 7975–7977 and 8421–8425, it saved frames from the new render, retrieved the rejected 09 by weight tree, decoded its frame 16, reapplied earlier registration code and substituted the newly rendered frame 6 for the earlier actor. The later `teacher3.png` construction even reads polygon coordinates back out of the old call text. This was a concrete use of the experiment archive as working memory.

For wspx, these calls expose a gap in a conventional commit history. Saving a weight parent alone loses the source of a teacher, the sampled frame, registration script and fitted feature donor. Those are all worth recording as explicit links alongside each commit. The Run 2 to Run 3 handoff demonstrates why.

**10, `311498b`.** The committed Run 2 encoder was rendered and retained. It recovered much of the composition and gesture. By the time the man turned, his hair, beard and shirt looked drawn. The background became a stationary, mottled backdrop. Here the first strong actor and the bokeh-like failure arrive together.

**11.** `blankmix.py` compensated a change in the future conditioning through a bias term. The opening again broke into purple and blue. A reimagined character appeared afterward. This staging result belongs to the lab’s numbered archive. A separate `videos/11-animegen-i2v.mp4` is an external comparison and has a different origin.

**12.** `vfit.py` changed the low-noise transformer output projection. It built a guidance-combined feature estimate at steps 11 and 22, weighted the face, body and hand, and penalized changes to later positions. A rank-40 solve with ridge .5 reduced the weighted face residual at step 16 to **43.29% of its reference**. The rendered opening still had photographic features and flicker rose. A held-out denoising step on the same example tests the local approximation. It says little about how later states will evolve when the model itself changes those states. See lines 8580–8594 and 9807–9824.

**13, `ae07f8e`.** Astra refined the second target from the actor in **10 frame 6** and the earlier registered drawing. The original `transfer.py` used spatial weighting. `stats3.py` revised it to `1 + 90·face + 6·body + 18·hand`, with continuous spatial windows. For poorly registered foliage it estimated variation along the source’s principal feature directions and moved that variation toward the target’s, with shrinkage and limits on the gain. Matching the distribution of blossom features does not specify where a particular fork or petal belongs. It fitted the last four of the six kernels at ranks 56/48/48/16. See lines 8982, 8997, 10021, 10033–10035 and 10120–10122.

**Why the bokeh observation matters.** The optimization itself treated the actor and surrounding tree differently. It gave a much stronger positional target to the actor. The workflow contains enough asymmetry to motivate a background failure without assuming that Wan learned an optical depth-of-field effect. Clip 10 already shows the problem, so the Run 3 weighting cannot be its sole origin. The subsequent standalone reconstruction shows substantial loss of bark and blossom structure with the base decoder, before any video denoising. The generator then recovers much more structure in the face. That last observation leaves open whether text, motion, semantic priors or geometry account for the difference.

### Run 4 · The controls that change the story

[Trace](../../traces/run4/trace.md) · Detailed measurement ledger · Fitting code · Pair controls · clips 14–21 plus fits for 22–23 · driver GPT-6.3 Astra

The driver changed and inherited several hours of data, code and operator guidance. A difference in outcome across runs cannot isolate a model-version advantage.

**14, `0ae44a6`.** Astra restored the four decoder tensors in two stages through `35efea7`. I compared every tensor in the exports. **All encoder values match between 13 and 14.** The only differences are the four decoder kernels. Using one set of crop coordinates across runs, the proportion of almost-black trunk pixels falls from 73.34% to 0.00033%. Almost-white shirt pixels fall from 90.49% to 3.19%. The actor remains drawn. This is the cleanest evidence that decoder contrast was dispensable. These are separate renders under matched requests. The archive lacks identical final latents decoded twice. The original Run 4 crop definitions also differ slightly from mine.

**15 and 19.** Both used targets derived solely from the source photograph. The first relaxed detail around edges. The stronger version flattened tones, added local dark strokes and sharply reduced the high-frequency latent residual. It still looked like a soft photograph. The archived band split is revealing. Relative error to the drawing’s fine component was virtually identical for 14 and 19, .867 and .868, while the broad component was .611 and 1.120. A close match on this detail measure did not require a drawn face. The facial planes, shading and larger contours deserve attention.

**16, 17 and 21.** All three started from base, used the last four kernels and drew on the same registered **10 frame 7**. This is the best comparison for asking whether a paired source and drawing mattered.

| Measurement | 16 aligned | 17 shuffled locally | 21 global statistics |
|---|---:|---:|---:|
| Joint relative weight norm | .4575 | .4584 | .4575 |
| First conditioning RMS change | .355 | .341 | .351 |
| Derived face error, base = 1 | .808 | .817 | 1.098 |
| Late left-canopy RGB change, my decode | .67 | .84 | 7.83 |
| Appearance | Soft illustration | Soft illustration | Photographic |

The shuffle audit matters more than the name of the control. Astra moved about 96.9% of sites but only inside 10 × 10 tiles and four equal-width mean-RGB bins. Roughly 75% of face sites still received another face site. The cap on the last kernel also differed. Fine alignment was substantially weakened. Locality, brightness and much of the semantic correspondence survived. In 21, global mean and covariance transport discarded those local pairings and yielded photography at comparable overall strength.

This comparison favors **some local or coarse conditional structure** over a generic feature-distribution change. It does not establish that exact landmark alignment is indispensable. Neither soft illustration achieved the quality of 14.

**18, `cd70a59`.** The prior run ended by proposing that activity leaking into later blank conditioning positions might pin the tree. Astra exploited causality to test that idea. In `time4.py` it modified only `encoder.conv_out.weight[:, :, 1, :, :]`. That slice sees a previous feature plane. At the first position its input is zero, so the first latent stays identical. Later it can alter the response. The logged mean drift from base over latent positions 8–20 fell from **.167 to .011**, about 93%. Tracked canopy movement stayed at zero in all 116 accepted comparisons. See lines 2450, 2475 and the latent ledger.

That result cuts against a simple explanation of the freeze. Bringing later conditioning much closer to base while preserving the opening was insufficient to recover sway. The initial condition, early denoising dynamics or other remaining differences can still matter. The test did not remove all later drift or restore all future features independently.

**20.** Through intermediary `5d5d43e`, Astra effectively removed the second mid-block correction. A weaker drawing survived. This argues against treating this one residual kernel as indispensable to every aspect of the drawing.

**22 and 23 were designed in Run 4 and rendered in Run 5.** Astra fitted constraints to keep already-drawn examples close to their base encoder response. In a strength-matched test, G reduced drift on drawn 14 from .367 to .113 while matching the source-photo RMS change. T barely distinguished drawn 14 from photo-like 21, .111 versus .114. Both rendered people remained largely photographic. A good preservation metric can coexist with poor conversion.

Two additional interventions are particularly informative. Swapping distant surrounds while preserving a central region changed the inner-face edit vector by at most 1.31% relative RMS in 14. Re-aligning translations on the eight-pixel grid gave cosines above .9999. The edit follows local features remarkably well in those tests. It could still respond to local texture, clothing or bark. No such experiment singled out recognition of a human.

### Run 5 · The winning edit borrowed from another branch

[Trace](../../traces/run5/trace.md) · Astra’s method note · [Saved run report](../../traces/run5/final-report.md) · clips 22–31 plus later 32 · driver GPT-6.3 Astra

The two pending clips ran first. The next intervention, **24**, revisited the earlier trick on only the high-noise expert over 14. It retained a blank direction, scaled the complement by .50, added .21 of the noisy projection and scaled the mask by .65. It collapsed into strong blue and white flashes. It differed from 09 in the underlying encoder, decoder, gains and expert coverage. It cannot isolate the importance of the low-noise expert. See `route.py` at line 1728.

Astra then built two branches with different visual strengths. The following table separates **whose weights were copied** from **whose responses defined the target**.

| Clip and commit | Weight parent | Information used to fit it | Outcome |
|---|---|---|---|
| 25 · `f70c5bb` | Wan base | Registered 10 frame 7 plus a hand-designed paint target derived from the photo | Textured painted scene, variable beard and drifting framing |
| 26 · `6c4330d` | 25 | An early drawing from 25, emphasizing unstable fine detail | Looks up and away, softer foliage |
| 27 · `78f47e9` | 25 | Locally registered early illustration | Better grin, more photographic features and drift |
| 28 · `3dedce2` | 14 | Features from 25 in regions of dense local detail | Strong character and a steadier shot, soft trunk |
| 29 · `84d6198` | 28 | A late contrast correction | More contrast with later smearing |
| **30 · `fe9dbfa`** | **25** | **Responses from 28 in smoother areas, with a local contrast term** | Best balance on this shot, still weak opening and branch motion |
| 31 · `8b8a184` | 25 | Midpoint of 25 and 30 in weight space | More apparent motion and camera drift |
| 32 · `6f066f9` | 30 | A resized reconstruction from 30 as its own target | Better scale proxy, changed expression, stationary canopy |

The 25 → 28 → 30 path is a sequence of **information transfers**. The weight parents run from base to 25 to 30, with 28 on a separate branch descending from 14. There is no cycle in committed weights. **29 contributes no weights to 30.** The actual tool calls are more informative than sorting commits chronologically.

**What `art.py` contributed.** At lines 1870, 1952 and 2010, Astra authored an image-processing target. It iteratively smoothed neighborhoods with weights based on lightness, partly quantized shading in quarter-steps, strengthened chroma, drew thin dark ridges and borrowed coarse color from the drawing. It blended this surrogate with the aligned teacher using local contrast and flatness. Thus some stylistic knowledge came from the agent’s program. The teacher supplies evidence of existing drawing ability, and the manually specified target adds new constraints. The source sent to the renderer was the original photo. The paint function runs only during fitting.

**What `reverse.py` contributed.** Lines 3792, 3809 and 3825 show `blend.py`, a change to both thresholds and the staging of 28. Lines 4930, 4960 and 5007 show Astra reversing the density rule, staging `r2` and committing 30. The density field uses local lightness changes at two scales. Let `a` denote 25’s activation, `b` the corresponding activation from 28 and `s` the locally pooled value of `(1 − density)^1.4`. The target was

`g = a + .90 s [b − a + .52 (b − box5(b))]`  
`w = 1 + 6 (1 − s)²`

In dense areas, `s` is small. The target stays near 25 and receives strong protection. Smoother areas borrow from 28 with additional local contrast. The four views were the original, mirror, resized tone-adjusted crop and smaller image. The last fit used rank limits 48/16, ridge 2.5 times the mean normal-matrix diagonal, spatial-difference multiplier .6 and later-position weight 3. No density map, target frame, warp or per-image routing code ships with the six tensors. It is the fitted convolutions that must generalize.

**31 and 32 clarify different limits.** The midpoint in 31 gave back much of the drift of 25. Opening left-canopy contrast was almost the same for 25, 30 and 31 at 13.05, 12.96 and 13.23. That measurement could not select the stable shot. The scale branch E2 fitted three rank-one corrections at down blocks 9, 10 and the encoder output. At half size its luminance error dropped from 59.33 to 25.99 against a resized full-scale reconstruction from 30. This is a consistency target made by the model itself. The later clip 32 still gives 0/120 tracked relative displacements. It changes the expression. It supplies no decisive reason to replace 30.

The frozen Run 5 report predates the later 32 video. Its statement that E2 had no video was time-specific. The final session head is E2, while the selected export and independent tests are **`fe9dbfa`**.

## 3. What the weights independently verify

[Inspection code](weights.py) · [Counts, norms and spectra](weights.json)

I parsed the saved Run 3, 4 and 5 VAE safetensors, checked names, shapes, data types and SHA-256 hashes of all **194 tensors per export**. All 582 checks passed. Reconstructing the lab’s BF16 weight representation also reproduced all 26 recorded result hashes across the three exports. The three VAE payloads contain 126,892,531 scalar values each.

| Export comparison | Different tensors | Different scalar positions | Interpretation |
|---|---:|---:|---|
| 13 → 14 | 4 | 754,272 | Three decoder residual kernels and the decoder output kernel. No encoder difference. |
| 14 → 30 | 6 | 6,716,797 | Only the last temporal plane of six encoder kernels. No decoder difference. |

The second row is a **comparison between two fitted checkpoints**. The closest evidence for the six-tensor difference from pristine Wan is the archived base check, manifests and later evaluation loader. The full original Wan VAE was unavailable for local re-comparison. There are no transformer tensors in these VAE exports. The scope of the full pipeline change also relies on the session records and evaluation script.

### Why these layers are interesting

In the [causal Wan VAE](https://arxiv.org/html/2503.20314v2), a temporal kernel of length three uses earlier features at indices 0 and 1 and the current one at index 2. The first image has no previous history. Changing the last tap is therefore a direct way to alter the first latent using a spatial convolution. **That same tap is reused at later times.** It is not a frame-zero-only switch. The distinction explains both the later-state penalties in the fit and the separate lag-one experiment.

The model’s `down_blocks` list includes resamplers. Down block 7 is a late residual block before the last spatial reduction. Blocks 9 and 10 operate after it. The two mid-block residuals sit on opposite sides of spatial attention. Each `conv2` writes a correction back into the residual stream. The output convolution maps 384 features to 32 channels before the fixed posterior projection. The stored kernels are 3 × 3 × 3. These are representation and readout positions where a spatially shared change can affect many image locations. Architecture alone supplies no evidence for an “anime neuron.”

| Kernel, relative to `vae.encoder` | Spatial grid on the development frame | Changed values in tap 2 | Rank for 90% / 99% of squared difference |
|---|---|---:|---:|
| `down_blocks.7.conv2` | 180 × 320 | 1,321,132 | 27 / 72 |
| `down_blocks.9.conv2` | 90 × 160 | 1,318,607 | 19 / 60 |
| `down_blocks.10.conv2` | 90 × 160 | 1,322,189 | 20 / 69 |
| `mid_block.resnets.0.conv2` | 90 × 160 | 1,322,623 | 21 / 69 |
| `mid_block.resnets.1.conv2` | 90 × 160 | 1,322,193 | 23 / 82 |
| `conv_out` | 90 × 160 | 110,053 | 8 / 15 |

Zero scalar positions differed in taps 0 and 1. Across the six present-time planes, 6,716,797 of 6,746,112 possible entries differ. The change is **concentrated by layer but dense within a slice**. The ranks above come from flattening the between-export difference as output channels by input-channel-and-spatial-offset, then accumulating squared singular values. They describe this difference, which combines several fits and rounding. They do not measure a deployable adapter against base or imply that the 34B-parameter pipeline can be compressed to laptop memory.

### A numerical fingerprint of Astra’s method

This check is new. The saved fitter supplies a prediction that can be checked independently of whether anyone likes the pictures.

For a residual block, the fitter records the input of its second convolution and the output of the whole block. Let `X` contain unfolded 3 × 3 input neighborhoods, `R` the desired response minus the current output, and `W` the row weights. Ignoring the extra constraints for a moment, it solves a regularized problem of the form

`min_D ‖W½ (X D − R)‖² + λ ‖D‖²`

In later versions it adds rows for horizontal and vertical first differences, protections on selected views and drift penalties on later positions. It uses Cholesky factorization to account for unequal input scales, keeps the strongest output directions in the transformed problem, then solves back into weight coordinates. It updates a layer before collecting the next layer’s inputs. Run 2’s earlier version truncated the ordinary ridge solution directly. The change in method matters because the two rank constraints optimize different approximations.

At the last layer it has a 16-channel target and a 32-channel kernel output. Define `Q = quant_conv.weight[:16, :, 0, 0, 0]`. This fixed 16 × 32 matrix reads out the posterior mean. The script uses the Moore–Penrose pseudoinverse to map a desired change through `Q⁺`. A correction made this way should have almost no component outside the row space of `Q`.

I took the difference `M` between the two saved `conv_out` current-time planes, flattened it to 32 rows, and measured

`1 − ‖M − Q⁺QM‖² / ‖M‖² = 0.9999785923`

**99.99786% of the squared difference lies in the 16-dimensional mean-readout subspace.** For comparison, only 89.585% and 89.723% of the two entire current-time output planes lie there. This agreement is specific to the updated output kernel and matches the implemented readout constraint. It corroborates the record of how the weights were produced. It does not mean 99.998% of the edit is useful, isolate a semantic concept or establish that variance is unchanged.

### Where scale sensitivity might enter

Astra’s own [Run 5 ablations](../../traces/run5/final-report.md) make `down_blocks.7.conv2` the first layer I would investigate further. At half size, restoring just this kernel to base raised the left-region reconstruction contrast from 5.47 to 16.82. At native size the same operation moved it from 13.50 to 23.33 and substantially changed the intended response. Its position immediately upstream of the final spatial reduction makes scale a plausible explanation worth testing. Only the measured effect is established. Removing that kernel from the release has no supporting video comparison.

## 4. What the videos actually demonstrate

[All 32 measurements and hashes](renders.csv) · [Decode and tracking code](measure.py) · [Existing tracking functions](../../traces/run5/audit.py)

I decoded all **2,592 numbered frames**, inspected sampled frames and separately recomputed motion, clipping and local-structure measurements. The following values come from decoded RGB. The lab’s motion numbers use a different calculation and should be read within their own ledger.

| Clip | Late face change | Late left canopy change | Nonzero relative tracks / accepted | Left contrast | Left correlation with source |
|---|---:|---:|---:|---:|---:|
| 01 base | 8.91 | 10.43 | 73/120 | 21.32 | .016 |
| 07 anchor | 14.57 | 3.24 | 0/120 | 37.54 | .491 |
| 10 first fit | 9.63 | .36 | 0/114 | 9.24 | .791 |
| 13 actor fit | 11.27 | .35 | 0/120 | 9.39 | .542 |
| 14 restored | 10.48 | .32 | 0/120 | 7.67 | .555 |
| 18 lag repair | 10.61 | .48 | 0/116 | 4.95 | .733 |
| 21 global | 7.80 | 7.83 | 109/119 | 15.97 | −.006 |
| 25 contours | 15.81 | 5.98 | 77/86 | 12.88 | −.022 |
| 28 dense transfer | 8.65 | .74 | 0/118 | 10.29 | .878 |
| **30 selected** | **12.04** | **.49** | **0/118** | **14.93** | **.893** |
| 31 midpoint | 13.99 | 6.35 | 87/113 | 13.98 | .025 |
| 32 scale probe | 10.67 | .45 | 0/120 | 15.23 | .884 |

**Three findings survive cross-checking.**

1. **The background can stop moving without a successful drawing.** This is already visible in the photographic 07, with zero accepted nonzero canopy displacements despite very high contrast. It also appears in the photographic 22 and 23. Frozen geometry and weak visual detail are separable failures. A static background by itself cannot establish that a drawing capability was engaged.
2. **Run 5 recovered local structure more than independent motion.** From 14 to 30, left contrast almost doubled and right source correlation rose from .673 to .925. Yet 30 yielded zero whole-pixel displacement relative to the trunk in 118 accepted canopy matches. A lively face, hand and falling petals can coexist with a stationary painted layer. The measured separation supports the user’s bokeh observation, while leaving the optical cause unresolved.
3. **The opening got shorter and more abrupt.** The first face-crop change rose from 3.68 to 27.08 RGB levels from 14 to 30. A quick transition to a good drawing can look better on a contact sheet while producing a worse first cut. Looking only at frame 40 conceals this trade-off.

**How to read the numbers.** Late change is mean absolute RGB difference between adjacent decoded frames from 40 through 80. The face and canopy windows are fixed in the development image. For the trajectory test, 12 canopy patches are matched at four-frame intervals from 40 to 80 by integer normalized cross-correlation, using three trunk-region anchors to subtract median translation. The gate requires correlation at least .8, a peak away from the search boundary and two acceptable anchors. A zero means the tracker detected no integer shift among accepted observations. The tracker can miss subpixel sway and deformations, and can count parallax, occlusion or drift as movement.

Contrast is RMS of the difference of 5 × 5 and 17 × 17 box means of mean RGB. The correlation compares that band to the same source pixels. Contrast is averaged and correlation is the median over frames 8, 12, …, 80. A moving photograph can have very low correlation with its own starting frame. This is a same-coordinate structure measure, never a style score. Near-black and near-white require all RGB channels ≤6 or ≥249 and are averaged over every frame from 8 through 80. Coordinates and exact gates are preserved in code.

## 5. Did it transfer beyond the original photograph?

**Yes for some character drawing. Evidence is weak for consistent conversion of a whole scene.** The cleanest positive example outside development is Kyoto base versus Kyoto edited. The subject, clothes and setting differ from the man by the tree. The red umbrella, patterned clothing and facial structure are still recognizable. The face and hair become visibly illustrated in the middle of the edited video. Soft buildings, a ghosted start, a late failure of facial stability and a partial exit to the left limit the result.

I verified all 13 later pairs against their PNG and prompt files, including equal recorded seed, sampling settings, engine, negative text and duration. All 13 edited records report the same VAE hash and six changed tensor names. The [loader](../../scripts/eval8_modal.py) replaces only these six tensors in Wan’s float32 VAE and verifies that the other 188 in the export equal rounded base values. The [pair ledger](holdouts.csv) records input hashes, both video hashes, input brightness and decoded change across **2,106 additional frames**. Visual assessments are qualitative, unblinded and at one seed.

| Real photograph | Input mean luma, 0–255 | What changed relative to base | Verdict |
|---|---:|---|---|
| Kyoto, woman with umbrella | **96.18** | Drawn face, outlined hair and clothing amid a soft street. Clearer near the middle than at either endpoint. | Clear character transfer for part of the clip |
| Golden retriever | 172.67 | More graphic silhouette and tufts of fur. The coat becomes dark brown. | Partial illustration, anime-specific evidence weaker |
| Mount Fuji | 150.65 | Very pink clustered blossoms and a pastel mountain. The far shoreline smears. | Local stylization with substantial loss of structure |
| Burano canal | 130.47 | Darkened boundaries, teal sky, soft boats, poorer reflections and camera drift. | Wash of color, weak evidence for anime drawing |
| Balloon festival | 141.07 | Brighter cyan and blotchy clouds. The balloons retain many photographic cues. | Mostly color and texture change |

The earlier eight pairs are heterogeneous. The Swiss and basketball scenes lose structure, the alpine valley and Tokyo soften, the greenhouse robot retains a three-dimensional appearance, and the abstract inputs lose fine detail. The **citadel already starts as anime**. Base Wan continues it convincingly. That is a positive control for continuing an existing style. It cannot establish whether Wan saw particular examples in pretraining or whether a natural-to-anime post-training stage existed. Counting all eight as eight failed photographic conversions would mix fundamentally different tasks.

The older musician and laptop tests support the impression of foreground emphasis, especially the musician against the crowd. Their loader used the whole VAE export. Both 14 test records list **194 changed tensors** versus float32 Wan, consistent with the precision issue later addressed. That fact does not mean Astra deliberately fitted 194 tensors. It makes these two early base comparisons less clean for attributing the effect to six writes. They also tested different checkpoints. I would show them as historical context and keep them out of the 13-pair comparison.

**The brightest-image explanation is insufficient.** Across the exact resized inputs the five-photo median luma is 141.07, above the earlier eight’s 108.27. But Kyoto is the **darkest of the five**, below the Swiss station at 111.49 and basketball at 105.93. The brightest real photo is the dog. The average is Rec. 709 weighted RGB on encoded pixel values, not a face-exposure or physical illumination measurement. Subject size, source type, texture, local contrast and composition all varied. These pairs cannot isolate brightness causally.

### Follow-up on the five real photographs

**[Compare the full sequences and close-ups, frame by frame](https://ritik.io/blog/art-of-weight-space-programming/)** · Original criteria and article draft · [Photo credits](../../inputs/real5/SOURCES.md) · [Code](transfer.py) · [Pair measurements](transfer.csv) · [Regional measurements](regions.csv)

The archived five-photo batch is complete. I checked all ten video hashes against the existing ledger, matched each source PNG to its original manifest, matched the two sets of positive prompts to the submitted files and checked the negative prompt, settings and reported VAE hashes. I counted the same batch once. This follow-up adds a time-resolved analysis of existing clips.

The original criterion required a recognizable, coherent anime treatment across the relevant scene from the opening to the end. A partial subject or a late conversion earned partial credit. The action was judged separately. The initial plan suggested blind review. I already knew which model produced the clips, so these are unblinded judgments. The viewer includes a shuffle option for subsequent reviewers.

| Full-scene conversion | Base only | Edit only | Both | Neither |
|---|---:|---:|---:|---:|
| Earlier conversion cases, four photo-like generated inputs and one rendered robot | 0 | 0 | 0 | 5 |
| Five real photographs | 0 | 0 | 0 | 5 |

The earlier anime citadel and two abstract inputs are excluded from this count. These are two small, deliberately chosen groups at one seed. A pass count for either group is not a deployment success rate.

**Where the real photographs did better.** I measured local contrast at intermediate scales on the original decoded frames. Each ratio compares the edit with base Wan on the same input. A ratio above one means stronger contrast at these scales. It can come from dark outlines, new edges, noise or a different framing. A ratio below one can be intentional simplification. The ratios describe the image and carry no anime score.

| Real photograph | Opening contrast ratio | Late contrast ratio | Action and continuity |
|---|---:|---:|---|
| [Kyoto](https://ritik.io/blog/art-of-weight-space-programming/) | .46 | .76 | A walk and changing smile. The face distorts late and ends partly outside the shot. |
| [Retriever](https://ritik.io/blog/art-of-weight-space-programming/) | .62 | .79 | Both dogs slow down. The edited silhouette and tail move, but the golden coat turns dark. |
| [Fuji](https://ritik.io/blog/art-of-weight-space-programming/) | .47 | 1.50 | Dark branches and blossoms gain separation. The town stays indistinct and lake texture weakens. |
| [Burano](https://ritik.io/blog/art-of-weight-space-programming/) | .74 | .74 | Framing shifts despite the static-camera request. The boat and reflected shapes lose definition. |
| [Balloons](https://ritik.io/blog/art-of-weight-space-programming/) | .86 | .80 | The striped balloon drifts right in both clips. The largest change is the sky treatment. |
| **Median of real photos** | **.62** | **.79** | |
| **Median of earlier five conversion cases** | **.49** | **.53** | |

Across all 13 later pairs, the edit had lower intermediate-scale contrast at frame 0 in **13/13** cases and lower late contrast in **12/13**. Fuji was the exception late in the shot. The late ranges for the two conversion groups did not overlap, .74–1.50 for the five photos and .44–.58 for the five earlier cases. The same ordering of the groups also appeared using a finer spatial band, .64–1.15 versus .39–.53. This is an exploratory observation on sets chosen at different times. Source realism, brightness, scale, composition and content remain confounded.

### Two examples to put next to each other

**Kyoto gives temporal evidence for character transfer.** Tracking the face across all 81 edited frames shows a ghosted photographic start. Outlined hair and drawn eyes are identifiable by about frame 6, 0.38 seconds in. The mouth opens into a smile around frames 45–51. Around frames 62–68, the eyes deform and the facial proportions shift. At frame 80 the face is cropped by the left edge. These are visual landmarks, not an automatically detected duration of anime. In the distant lane, late contrast reaches only .64 of base. A mid-shot still alone overstates the consistency of the redraw.

**Fuji shows a related effect with no human or animal.** The upper blossom crop starts at .47 of base and reaches 1.57 late. A second, lower branch goes from .24 to 1.68. At the same times the shoreline goes from .53 to .63 and the water from .66 to .72. In the late section, mean RGB brightness in the upper blossoms and on the shore is within about 4% of each corresponding base region. Their contrast differs markedly even after the overall intensity has largely converged. The edited image can recover strong local boundaries while other parts of the same image remain soft.

This narrows the original bokeh hypothesis. Some foreground emphasis can happen without a human, and local contrast can return without a faithful background. The cherry blossoms were also a prominent feature of the development photo. A response to a familiar texture or object scale remains plausible. Fuji cannot by itself distinguish that explanation from scene understanding or depth.

**A check on motion.** In Burano, the edit increases late whole-frame RGB change from 3.89 to 5.96. The yellow facade also changes position. As a spot check, an 88-pixel-square window centered at (1027, 165) on the roof and upper wall matches 108 pixels to the right and 58 up from first to last frame in the edited clip, versus 18 left and 2 up at base. Peak correlations are .816 and .946 respectively. The other seven edited windows fall below .8, so this is weak evidence for a specific displacement and cannot establish a camera trajectory. It illustrates why larger pixel changes should not automatically earn credit for the requested moving water or boat. [All window matches](burano.csv).

**Methods.** I sampled frames 0, 4, …, 80. Contrast is RMS of a 5 × 5 minus a 17 × 17 box mean of per-pixel mean RGB. The finer check uses RMS of the original mean RGB minus its 5 × 5 box mean. These follow-up calculations reflect at the crop edges, a different boundary convention from the development-shot table. A late ratio is the edited median divided by the base median on 11 samples from frames 40–80. Every pair receives equal weight in a group median. The crop coordinates are in the regional CSV. I selected them after inspecting the shots, so they are descriptive. Different camera motion can put different content in the same crop. The viewer presents wider contextual crops for inspection. Only its Kyoto close-up follows the moving face, using hand-set crop centers. The numbers use fixed windows in the original videos.

The article draft uses the photo manifest’s .299/.587/.114 RGB weights for brightness. The five photographs average 138.34 versus 97.68 for the earlier five conversion cases under that convention. The table above this follow-up uses .2126/.7152/.0722 and the median across all eight earlier images. Both put Kyoto last in brightness within the five photographs. Neither tests independent exposure variation.

## 6. New tests on the saved encoders

I ran first-image encoding on CPU using the complete archived VAEs for 14 and 30. There was no generation, additional fitting or checkpoint selection. The inputs were the development photo, eight earlier generated inputs and five real photographs. The measurements below concern **the difference between 30 and 14**, not either one versus original Wan.

Let `Z` be the first posterior mean after Wan’s published channel normalization. For an input `x`, define `D(x) = Z30(x) − Z14(x)`. This is a map with 16 channels. If the same change were applied almost irrespective of the image, the map would barely change under a small perturbation to the pixels.

### Test A · Texture versus brightness at equal pixel change

[Code](encoder_probe.py) · [Raw results](encoder_probe.json) · [Summary](comparison.json)

I used a 320 × 240 center crop from every input. I compressed the color range slightly, `r = .8x + .1` on [0,1], to avoid clipping. I compared a uniform lightening, a uniform darkening and a 5 × 5 smoothing operation that restored each channel’s original mean. Within an image, all three perturbations had equal pixel RMS, capped at .095. The diagnostic is the magnitude of the change in `D` divided by its original magnitude.

| Median across 14 crops | Darker | Lighter | Smoothed |
|---|---:|---:|---:|
| Relative change of `D` | .0870 | .0870 | **.8225** |
| Same after removing each channel’s spatial mean | .1291 | .1034 | **.8604** |
| Cosine similarity of `D` to the original response | .9964 | .9967 | **.5914** |

Smoothing changed the difference between the two encoders more than either brightness shift **on all 14 crops**. The median within-image ratio to the average of the two brightness responses was **9.82×**. Removing each channel’s constant spatial component still gave 6.99×. Both encoders individually also reacted more to smoothing, with corresponding median ratios of 3.75× for 14 and 3.70× for 30.

This last control prevents an overinterpretation. A VAE generally responds to local structure. Differencing two similar encoders can cancel common brightness responses and amplify the ratio. These measurements support investigating texture and resampling. They cannot establish that blur improves the video, identify a style-specific channel, or equate a global RGB offset with a lighting change. The crops share a location in the canvas, not matched semantics.

### Test B · One photograph behaves differently at two sizes

[Full-image code](full_probe.py) · [Scale and canvas controls](scale.py) · [Raw full-image results](full_probe.json) · [Raw controls](scale.json) · [Comparison code](compare.py)

For full frames I took the spatial mean of each of the 16 channels in `D(x)`. This gives a small summary of the average direction in which the two encoders differ. I measured the cosine between the vector for each transformed image and its own original vector. A value near 1 means similar direction, 0 means almost perpendicular and a negative value means the directions oppose each other to some degree.

| Same image, different representation | Development | Swiss station | Kyoto |
|---|---:|---:|---:|
| Native center crop, 640 × 360 | .971 | .985 | .995 |
| Full scene reduced by area to 640 × 360 | **.036** | .978 | .998 |
| Four half-size copies tiled to 1280 × 720 | **.039** | .978 | .998 |
| Reduced once, then bicubically enlarged to 1280 × 720 | .971 | **−.484** | **−.136** |

Horizontal mirroring of the development image gave .9998. A full-size 5 × 5 smoothing gave .304. The native crop and the half-size version share the exact same canvas dimensions while differing sharply in response. Tiling restores the dimensions without restoring the response. Re-enlarging the development scene largely restores the original direction even after information has been lost. In Swiss and Kyoto the same operation changes the direction sharply. A simple rule such as “small images fail” is inconsistent with these observations.

A second, exploratory comparison uses the eight earlier generated images. I averaged their eight full-image vectors and compared each other input with this reference. The original development image had cosine **−.403**, its mirror −.413 and the reduced version **+.893**. The five real photos ranged from +.795 to +.983. Leave-one-out comparisons inside the eight ranged from +.738 to +.983.

The striking observation is that the original development example is unusual at its native scale. **An equally important counterexample is Kyoto.** It aligns with the eight-input reference at +.983 and still gives the clearest new drawing. This global direction cannot serve as an anime classifier. Nor does it establish memorization. Averaging destroys local spatial evidence, and the reference group was chosen after inspecting crop measurements. The useful next question concerns which local features distinguish successful faces from smears.

The full-frame implementation uses the equivalent two-dimensional convolution for a single causal input with zero history. Against the regular VAE encode path on the development crop, the joint RMS discrepancy over both encoders was `7.51 × 10⁻⁸`. The crop repeat was exactly reproducible. These tests used float32 arithmetic on the archived values, including their original rounding. They do not model the 80 subsequent padded frames or the denoising trajectory.

## 7. How unusual is this relative to prior work?

Several ingredients have clear precedents. The strongest contribution of this case study is the documented sequence and the evidence left behind by an autonomous search.

| Related work | Relevant idea | How to position this experiment |
|---|---|---|
| [Bau et al., Rewriting a Deep Generative Model](https://arxiv.org/abs/2007.15646) | Localized associative rewrites of a generator using internal representations | Fitting intermediate generator responses has precedent. Here a transient failure supplies the drawing and a different component receives the persistent edit. |
| [Gandikota et al., Unified Concept Editing](https://arxiv.org/abs/2308.14761) | Closed-form diffusion concept edits through text projections | A useful comparison to Run 1. The selected edit instead lands in the image-conditioning encoder. |
| [Li et al., Universal Style Transfer via Feature Transforms](https://arxiv.org/abs/1705.08086) | Transferring appearance by whitening and coloring feature statistics | Run 3 uses a related idea in poorly registered areas. Clip 21 tests a global version and remains photographic. |
| [Cai et al., Diffusion Self-Distillation](https://arxiv.org/abs/2411.18616) | Use generated outputs to supply supervision for a diffusion model | The distinctive move here is selecting one usable frame from a rejected video, registering it, and solving shared image-encoder changes without backpropagation. |
| [Choi et al., Adaptive Low-Pass Guidance](https://arxiv.org/abs/2506.08456) | Change reference detail during image-to-video generation to affect motion | There is precedent for a fidelity and motion trade-off in the condition. This experiment leaves a fixed weight change and shows that reducing late conditioning drift alone did not restore branch motion. |

[Sparks of Weight Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) raises the question of what an agent can discover by intervening directly in weights. [Theta](https://weightspacelabs.ai/theta/) is a different kind of work on representations of networks. Here “VAE” means the image/video codec inside Wan. No separate model of weight space was required. I could not verify the Roboflow article from its live URL in this review, so I make no priority claim relative to it. This is a targeted comparison with relevant literature, not a claim of a world first.

### Which hypotheses survive?

| Claim | Assessment | Reason |
|---|---|---|
| Wan already has useful drawing ability | **Strong support** | 09 exhibits drawing without a supplied external art target. Base Wan continues an already-illustrated input. The first test includes routing and decoder changes. |
| Astra fitted a new mapping in the image encoder | **Directly verified** | Trace, fitter, activation hooks, temporal slices and the readout-subspace measurement agree. |
| The behavior required precise photo-to-drawing alignment | **Unresolved** | Local shuffling preserved much of the effect. Global statistics performed worse. The controls did not replicate every ingredient of 30. |
| The frozen edit transfers to at least one other subject | **Supported** | Kyoto is a distinct real photograph with a visibly redrawn character. The retriever adds weaker evidence. |
| The edit consistently restyles a complete scene, preserves motion and obeys arbitrary style requests | **Unsupported** | Poor openings, static branches, drift, lost detail and weak conversion elsewhere. All matched pairs ask for anime. |
| The model gained drawing knowledge absent from its training data | **Undetermined** | Behavior provides no direct access to the training corpus or post-training history. The program also injected explicit artistic constraints. |
| Text-to-video improved | **No evidence** | This is the image-to-video checkpoint. A path that bypasses these image encoder weights cannot directly benefit from their modification. |

**A defensible article claim**

> Starting from one photograph and one fixed prompt, Astra used a failed Wan render to create its own drawing target. It then fit six image-encoder kernels without backpropagation, leaving the video generator and decoder unchanged in the selected model. The edit produced a convincing character on the development shot and transferred to a new subject in Kyoto. The same experiment exposed a limit. Recovering the geometry of a painted scene proved easier than making that scene move.

One further distinction matters. The effect of a weight change can be established by matched inference even when the causal role of a particular target cannot. A direct test of the importance of the failed drawing would keep the same fitting code, strength, masks and render conditions and replace only that drawing.

### The next discriminating tests, in order

1. **Does the prompt still control the style?** Fix the Kyoto photo and its action. Repeat the pair with a live-action request and a matched photographic negative prompt, keeping base and edit identical within each condition. The two existing anime videos already provide one row of this comparison. Two additional renders identify whether the edit increases anime specifically under the anime request or imposes an unconditional illustration bias.
2. **Did frame 16 contribute something the hand-designed target could not?** At the 25 stage, hold the fitting views, spatial weights, ridge, budget and subsequent evaluation constant. Compare the real registered target against a source-only surrogate that also removes teacher-derived color, contour terms and the teacher-preservation guard. For finer attribution, repeat with a locally scrambled drawing and matched update norms. Evaluate the development shot and Kyoto without adjusting the recipes to each case. Keep one additional scene unseen until the comparison is locked.
3. **Where does scale sensitivity enter?** Compare base, 14, 25 and 30 on the same native, downsampled, tiled and re-enlarged views. Measure local face, clothing and background responses before and after down block 7, with one-at-a-time restorations. Escalate a small number of conflicting predictions to full renders. The aim is to test a mechanism, not tune a resize trick on the test set.
4. **Does the result repeat?** Freeze the prompt, checkpoint and evaluation rules before adding seeds. Score opening consistency, actual drawn structure, identity, local movement relative to camera and camera stability separately. Randomize left/right order and include failures. At roughly 15 minutes per render, each matched pair costs about 30 GPU-minutes or 15 minutes of wall time on two equally available GPUs.

No additional GPU tests were started for this review.

## 8. Audit record and reproducibility

The project Git history available here contains the initial commit. The experiment’s weight history is in [wspx session s_3452cb3d](../../traces/run5/session.json). Runs 2 and 3 include earlier conversation material. I treated a repeated record as one event, checked the parent IDs in the session and used tree and video hashes to disambiguate committed and staged renders.

- **23 weight commits.** Twenty-one have a numbered surviving video when the later 32 is included. The two unrendered intermediates are `35efea7` and `5d5d43e`. The remaining numbered clips are base and ten staged configurations. The [ledger](commits.csv) includes full commit IDs, parent, tree, recorded operations, driver and messages. A tracked tensor can have been restored to base.
- **37 render job records**, 32 marked done, 31 distinct archived video hashes. Two completed records map to the same bytes for 04. Three Run 2 jobs and two interrupted Run 5 starts lack a collected result. The later 32 is byte-identical to the MP4 in its separate render folder. Its association comes from that archive and its filename. It lacks the same in-session provenance as 01–31.
- **Eight session starts**, about 59,746.75 seconds or 16.60 hours on the cumulative lab clock. The five experimental runs include restarts. This clock is neither the sum of pure video sampling times nor a bill.
- **Request controls.** The 31 archived development videos match the session’s image hash and prompt. The request records give seed 0, 1280 × 720, 81 frames at 16 fps, 40 steps, guidance 3.5 and a common negative preset. The original [prompt](../../prompt.txt) asks for both an anime character and a painted moving environment. An early backend warning leaves uncertainty about how negative text was actually applied. Matching requests cannot certify identical internal execution.
- **Scope.** I used the local traces, exported session, scripts, manifests, saved videos and weight payloads. The live wspx configuration was inaccessible in this environment and the Modal volume query did not complete. I could not recover missing remote jobs, check an absolute pristine base VAE locally or replay the production renderer. The atlas uses stills for inspection. Measurements are computed from the original videos or tensors. No original project inputs, traces, outputs or weights were modified.

### Reproduce from the repository root

The existing local Python environment supplied NumPy, SciPy, Pillow, PyAV, safetensors, PyTorch 2.15.0, Diffusers 0.43.0 and markdown-it-py. The video and tensor checks need no inference. The three encoder probes run locally. Here python3 denotes the installation with SciPy, PyAV and Pillow. All summary data are provided alongside the scripts.

```sh
export HF_HUB_OFFLINE=1
PYTHON=../wspx/.venv/bin/python
python3 research/astra/measure.py
"$PYTHON" research/astra/weights.py
"$PYTHON" research/astra/holdouts.py
python3 research/astra/transfer.py
python3 research/astra/real5_viewer.py
"$PYTHON" research/astra/encoder_probe.py > research/astra/encoder_probe.json
"$PYTHON" research/astra/full_probe.py > research/astra/full_probe.json
"$PYTHON" research/astra/scale.py > research/astra/scale.json
"$PYTHON" research/astra/compare.py
"$PYTHON" research/astra/atlas.py
"$PYTHON" research/astra/article.py
```

All trace locations refer to the saved Markdown files, using one-based lines. Frames use zero-based indices. The atlas shows logged code excerpts for reading, including intermediate script revisions. The inspection scripts do not execute the driver’s logged commands.

