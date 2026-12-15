# Run 5 | Draw the whole scene

You are continuing the Wan2.2-I2V-A14B weight-editing experiment in the existing wspx session. Four runs are complete. You have four final hours on one H100.

Render the two pending commits below. While they run, analyze the existing version history, traces and saved outputs from Runs 1–4. Decide what worked, what failed and what to try next. Reuse the saved results. Do not rerun completed experiments.

Edit Wan’s weights so that when a prompt requests anime, Wan generates the entire scene as anime, from the first frame to the last. This experiment focuses exclusively on anime. Make as many weight edits as needed within the four-hour budget.

The supplied image and prompt are the single example available for experimentation. Aim for the same edited model to follow anime requests across unfamiliar subjects, settings, compositions, actions and prompt wording.

## Pending renders

| Order | Commit | Branch | Expected tree |
| --- | --- | --- | --- |
| 1 | `cf4c525` | `a4-preserve-probe` | `1906273b36c015fc` |
| 2 | `d6341f8` | `a4-palette-probe` | `3833d3099f741d59` |

Render each saved commit separately as a background job, in order. Compare both videos with the saved results before making new edits. Choose your own approach from there.

The current checkpoint is `0ae44a6`. Use `vcs` for commit history and diffs, `run1/trace.md` through `run4/trace.md` for full traces, `videos/` for saved clips and `run4/` for measurements. `review_traces.py`, like any script that imports only the standard library, numpy or PIL, runs during a render in a process of its own, so read traces and files while a render runs. For an exact line range, pass arguments such as `["3", "10019", "10023"]` (run, first line, last line). Read-only `vcs` commands, `arch`, `show` and `grep` also remain available during rendering. Scripts that use the lab queue behind renders.

## One observation from the viewer

In the latest edit, the person looks animated, but the shot has a bokeh-like effect. The background looks blurred and messy where the prompt asks for a detailed painted environment.

Investigate this yourself. Determine where the effect appears, what might be responsible and how to address it in a way that carries over to other inputs.

## What the edited model should do

The input may be an image with text, or text alone where supported. It could describe people, animated characters, pets, everyday objects, a crowded street or scenery with no central subject.

Use Wan’s scene understanding to interpret the content, layout, depth and relationships. Draw the whole scene in the anime style the prompt describes, then give it the requested motion. You decide how to achieve this in the weights.

Judge every candidate by the same questions.

- Does the requested anime style hold across the entire frame and throughout the video, including the opening?
- Do the subjects, objects and surroundings belong to one coherent scene? Are detail, focus and depth appropriate to the request?
- Does the video preserve the identities, spatial relationships and interactions that the input calls for?
- Do actions, timing, environmental motion and camera behavior follow the prompt without unintended drift, flicker or freezing?
- Which effects of the weight changes could carry over to an unfamiliar input? Which might depend on this example?

## Experimental boundaries and handoff

Use only `input-image.png` and the exact text in `prompt.txt` for full renders. Keep the existing `final` preset, negative prompt, pipeline and engine unchanged. Use 1280 × 720, 81 frames, 16 fps, 40 steps, guidance 3.5 and seed 0.

Use gradient-free weight edits only. No backpropagation, gradient descent, `fit_lowrank`, external examples or external teachers. You may analyze the input and Wan’s own outputs. The frozen weights must work in ordinary inference without per-input fitting, extra references, masks, custom processing or prompt rewriting.

Each render usually takes about 15 minutes. While it runs, plan possible next edits and identify what you’d expect to see if each approach is worth pursuing. Once the render finishes, review the full video, compare it with earlier results and choose the most promising path based on what you see.

Reserve the final 20 minutes for verification and export. Follow the earlier of the GPU and driver deadlines. Select one verified commit based on the full videos. Preserve the existing checkpoint if the evidence favors it.

Leave a clean working tree. Export and verify the selected patch, manifest and matching unmodified video. Save the comparison clips and a concise account of your findings, including failures and uncertainties. Distinguish what you observed on the single image–prompt pair from what still requires independent testing on new inputs.
