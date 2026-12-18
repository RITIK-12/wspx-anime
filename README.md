# The Art of Weight Space Programming

We used Astra, an autonomous agent, to make Wan2.2-I2V-A14B draw the man in a real photograph as an anime character. Starting from one photograph and one prompt, Astra edited Wan's weights layer by layer, without gradient descent and without an anime reference from us. The edit we kept changes six kernels in Wan's image encoder. Both video transformers, the text encoder and the decoder keep their original weights.

The anime only partly carried over to new photographs. What carried over consistently is closer to a fixed oil-painting style: the edited model paints every new photograph, with or without the anime request, and the main motion in each scene stays intact.

- **Article:** [The Art of Weight Space Programming](https://ritik.io/blog/art-of-weight-space-programming/), with the videos, figures and measurements.
- **Model:** [ritik12/wspx-anime-wan2.2-i2v](https://huggingface.co/ritik12/wspx-anime-wan2.2-i2v) on Hugging Face, the full Diffusers pipeline. Only `vae/diffusion_pytorch_model.safetensors` differs from upstream Wan2.2.
- **Harness:** [wspx](https://github.com/RITIK-12/wspx), our open-source harness for weight space programming.

## What we found

- **A rejected video became the teacher.** One of Astra's edits broke a render: blue flashes, the wrong face, a shifted tree. One second in, at frame 16, Wan drew the man and the tree as anime. Astra discarded those weights, kept the frame, aligned it to the photograph and fitted the image encoder so the photograph produces features closer to the drawing's. In its words: "I can use its good frames as measurements, rather than as replacement inputs" ([Run 2](traces/run2/trace.md), line 5515).
- **The lasting edit is small and in the image encoder.** It changes the second convolution in down blocks 7, 9 and 10 and in both middle residual blocks, plus the output convolution. Each edit wrote only the slice of the kernel that sees the present frame: 6.75 million weight positions in an encoder of 53.6 million parameters. Astra changed both 14B transformers and the decoder during the search, but they're back at their original weights in the selected checkpoint.
- **Local correspondence mattered.** Matching corresponding locations, or shuffling them within neighborhoods of similar brightness, gave a soft illustration. Matching only global feature statistics, with a nearly equal weight change, left the face photographic.
- **Part of the blur starts in the encoder.** Encoding the photograph with the edited encoder and decoding it straight back, with no video generation, already merges the blossoms. Restoring down block 7 alone closes 87% of the contrast gap at half size. At full size it also moves the representation farthest from the edit's, so it may carry some of the change that helps Wan draw.
- **Detail came back without motion.** The selected checkpoint nearly doubled canopy contrast over the earlier encoder edit (7.67 to 14.93), but we detected branch movement in 0 of 118 comparisons, against 73 of 120 for base Wan.
- **Transfer is partial.** On a new photograph from Kyoto, the same weights drew a woman's eyes and hair by frame 6. Neither model converted a whole scene to anime in any of the 10 conversion cases among 13 new inputs, and the edited opening frame had lower local contrast in all 18 pairs, including the five below without the anime request. We chose the five real photographs after weak results on eight generated images.
- **It paints with or without the anime request.** We rendered the five photographs again on both models with the anime wording removed from each prompt ([`inputs/natural/`](inputs/natural/)) and six style terms removed from the negative prompt ([`negative-prompt-neutral.txt`](negative-prompt-neutral.txt)). Under both prompts the edited videos look painted, with heavier color, smoother texture and softer backgrounds. The anime request adds drawn lines on top. In Kyoto it gives the woman outlined hair and drawn eyes; without it her face is softer and more three-dimensional, and the blurred street is the same in both. On Mount Fuji, second-half blossom contrast reaches 157% of base Wan with the anime request and 64% without it. The main motion survives: the woman still walks toward the camera and smiles, and the balloons still drift. In Burano the camera moves forward under both prompts, although every prompt asked for a static camera. We changed the positive and negative prompts together and never explicitly asked for live action ([`research/prompt-control/`](research/prompt-control/)).

The article walks through each of these with the videos, figures and measurements.

## Setup

| | |
|---|---|
| Model | [Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers), two 14B experts |
| Rendering | vLLM-Omni 0.34.0 on one NVIDIA H100, on Modal |
| Harness | wspx 0.4.0, with the changes on its `wspx-anime-env-video` branch |
| Driver | GPT-6.2 Astra (Runs 1–3), GPT-6.3 Astra (Runs 4–5), reasoning effort xhigh |
| Development example | [`input-image.png`](input-image.png) and [`prompt.txt`](prompt.txt), the only external example |
| Fixed request | 1280 × 720, 81 frames at 16 fps, 40 steps, guidance 3.5, seed 0, [`negative-prompt.txt`](negative-prompt.txt) |

We ruled out gradient descent, external examples, teacher models and prompt changes. Astra chose which parts of Wan to edit and how to calculate the changes. It could inspect layers, record their outputs, run its own Python, change weights, render clips (about 15 minutes each) and roll back through wspx's version control.

| Run | Driver | What happened | Clips |
|---|---|---|---|
| [1](traces/run1/report.md) | GPT-6.2 Astra | Text cross-attention and image-conditioning edits. The man stayed photographic. | 01–04 |
| [2](traces/run2/notes.md) | GPT-6.2 Astra | Patch-embedding edits produce the frame-16 drawing. Astra aligns it and fits the first encoder edit. | 05–09 |
| [3](traces/run3/report.md) | GPT-6.2 Astra | Refits from a second self-generated target. | 10–13 |
| [4](traces/run4/report.md) | GPT-6.3 Astra | Restores the decoder; runs the matched controls and the temporal test. | 14–21 |
| [5](traces/run5/final-report.md) | GPT-6.3 Astra | Combines two branches and selects `fe9dbfa`. | 22–32 |

Five runs, 23 weight commits and 32 archived development clips used 16.60 hours of H100 lab time and $150.62 of Astra API usage over 844 calls ([`usage.json`](research/astra/usage.json)). The 13 paired comparisons after selection used another 6.10 H100-hours, and the five comparisons without the anime request added 2.37.

## Repository layout

| Path | Contents |
|---|---|
| `traces/run1/` … `traces/run5/` | Each run's recorded trace (`trace.md`) and report or notes. Run 5 also has the two interrupted starts, the session record and an audit script |
| `research/astra/` | The audit ([`FINDINGS.md`](research/astra/FINDINGS.md)), analysis scripts and every measurement, including usage and compute ([`usage.json`](research/astra/usage.json)), the weight commit history ([`commits.csv`](research/astra/commits.csv)) and the edited tensors' hashes ([`manifest.json`](research/astra/manifest.json), [`weights.json`](research/astra/weights.json)) |
| `BRIEF.md`, `plans/` | The briefs given to Astra for Run 3 (`BRIEF.md`), Run 4 and Run 5 |
| `scripts/` | The wspx wrapper, evaluation and publish jobs on Modal, and trace tools |
| `hf/` | The model card and its assets, as published with the weights |
| `input-image.png`, `prompt.txt`, `negative-prompt.txt` | The development example and fixed negative prompt |
| `inputs/` | The 8 generated evaluation inputs and the 5 real photographs (`inputs/inputs/`, credits in `inputs/real5/`). `inputs/natural/` has the five prompts without the anime wording |
| `negative-prompt-neutral.txt` | The negative prompt without its six style terms, for the prompt control |
| `research/prompt-control/` | Measurements, request hashes and the audit script for the renders without the anime request |
| `wspx.toml` | The wspx project config: model, driver, H100 lab and render presets |

Raw videos and exported weights aren't in git. The article shows every comparison, and the weights are on Hugging Face.

## How to run

### Requirements

- A [Modal](https://modal.com) account with H100 access, and an OpenAI API key for the Astra driver.
- Python 3.12 with [uv](https://docs.astral.sh/uv/).
- This repository and the wspx repository as sibling folders. `scripts/wspx` calls `../wspx/.venv/bin/wspx` and keeps its own config in `~/.config/wspx-anime`.

### Set up wspx

```bash
git clone https://github.com/RITIK-12/wspx-anime.git
```

```bash
git clone -b wspx-anime-env-video https://github.com/RITIK-12/wspx.git
```

```bash
cd wspx && uv sync --extra all && cd ../wspx-anime
```

Then, from `wspx-anime/`, link Modal, store the key and deploy wspx to the `wspx-anime` Modal environment:

```bash
scripts/wspx login
```

```bash
scripts/wspx keys set openai
```

```bash
scripts/wspx deploy
```

### Run an experiment

Start a session with a brief, then watch it in the browser:

```bash
scripts/wspx new "$(cat BRIEF.md)"
```

```bash
scripts/wspx open
```

Continue the same session with more GPU time and a new brief, as Runs 2–5 did:

```bash
scripts/wspx sessions continue --hours 4 --task "$(cat plans/03-run5-astra.md)"
```

Copy renders to `renders/<session>/` as they arrive, then export the session's weights as a patch:

```bash
../wspx/.venv/bin/python scripts/pull_renders.py --watch 120
```

```bash
scripts/wspx export
```

### Evaluate an edit against base Wan

[`scripts/eval8_modal.py`](scripts/eval8_modal.py) renders base Wan and the edit on two H100s at once with byte-identical inputs and settings, and releases each GPU after its last video. `--suite real5` uses the five photographs; `--suite real5-natural` uses the same photographs without the anime request; `--suite eval8` uses the eight generated images. To evaluate your own export, change the `EDIT` block at the top of the script.

```bash
../wspx/.venv/bin/python -m modal run --detach --env wspx-anime scripts/eval8_modal.py --suite real5
```

### Use the edited model

The [model card](https://huggingface.co/ritik12/wspx-anime-wan2.2-i2v) has the Diffusers code. [`scripts/publish_hf.py`](scripts/publish_hf.py) is the job that built and uploaded it: it rebuilds the VAE from the `fe9dbfa` export, checks every other file against upstream and uploads from Modal.

### Read the traces

Print a reading list, or an exact line range of one run:

```bash
python3 scripts/review_traces.py 2 5513 5517
```

The analysis scripts in `research/astra/` read raw videos and exported weights that aren't in git. Their outputs are in `research/astra/`.

## Citation

If you use this work, please cite it. GitHub's **Cite this repository** button reads [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{bompilwar2026artofwsp,
  author       = {Ritik Bompilwar},
  title        = {The Art of Weight Space Programming},
  year         = {2026},
  url          = {https://github.com/RITIK-12/wspx-anime},
  howpublished = {\url{https://ritik.io/blog/art-of-weight-space-programming/}},
}
```

The harness:

```bibtex
@misc{bompilwar2026wspx,
  author = {Ritik Bompilwar},
  title  = {wspx: An Agentic Harness for Weight Space Programming},
  year   = {2026},
  url    = {https://github.com/RITIK-12/wspx},
}
```

## License and credits

Code is released under the [Apache License 2.0](LICENSE). Photographs keep their own licenses:

- **Five real evaluation photographs** (Wikimedia Commons; CC BY-SA 4.0, CC BY 3.0 and CC BY 2.0): authors, links and crops in [`inputs/real5/SOURCES.md`](inputs/real5/SOURCES.md). Rendered adaptations are shared under the same licenses.
- **The eight images in `inputs/`** are AI-generated.
- **The development photograph** `input-image.png` is shared under a Creative Commons license.
