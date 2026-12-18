---
license: apache-2.0
base_model: Wan-AI/Wan2.2-I2V-A14B-Diffusers
library_name: diffusers
pipeline_tag: image-to-video
language:
  - en
tags:
  - wan2.2
  - image-to-video
  - anime
  - model-editing
  - weight-editing
  - wspx
---

# Wan2.2-I2V-A14B with an agent-found anime encoder edit (`fe9dbfa`)

**[Blog post](https://ritik.io/blog/art-of-weight-space-programming/)** · **[GitHub: traces, data and code](https://github.com/RITIK-12/wspx-anime)** · **[wspx harness](https://github.com/RITIK-12/wspx)**

This is [Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) with six convolution tensors changed in its VAE image encoder. An autonomous agent, GPT-6.3 Astra driving [wspx](https://github.com/RITIK-12/wspx), found the edit from one photograph and one prompt, using gradient-free weight edits only. On photographs of people, the edited model often draws the person as an anime character when the prompt asks for anime. Base Wan keeps them photographic. Across new photographs, its most consistent effect is a painted, oil-painting-like look that appears with or without the anime request. The anime prompt adds drawn lines on top, and the main motion in each scene stays intact.

This is a research artifact, not a production anime model. Backgrounds lose detail, the first frame is degraded, and no test converted a whole scene to anime. See [Limitations](#limitations).

[![Frame 40 from base Wan (left) and this model (right), same photograph, prompt, seed and settings.](assets/kyoto-frame40.jpg)](assets/kyoto.mp4)

*Frame 40 of base Wan (left) and this model (right), from the same photograph, prompt, seed and settings. The photograph was not used to make the edit. Click for both videos side by side. Derived from a photograph by Basile Morin, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

The full story is in the blog post, [The Art of Weight Space Programming](https://ritik.io/blog/art-of-weight-space-programming/). Every trace, report, measurement and evaluation input is on [GitHub](https://github.com/RITIK-12/wspx-anime).

## What changed

| Component | Weights |
|---|---|
| VAE image encoder | Six tensors edited |
| VAE decoder | Original |
| High-noise transformer (14B) | Original |
| Low-noise transformer (14B) | Original |
| Text encoder (UMT5-XXL) | Original |

The six edited tensors in `vae/diffusion_pytorch_model.safetensors`:

- `encoder.down_blocks.7.conv2.weight`
- `encoder.down_blocks.9.conv2.weight`
- `encoder.down_blocks.10.conv2.weight`
- `encoder.mid_block.resnets.0.conv2.weight`
- `encoder.mid_block.resnets.1.conv2.weight`
- `encoder.conv_out.weight`

Only the current-time slice of each causal 3 × 3 × 3 kernel was written: 6.75 million values, about 0.02% of the pipeline's parameters. The VAE stays in float32, like upstream.

Every other file is byte-identical to upstream revision [`596658f`](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/tree/596658fd9ca6b7b71d5057529bbf319ecbc61d74). Its SHA-256 was checked against upstream before upload.

| File | SHA-256 |
|---|---|
| `vae/diffusion_pytorch_model.safetensors`, this model | `fbed15b3ca169174db5d1e136da0642e49cb8d9b9d763cf9e45ad2ec9b516e5d` |
| `vae/diffusion_pytorch_model.safetensors`, upstream | `d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793` |

## Usage

The weights load like upstream Wan2.2 I2V in Diffusers:

```python
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.utils import export_to_video, load_image

repo = "{{REPO}}"
vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32)
pipe = WanImageToVideoPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()  # or pipe.to("cuda") on an 80 GB+ GPU

image = load_image("photo.png").resize((1280, 720))
prompt = (
    "Anime. A scene from a modern Japanese anime series, with anime character design, "
    "cel shading and clean line art. ..."  # then describe the scene and the motion
)
negative_prompt = (
    "photorealistic, photograph, real photo, 3D render, CGI, realistic skin texture, blurry, "
    "low quality, deformed face, distorted hands, extra fingers, flickering, jitter, frozen frame, "
    "watermark, text, subtitles"
)
frames = pipe(
    image=image,
    prompt=prompt,
    negative_prompt=negative_prompt,
    height=720,
    width=1280,
    num_frames=81,
    num_inference_steps=40,
    guidance_scale=3.5,
    generator=torch.Generator("cpu").manual_seed(0),
).frames[0]
export_to_video(frames, "out.mp4", fps=16)
```

Only the VAE differs from upstream. If you already have the base model, load just this repo's VAE and pass it to `WanImageToVideoPipeline.from_pretrained("Wan-AI/Wan2.2-I2V-A14B-Diffusers", vae=vae, ...)`.

Every result on this page was rendered with [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 0.34.0 on one H100, at 1280 × 720, 81 frames at 16 fps, 40 steps, guidance 3.5 and seed 0, with the negative prompt above. The snippet uses the same settings in Diffusers. We have not compared Diffusers output with those renders.

## How the edit was made

The agent had one photograph of a man under a cherry tree, one anime prompt and five sessions on one H100. It could inspect the architecture, measure activations, run its own Python, edit weights, render clips and roll back through wspx's version control. It judged each clip by looking at its frames. Backpropagation, gradient descent, external examples, teacher models and prompt changes were not allowed.

1. **Text and conditioning edits.** Edits to text cross-attention and image conditioning changed timing and framing, but the man stayed photographic.
2. **A drawing from a failed render.** One edit broke a render, but at frame 16 Wan drew the man with cel shading and the tree with inked branches. The agent discarded those weights and kept the frame as a target.
3. **A closed-form encoder fit.** The agent registered that drawing to the photograph. For each edited convolution, it solved a regularized least-squares problem, `min_D ‖W^½ (X D − R)‖² + λ ‖D‖²`, so the encoder's features of the photograph move toward its features of the drawing.
4. **Refinement and selection.** Later runs added a second self-generated target, restored the decoder, ran matched controls and blended two branches. The agent selected commit `fe9dbfa`.

Controls on the development example:

- A fit to the aligned drawing gave a soft illustration.
- A fit of matched strength using only global feature statistics stayed photographic.
- Restoring the decoder left the man drawn.

## Evaluation on unseen inputs

After freezing the weights, we compared base Wan and this model on 13 new image–prompt pairs: 8 AI-generated images and 5 Wikimedia Commons photographs. Each pair used byte-identical inputs and settings, at one seed.

| Input | This model compared with base Wan |
|---|---|
| Kyoto, woman with umbrella | Drawn eyes and outlined hair by frame 6. The street stays soft and her face distorts late. |
| Golden retriever | A partly illustrated dog. The golden coat turns dark brown. |
| Mount Fuji | Blossoms gain strong outlines. The town and lake lose detail. |
| Burano canal, balloon festival | Mostly color shifts and blur. The camera drifts in Burano. |
| 8 AI-generated images | Lost detail and shifted color. No drawn subjects. |

Neither model converted a whole scene to anime, from first frame to last, in any of the 10 conversion cases. The other 3 inputs test preservation: one is already anime and two are abstract. Real photographs did better than generated images, but source, brightness and subject varied together, so the cause is unknown. We chose the photographs after the generated set had done poorly. All reviews were unblinded.

### Without the anime request

We rendered the five photographs again on both models, with the anime wording removed from each prompt and six style terms (`photorealistic`, `photograph`, `real photo`, `3D render`, `CGI`, `realistic skin texture`) removed from the negative prompt. Everything else stayed the same. Under both prompts this model's videos look painted, with heavier color, smoother texture and softer backgrounds.

| Input | With the anime request | Without it |
|---|---|---|
| Kyoto | Outlined hair, drawn eyes, hatch marks on her cheeks | A softer, more three-dimensional face, still waxy. The same blurred street |
| Golden retriever | A partly illustrated dog with a dark brown coat | The dog turns toward the camera. The coat is dark brown again |
| Mount Fuji | Blossom contrast reaches 157% of base Wan | Blossom contrast reaches 64% of base Wan. The lake is near 71–72% either way |
| Burano | The camera moves forward | The camera moves forward |
| Balloon festival | The sky turns turquoise | The sky turns turquoise |

The main motion survives under both prompts: the woman in Kyoto still walks toward the camera and smiles, and the balloons still drift. The positive and negative prompts changed together, and no prompt explicitly asked for live action. Measurements and request hashes are in [`research/prompt-control/`](https://github.com/RITIK-12/wspx-anime/tree/main/research/prompt-control).

## Limitations

- **It affects every input image.** The edit changes how the image encoder reads every input, whatever the prompt asks. Without the anime request it still paints the scene, lowers the opening contrast and, in Burano, moves the camera. We have not tested a prompt that explicitly asks for live action.
- **The opening is weaker.** Local contrast at frame 0 was lower than base Wan in all 18 pairs, including the five without the anime request.
- **Backgrounds lose detail.** Backgrounds often turn soft and blurred rather than drawn. Colors can shift.
- **Some motion is lost.** On the development example, branches that sway in base Wan stayed still.
- **Narrow evidence.** The edit was found from one example and tested at one seed on 13 inputs.
- **Upstream terms apply.** The model inherits Wan2.2's limitations, biases and usage terms.

## License

The weights are released under Apache 2.0, the same license as Wan2.2. The only modified file is `vae/diffusion_pytorch_model.safetensors`, as described above.

The comparison image and video in `assets/` are derived from [a photograph by Basile Morin](https://commons.wikimedia.org/wiki/File:Portrait_photograph_of_a_walking_woman_wearing_a_red_yukata_with_an_oil-paper_umbrella%2C_in_Gion%2C_Kyoto%2C_Japan.jpg). They are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Citation

```bibtex
@misc{bompilwar2026artofwsp,
  author       = {Ritik Bompilwar},
  title        = {The Art of Weight Space Programming},
  year         = {2026},
  url          = {https://github.com/RITIK-12/wspx-anime},
  howpublished = {\url{https://ritik.io/blog/art-of-weight-space-programming/}},
}

@article{wan2025,
  title   = {Wan: Open and Advanced Large-Scale Video Generative Models},
  author  = {Team Wan and others},
  journal = {arXiv preprint arXiv:2503.20314},
  year    = {2025},
}
```
