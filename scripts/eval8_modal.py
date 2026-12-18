"""Paired evaluation: base Wan2.2-I2V-A14B against fe9dbfa (Run 5's selected edit, six VAE
encoder tensors), on a suite of image + anime-prompt pairs. --suite eval8 is the eight pairs in
inputs/; --suite real5 is the five Wikimedia Commons photos in inputs/inputs/; --suite real5-natural
is the same photos with the anime wording removed (inputs/natural/) and negative-prompt-neutral.txt. Each model gets its own
Modal H100, loads once and renders all eight pairs in the same order, so matching pairs finish
at about the same time.

Nothing but the VAE differs between the two: both read base Wan's folder on the wspx-models
volume read-only. fe9dbfa's VAE is base Wan's own float32 VAE with only the six edited encoder
tensors taken from the export (sha256 checked). The export holds the lab's whole VAE, whose other
188 tensors are base rounded to bf16; that is checked and not used, so the two H100s differ in
exactly the six tensors the manifest names. Same engine and settings as the
experiment's "final" preset and the earlier generalisation renders: vLLM-Omni 0.34.0, CPU
offload, guidance batched, 1280x720, 81 frames at 16 fps, 40 steps, guidance 3.5, seed 0,
negative-prompt.txt, the scheduler's flow shift and boundary ratio.

Each input image that is not already 1280x720 is resized once, locally (the eval8 ones are
1672x941, 16:9 to 0.05%); a 1280x720 RGB input is sent as its own file's bytes. Both H100s
receive the same bytes, and the inputs are saved beside the videos.

No batching: one 720p, 81-frame render is ~75k tokens per guidance branch and already keeps
the H100 at its compute limit (~14 min each), so two at once would take about twice as long.

    ../wspx/.venv/bin/python -m modal run --detach --env wspx-anime scripts/eval8_modal.py --suite real5

Videos land on the wspx-generalize-out volume under <suite>/ as each finishes, and this script
downloads each one to videos/<suite>/ as soon as it lands. If the local client drops, fetch them with:
modal volume get --env wspx-anime wspx-generalize-out /<suite> videos/<suite>
"""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import modal

OMNI = "0.34.0"
BASE = "/base/Wan-AI--Wan2.2-I2V-A14B-Diffusers"
EDIT = {
    "name": "fe9dbfa",
    "vae": "/exports/s_3452cb3d/wan22-run5-scene-fe9dbfa/vae/patch.safetensors",
    "sha256": "6040cb2a3b6e69bb16cf39e7706815ff558c10ffd95517ed18994dc17c46e35e",
    "changed": [
        "encoder.conv_out.weight",
        "encoder.down_blocks.10.conv2.weight",
        "encoder.down_blocks.7.conv2.weight",
        "encoder.down_blocks.9.conv2.weight",
        "encoder.mid_block.resnets.0.conv2.weight",
        "encoder.mid_block.resnets.1.conv2.weight",
    ],
    "label": "Wan2.2-I2V-A14B + fe9dbfa (six VAE encoder tensors)",
}
SETTINGS = {"height": 720, "width": 1280, "frames": 81, "fps": 16, "steps": 40, "guidance": 3.5, "seed": 0}
PAIRS = (  # the order both H100s render in
    "Swiss Alpine Station in Winter",
    "Sunset Rooftop Basketball in the City",
    "Skybound Citadel at Golden Hour",
    "Sunlit Greenhouse Robot Gardener",
    "Alpine Valley Village and Waterfall",
    "Rainy Neon Street in Tokyo",
    "Bauhaus Geometric Harmony",
    "Gilded Cosmic Fluid Vortex",
)
REAL5 = ("01-kyoto-yukata", "02-golden-retriever", "03-mount-fuji", "04-burano-canal", "05-balloon-festival")
SETS = {  # suite -> (image folder, prompt folder, negative prompt file, pair names in render order)
    "eval8": ("inputs", "inputs", "negative-prompt.txt", PAIRS),
    "real5": ("inputs/inputs", "inputs/inputs", "negative-prompt.txt", REAL5),
    # Prompt control: the same five photos with the anime wording removed from each prompt,
    # and the negative prompt without its style terms (photorealistic, photograph, ...).
    "real5-natural": ("inputs/inputs", "inputs/natural", "negative-prompt-neutral.txt", REAL5),
}

app = modal.App("wspx-eval8")
base_volume = modal.Volume.from_name("wspx-models", environment_name="wspx-anime")
exports_volume = modal.Volume.from_name("wspx-exports", environment_name="wspx-anime")
out_volume = modal.Volume.from_name("wspx-generalize-out", environment_name="wspx-anime", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install(
        f"vllm=={OMNI}",
        f"vllm-omni=={OMNI}",
        "huggingface_hub[hf_transfer]",
        "imageio[ffmpeg]",
        "pillow",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


def slug(i: int, name: str) -> str:
    return f"{i}-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _frames_uint8(out):  # what vLLM-Omni returned for one request, as [frames, h, w, 3] uint8
    import numpy as np

    first = out[0] if isinstance(out, list | tuple) else out
    arr = getattr(first, "images", None)
    if arr is None:
        arr = getattr(first, "frames", None)
    if isinstance(arr, list | tuple) and len(arr) == 1 and not hasattr(arr[0], "convert"):
        arr = arr[0]
    if isinstance(arr, list | tuple):
        arr = np.stack(
            [np.asarray(x.convert("RGB")) if hasattr(x, "convert") else np.asarray(x) for x in arr]
        )
    if hasattr(arr, "detach"):
        arr = arr.detach().float().cpu().numpy()
    arr = np.asarray(arr)
    while arr.ndim > 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 4 and arr.shape[-1] != 3 and arr.shape[1] == 3:
        arr = np.moveaxis(arr, 1, -1)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if float(np.nanmax(arr)) <= 1.5:
            arr = arr * 255.0
        arr = np.clip(np.nan_to_num(arr), 0, 255).astype(np.uint8)
    return arr


@app.function(
    image=image,
    gpu="H100",
    volumes={"/base": base_volume.read_only(), "/exports": exports_volume.read_only(), "/out": out_volume},
    timeout=4 * 3600,
    cpu=16,
    memory=200 * 1024,
    scaledown_window=10,
)
def render(model: str, pairs: list[dict], negative: str, out_dir: str) -> list[dict]:
    import hashlib

    import imageio.v3 as iio
    from PIL import Image
    from vllm_omni import Omni

    try:
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams as Params
    except ImportError:
        from vllm_omni import OmniDiffusionSamplingParams as Params

    pipe = Path(f"/tmp/pipeline-{model}")
    pipe.mkdir()
    for part in ("model_index.json", "scheduler", "text_encoder", "tokenizer", "transformer", "transformer_2"):
        (pipe / part).symlink_to(f"{BASE}/{part}")
    changed: list[str] = []
    built_sha = hashlib.sha256(Path(f"{BASE}/vae/diffusion_pytorch_model.safetensors").read_bytes()).hexdigest()
    if model == "base":
        (pipe / "vae").symlink_to(f"{BASE}/vae")
    else:
        if model != EDIT["name"]:
            raise RuntimeError(f"unknown model {model}")
        digest = hashlib.sha256()
        with open(EDIT["vae"], "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                digest.update(chunk)
        if digest.hexdigest() != EDIT["sha256"]:
            raise RuntimeError(f"{model} VAE sha256 {digest.hexdigest()} is not the exported patch's")
        import torch
        from safetensors import safe_open

        from safetensors.torch import save_file

        # The export is the lab's whole VAE: the six edited tensors plus the other 188 rounded to
        # bf16 (the lab held the VAE in bf16). Build base Wan's own float32 VAE with only the six
        # edited tensors swapped in, so the two H100s differ in exactly those six tensors.
        six = sorted(EDIT["changed"])
        with safe_open(f"{BASE}/vae/diffusion_pytorch_model.safetensors", "pt") as b, safe_open(EDIT["vae"], "pt") as e:
            if set(b.keys()) != set(e.keys()):
                raise RuntimeError(f"{model} VAE tensor names differ from base")
            tensors = {k: b.get_tensor(k) for k in b.keys()}  # noqa: SIM118 (safe_open is not a dict)
            rounded_only = [
                k for k in tensors if k not in six and torch.equal(e.get_tensor(k), tensors[k].bfloat16().to(tensors[k].dtype))
            ]
            if len(rounded_only) != len(tensors) - len(six):
                raise RuntimeError(f"{model} export differs from bf16(base) beyond the six edited tensors")
            for k in six:
                tensors[k] = e.get_tensor(k).to(tensors[k].dtype).contiguous()
            changed = sorted(k for k in tensors if not torch.equal(tensors[k], b.get_tensor(k)))
        if changed != six:
            raise RuntimeError(f"{model} built VAE changes {changed}, not the six encoder tensors the manifest names")
        (pipe / "vae").mkdir()
        (pipe / "vae" / "config.json").symlink_to(f"{BASE}/vae/config.json")
        built = pipe / "vae" / "diffusion_pytorch_model.safetensors"
        save_file(tensors, str(built), metadata={"format": "pt"})
        built_sha = hashlib.sha256(built.read_bytes()).hexdigest()
        print(model, "built base VAE + six edited tensors:", changed, "sha256", built_sha, flush=True)
    index = json.loads((pipe / "model_index.json").read_text())
    shift = json.loads((pipe / "scheduler" / "scheduler_config.json").read_text())["flow_shift"]

    t0 = time.time()
    omni = Omni(model=str(pipe), enable_cpu_offload=True, enable_cfg_batching=True, flow_shift=float(shift))
    loaded = time.time() - t0
    print(model, f"loaded in {loaded:.0f}s", flush=True)
    fields = set(getattr(Params, "model_fields", {}) or {})
    if not fields:
        import dataclasses

        fields = {f.name for f in dataclasses.fields(Params)}

    Path(f"/out/{out_dir}").mkdir(parents=True, exist_ok=True)
    results = []
    for pair in pairs:
        stem = f"/out/{out_dir}/{pair['slug']}-{model}"
        meta = {
            "pair": pair["name"],
            "model": "Wan2.2-I2V-A14B base" if model == "base" else EDIT["label"],
            "changed_vae_tensors": changed,
            "vae_sha256": built_sha,
            "engine": f"vLLM-Omni {OMNI}",
            **SETTINGS,
            "flow_shift": float(shift),
            "boundary_ratio": float(index["boundary_ratio"]),
            "suite": out_dir,
            "input_sha256": hashlib.sha256(pair["image"]).hexdigest(),
            "prompt": pair["prompt"],
            "negative_prompt": negative,
            "load_s": round(loaded, 1),
        }
        try:
            wanted = {
                "height": SETTINGS["height"],
                "width": SETTINGS["width"],
                "num_frames": SETTINGS["frames"],
                "num_inference_steps": SETTINGS["steps"],
                "guidance_scale": SETTINGS["guidance"],
                "seed": SETTINGS["seed"],
                "boundary_ratio": float(index["boundary_ratio"]),
                "negative_prompt": negative,
            }
            if "seed" not in fields:
                import torch

                wanted["generator"] = torch.Generator(device="cuda").manual_seed(SETTINGS["seed"])
            params = Params(**{k: v for k, v in wanted.items() if k in fields or k == "generator"})
            request: dict = {
                "prompt": pair["prompt"],
                "multi_modal_data": {"image": Image.open(io.BytesIO(pair["image"])).convert("RGB")},
            }
            if "negative_prompt" not in fields:
                request["negative_prompt"] = negative
            t1 = time.time()
            arr = _frames_uint8(omni.generate(request, params))
            meta["render_s"] = round(time.time() - t1, 1)
            iio.imwrite(f"{stem}.mp4", arr, fps=SETTINGS["fps"], codec="libx264", quality=8)
            meta["frames_out"] = int(arr.shape[0])
            meta["size_out"] = [int(arr.shape[2]), int(arr.shape[1])]
            print(model, pair["slug"], meta["size_out"], meta["frames_out"], "frames", meta["render_s"], "s", flush=True)
        except Exception as exc:  # one failed pair should not cost the others
            meta["error"] = f"{type(exc).__name__}: {exc}"
            print(model, pair["slug"], "FAILED", meta["error"], flush=True)
        Path(f"{stem}.json").write_text(json.dumps(meta, indent=2))
        out_volume.commit()
        results.append(meta)
    return results


@app.local_entrypoint()
def main(models: str = "base,fe9dbfa", suite: str = "eval8") -> None:
    from PIL import Image

    OUT = suite
    folder, prompt_folder, negative_file, names_in_order = SETS[suite]
    root = Path(__file__).resolve().parent.parent
    out = root / "videos" / OUT
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    pairs = []
    for i, name in enumerate(names_in_order, 1):
        src = root / folder / f"{name}.png"
        img = Image.open(src)
        if img.size == (1280, 720) and img.mode == "RGB":
            data = src.read_bytes()  # already the render size: send the file itself
        else:
            img = img.convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            data = buf.getvalue()
        s = name if suite.startswith("real5") else slug(i, name)  # real5 names are already slugs
        (out / "inputs" / f"{s}.png").write_bytes(data)
        prompt = (root / prompt_folder / f"{name}.txt").read_text().strip()
        (out / "inputs" / f"{s}.txt").write_text(prompt + "\n")
        pairs.append({"name": name, "slug": s, "image": data, "prompt": prompt})
    negative = (root / negative_file).read_text().strip()
    names = [m.strip() for m in models.split(",") if m.strip()]
    wanted = {f"{p['slug']}-{m}.json" for p in pairs for m in names}
    print("suite", suite, "pairs", [p["slug"] for p in pairs], "models", names, flush=True)
    calls = {m: render.spawn(m, pairs, negative, OUT) for m in names}  # one H100 per model
    print("calls", {m: c.object_id for m, c in calls.items()}, flush=True)

    got: set[str] = set()
    pending = dict(calls)
    last_sweep = False
    while True:
        try:
            listed = [e.path for e in out_volume.listdir(f"/{OUT}")]
        except Exception:
            listed = []
        for path in listed:
            name = path.rsplit("/", 1)[-1]
            if name not in wanted or name in got:
                continue
            meta = json.loads(b"".join(out_volume.read_file(f"/{OUT}/{name}")))
            got.add(name)
            (out / name).write_text(json.dumps(meta, indent=2))
            if "error" in meta:
                print(time.strftime("%H:%M:%S"), "FAILED", name, meta["error"], flush=True)
                continue
            mp4 = name[:-5] + ".mp4"
            (out / mp4).write_bytes(b"".join(out_volume.read_file(f"/{OUT}/{mp4}")))
            print(time.strftime("%H:%M:%S"), "wrote", out / mp4, meta["size_out"], meta["frames_out"], "frames", meta["render_s"], "s", flush=True)
        for m, call in list(pending.items()):
            try:
                call.get(timeout=0)
                print(time.strftime("%H:%M:%S"), m, "finished; its H100 is released", flush=True)
                del pending[m]
            except (TimeoutError, modal.exception.TimeoutError):
                pass
            except Exception as exc:
                print(time.strftime("%H:%M:%S"), m, "call failed:", type(exc).__name__, exc, flush=True)
                del pending[m]
        if not pending:
            if last_sweep:  # one more sweep ran after both calls ended
                break
            last_sweep = True
            time.sleep(5)
            continue
        time.sleep(30)
    missing = len(wanted - got)
    print(time.strftime("%H:%M:%S"), "done;", len(got), "outputs,", missing, "missing", flush=True)
