"""Publish the edited Wan2.2-I2V-A14B pipeline (fe9dbfa) to the Hugging Face Hub, from Modal.

The published repo is upstream Wan2.2-I2V-A14B-Diffusers with one weight file replaced:
vae/diffusion_pytorch_model.safetensors, which is base Wan's own float32 VAE with only the six
fe9dbfa encoder tensors swapped in (the same build scripts/eval8_modal.py evaluated). Every other
file goes up from the read-only copy of upstream on the wspx-models volume, after its hash is
checked against upstream's. The model card is hf/MODEL_CARD.md.

    modal run scripts/publish_hf.py                          # dry run: build and check, no upload
    modal run scripts/publish_hf.py --repo you/name          # upload to a new private repo
    modal run scripts/publish_hf.py --repo you/name --public # upload to a new public repo
    modal run scripts/publish_hf.py --check-token            # whose token the secret holds, and its role
    modal run scripts/publish_hf.py --repo you/name --card-only  # replace only the model card

Uploading needs a write token stored once with `scripts/wspx keys set hf`; it reaches the job as
the wspx-key-hf secret and is never printed. Add --detach to `modal run` to keep a long upload
going if this terminal closes.
"""

from __future__ import annotations

import time
from pathlib import Path

import modal

BASE = "/base/Wan-AI--Wan2.2-I2V-A14B-Diffusers"
UPSTREAM = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
UPSTREAM_REV = "596658fd9ca6b7b71d5057529bbf319ecbc61d74"
VAE = "vae/diffusion_pytorch_model.safetensors"
EXPORT = "/exports/s_3452cb3d/wan22-run5-scene-fe9dbfa/vae/patch.safetensors"
EXPORT_SHA = "6040cb2a3b6e69bb16cf39e7706815ff558c10ffd95517ed18994dc17c46e35e"
BUILT_SHA = "fbed15b3ca169174db5d1e136da0642e49cb8d9b9d763cf9e45ad2ec9b516e5d"  # what eval8 and real5 rendered
SIX = sorted([
    "encoder.conv_out.weight",
    "encoder.down_blocks.10.conv2.weight",
    "encoder.down_blocks.7.conv2.weight",
    "encoder.down_blocks.9.conv2.weight",
    "encoder.mid_block.resnets.0.conv2.weight",
    "encoder.mid_block.resnets.1.conv2.weight",
])
# Upstream files that are documentation, not the pipeline: the published repo has its own card.
UPSTREAM_DOCS = ("README.md", ".gitattributes", "assets/", "examples/")

app = modal.App("wspx-publish-hf")
base_volume = modal.Volume.from_name("wspx-models", environment_name="wspx-anime")
exports_volume = modal.Volume.from_name("wspx-exports", environment_name="wspx-anime")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install("safetensors", "huggingface_hub[hf_xet]>=0.35", "numpy")
)


def _sha256(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_blob_sha1(path: str) -> str:  # the oid the Hub gives a small (non-LFS) file
    import hashlib

    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _build_vae(out: Path) -> list[str]:
    """Base float32 VAE with only the six edited tensors from the export; returns the changed names."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if _sha256(EXPORT) != EXPORT_SHA:
        raise RuntimeError("the fe9dbfa export's SHA-256 is not the one evaluated")
    with safe_open(f"{BASE}/{VAE}", "pt") as b, safe_open(EXPORT, "pt") as e:
        if set(b.keys()) != set(e.keys()):
            raise RuntimeError("export and base VAE tensor names differ")
        tensors = {k: b.get_tensor(k) for k in b.keys()}  # noqa: SIM118 (safe_open is not a dict)
        rounded_only = [
            k for k in tensors if k not in SIX and torch.equal(e.get_tensor(k), tensors[k].bfloat16().to(tensors[k].dtype))
        ]
        if len(rounded_only) != len(tensors) - len(SIX):
            raise RuntimeError("export differs from bf16(base) beyond the six edited tensors")
        for k in SIX:
            tensors[k] = e.get_tensor(k).to(tensors[k].dtype).contiguous()
        changed = sorted(k for k in tensors if not torch.equal(tensors[k], b.get_tensor(k)))
    if changed != SIX:
        raise RuntimeError(f"built VAE changes {changed}, not the six encoder tensors")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata={"format": "pt"})
    if (got := _sha256(str(out))) != BUILT_SHA:
        raise RuntimeError(f"built VAE SHA-256 {got} is not the evaluated {BUILT_SHA}")
    return changed


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    volumes={"/base": base_volume.read_only(), "/exports": exports_volume.read_only()},
    secrets=[modal.Secret.from_name("wspx-key-hf", environment_name="wspx-anime")],
    timeout=10 * 3600,
)
def publish(repo: str | None, public: bool, extras: dict[str, bytes]) -> dict:
    import os
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import CommitOperationAdd, HfApi

    t0 = time.time()
    log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)  # noqa: E731

    built = Path("/tmp/publish") / VAE
    changed = _build_vae(built)
    log("built VAE: base float32 + six edited tensors, sha256", BUILT_SHA)

    # Every pipeline file must match upstream at the pinned revision: LFS files by SHA-256,
    # small files by git blob id. The base VAE is checked too, then replaced by the build.
    upstream = {
        f.path: f
        for f in HfApi(token=False).list_repo_tree(UPSTREAM, revision=UPSTREAM_REV, recursive=True, expand=True)
        if getattr(f, "size", None) is not None and not f.path.startswith(UPSTREAM_DOCS)
    }
    local = sorted(
        str(p.relative_to(BASE)) for p in Path(BASE).rglob("*") if p.is_file() and not str(p.relative_to(BASE)).startswith(".cache/")
    )
    if set(local) != set(upstream):
        raise RuntimeError(f"volume and upstream files differ: {sorted(set(local) ^ set(upstream))}")

    def check(rel: str) -> tuple[str, str]:
        f = upstream[rel]
        path = f"{BASE}/{rel}"
        if os.path.getsize(path) != f.size:
            return rel, "size differs"
        want, got = (f.lfs.sha256, _sha256(path)) if f.lfs else (f.blob_id, _git_blob_sha1(path))
        return rel, "ok" if got == want else f"hash {got[:12]} != upstream {want[:12]}"

    with ThreadPoolExecutor(8) as pool:
        bad = [(r, s) for r, s in pool.map(check, local) if s != "ok"]
    if bad:
        raise RuntimeError(f"files differ from upstream {UPSTREAM_REV[:7]}: {bad}")
    total = sum(upstream[r].size for r in local)
    log(f"all {len(local)} pipeline files match upstream {UPSTREAM_REV[:7]} ({total / 1e9:.1f} GB)")

    report = {
        "changed_vae_tensors": changed,
        "vae_sha256": BUILT_SHA,
        "files": len(local) + len(extras),
        "gb": round((total - upstream[VAE].size + built.stat().st_size) / 1e9, 2),
        "upstream_revision": UPSTREAM_REV,
        "check_s": round(time.time() - t0),
    }
    if not repo:
        report["dry_run"] = True
        return report

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("no Hugging Face token: run `scripts/wspx keys set hf` with a write token first")
    api = HfApi(token=token)
    api.create_repo(repo, private=not public, exist_ok=True)  # an empty repo from a failed try is reused
    if leftover := [f for f in api.list_repo_files(repo) if f != ".gitattributes"]:
        raise RuntimeError(f"{repo} already has files ({leftover[:5]}); choose a new name")
    if public and api.repo_info(repo).private:  # an empty private repo from a failed try
        api.update_repo_settings(repo, private=False)
    private = api.repo_info(repo).private
    log("repo", repo, "private" if private else "public")

    ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=f"{BASE}/{rel}") for rel in local if rel != VAE]
    ops.append(CommitOperationAdd(path_in_repo=VAE, path_or_fileobj=str(built)))
    ops += [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=data) for rel, data in sorted(extras.items())]
    t1 = time.time()
    info = api.create_commit(
        repo,
        operations=ops,
        commit_message="Wan2.2-I2V-A14B with the fe9dbfa VAE encoder edit",
        commit_description=f"Upstream {UPSTREAM}@{UPSTREAM_REV} with six VAE encoder tensors edited (fe9dbfa).",
        num_threads=8,
    )
    report["upload_s"] = round(time.time() - t1)
    log(f"committed {info.oid} in {report['upload_s']}s")

    # Read the repo back: same file set, and every weight's SHA-256 is upstream's or the build's.
    want = {rel: (upstream[rel].lfs.sha256 if upstream[rel].lfs else upstream[rel].blob_id) for rel in local}
    want[VAE] = BUILT_SHA
    got = {
        f.path: (f.lfs.sha256 if f.lfs else f.blob_id)
        for f in api.list_repo_tree(repo, revision=info.oid, recursive=True, expand=True)
        if getattr(f, "size", None) is not None
    }
    missing = sorted(set(want) - set(got))
    wrong = sorted(r for r in want if r in got and got[r] != want[r])
    extra = sorted(set(got) - set(want) - set(extras) - {".gitattributes"})
    report.update(
        repo=repo,
        url=f"https://huggingface.co/{repo}",
        private=private,
        commit=info.oid,
        verified=not (missing or wrong or extra),
        missing=missing,
        wrong=wrong,
        unexpected=extra,
    )
    log("verified" if report["verified"] else f"VERIFY FAILED missing={missing} wrong={wrong} unexpected={extra}")
    return report


@app.function(image=image, secrets=[modal.Secret.from_name("wspx-key-hf", environment_name="wspx-anime")], timeout=300)
def token_check() -> dict:
    """Whose token the wspx-key-hf secret holds and its access level; never the token itself."""
    import os

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return {"set": False}
    try:
        me = HfApi(token=token).whoami()
    except Exception as exc:
        return {"set": True, "valid": False, "error": type(exc).__name__}
    auth = me.get("auth", {}).get("accessToken", {})
    return {"set": True, "valid": True, "user": me.get("name"), "role": auth.get("role"), "token_name": auth.get("displayName")}


@app.function(image=image, secrets=[modal.Secret.from_name("wspx-key-hf", environment_name="wspx-anime")], timeout=600)
def update_card(repo: str, card: bytes) -> dict:
    """Replace only README.md (the model card) in an already-published repo."""
    import os

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    info = api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=repo, commit_message="Update model card")
    return {"repo": repo, "commit": info.oid}


@app.local_entrypoint()
def main(repo: str = "", public: bool = False, check_token: bool = False, card_only: bool = False):
    import json

    if check_token:
        print(json.dumps(token_check.remote(), indent=2), flush=True)
        return
    if card_only:
        if not repo:
            raise SystemExit("--card-only needs --repo")
        card = (Path(__file__).resolve().parent.parent / "hf" / "MODEL_CARD.md").read_text().replace("{{REPO}}", repo)
        print(json.dumps(update_card.remote(repo, card.encode()), indent=2), flush=True)
        return

    root = Path(__file__).resolve().parent.parent
    card = (root / "hf" / "MODEL_CARD.md").read_text()
    if repo:
        card = card.replace("{{REPO}}", repo)
    if "{{REPO}}" in card and repo:
        raise SystemExit("model card still has a {{REPO}} placeholder")
    assets = root / "hf" / "assets"
    extras = {
        "README.md": card.encode(),
        "LICENSE": (root / "LICENSE").read_bytes(),
        **{f"assets/{p.name}": p.read_bytes() for p in sorted(assets.iterdir()) if p.is_file()},
    }
    print("dry run" if not repo else f"publishing to {repo} ({'public' if public else 'private'})", flush=True)
    report = publish.remote(repo or None, public, extras)
    print(json.dumps(report, indent=2), flush=True)
