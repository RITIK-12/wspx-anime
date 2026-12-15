"""Download every render of a wspx-anime session into renders/, safe to run at any time.

    python scripts/pull_renders.py                 # this project's current session, once
    python scripts/pull_renders.py --watch 120     # keep pulling new renders every 2 minutes
    python scripts/pull_renders.py --session s_x   # another session

Run it with a Python that has wspx installed (the sibling wspx checkout's .venv works). Each render
lands in renders/<session>/<NN>-<label>-<tree>/ as video.mp4, sheet.png (contact sheet) and
meta.json (prompt, preset, seed, weights label, motion/frozen/flicker). Files already there are
skipped, so repeated runs only fetch what is new. Renders stay in the wspx store on Modal too;
this is a local copy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

# the wspx-anime deployment's CLI config, as scripts/wspx uses it
os.environ.setdefault(
    "XDG_CONFIG_HOME",
    os.environ.get("WSPX_ANIME_CONFIG") or str(Path.home() / ".config" / "wspx-anime"),
)

from wspx.cli import config as cli_config  # noqa: E402
from wspx.cli.client import Control  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:40] or "render"


def pull(control: Control, sid: str, out: Path) -> int:
    groups = control._req("GET", f"/api/sessions/{sid}/renders")["groups"]
    renders = [(g, r) for g in groups for r in g["renders"]]
    renders.sort(key=lambda gr: gr[1].get("when") or 0)
    fetched = 0
    for n, (group, r) in enumerate(renders, 1):
        label = "+".join(r.get("labels") or []) or r["tree"][:8]
        folder = out / sid / f"{n:02d}-{slug(label)}-{r['tree'][:8]}"
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "labels": r.get("labels"),
            "tree": r["tree"],
            "base": r.get("base"),
            "staged": r.get("staged"),
            "when": r.get("when"),
            "prompt": group["prompt"],
            "negative": group.get("negative"),
            "preset": group["preset"],
            "seed": group["seed"],
            "settings": group.get("settings"),
            "inputs": group.get("inputs"),
            "frames": r.get("frames"),
            "size": r.get("size"),
            "fps": r.get("fps"),
            "finite": r.get("finite"),
            "stats": r.get("stats"),
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        for name, oid in (("video.mp4", r.get("video")), ("sheet.png", r.get("sheet")),
                          ("image.png", r.get("image"))):
            target = folder / name
            if not oid or target.exists():
                continue
            resp = control.client.get(f"/api/sessions/{sid}/renders/{oid}")
            resp.raise_for_status()
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(resp.content)
            tmp.rename(target)
            fetched += 1
            print(f"  {target.relative_to(ROOT)} ({len(resp.content) / 2**20:.1f} MB)")
    return fetched


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", help="default: this project's current session")
    ap.add_argument("--out", type=Path, default=ROOT / "renders")
    ap.add_argument("--watch", type=float, default=0, help="seconds between pulls (0: once)")
    a = ap.parse_args()
    cfg = cli_config.require(cli_config.load())
    sid = a.session or cfg.current(str(ROOT))
    if not sid:
        raise SystemExit("no session for this project yet: start one with `wspx new`")
    control = Control(cfg.url, cfg.token)
    while True:
        got = pull(control, sid, a.out)
        print(f"{sid}: {got} new file(s) in {a.out}")
        if not a.watch:
            return
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
