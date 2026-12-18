# Prompt control: the five photographs without the anime request

After freezing `fe9dbfa`, we rendered the five real photographs a second time on base Wan and the edit. The image, action, camera wording, seed and sampling settings stayed the same. Only two things changed: the anime wording came out of each prompt ([`inputs/natural/`](../../inputs/natural/)), and six style terms came out of the negative prompt ([`negative-prompt-neutral.txt`](../../negative-prompt-neutral.txt)). The jobs ran with `scripts/eval8_modal.py --suite real5-natural`.

| File | Contents |
|---|---|
| [`audit_controls.py`](audit_controls.py) | Repeats the article's measurements on the anime and style-open renders. Reads the original videos, which aren't in git |
| [`requests_with_checksums.json`](requests_with_checksums.json) | All 20 render requests (5 photos × 2 models × 2 prompt sets) with input, VAE and video hashes |
| [`clip_measures.csv`](clip_measures.csv) | Opening and late contrast, opening error against the photo and frame-to-frame change for every clip |
| [`contrast_summary.csv`](contrast_summary.csv), [`contrast_curves.csv`](contrast_curves.csv) | Local contrast of the edit relative to base Wan, by region, every fourth frame |
| [`brightness_check.csv`](brightness_check.csv) | The same contrast divided by region brightness |
| [`burano_tracks.csv`](burano_tracks.csv) | Patch tracking of the Burano camera |
| [`Fuji-contrast.svg`](Fuji-contrast.svg) | Mount Fuji contrast curves, with and without the anime request |

The positive and negative prompts changed together, so their separate effects are untested. No prompt explicitly asked for live action. One seed, unblinded review.
