# benchmark

Ranks pretrained [Kumi](https://github.com/lpfgarcia/kumi) checkpoints on the leaderboards of [TabArena](https://tabarena.ai) and [BeyondArena](https://arxiv.org/abs/2606.30410).

Requires Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). `uv sync` installs Kumi and TabArena from GitHub, pinned to the commits in `pyproject.toml`.

```bash
uv sync
uv run evaluate.py checkpoints/kumi-small-stage3-sdm.pt                       # TabArena
uv run evaluate.py checkpoints/kumi-small-stage3-sdm.pt --arena beyondarena   # BeyondArena (core2k)
uv run evaluate.py checkpoints/kumi-small-stage3-sdm.pt --lite                # first split only, fast
```

The checkpoint is fitted with each arena's official protocol (8-fold bagging, then a refit) on its classification datasets with at most 10 classes. It is then ranked (Elo) against the published results of every other method on those same datasets. Each arena's data and published results are downloaded on the first run and cached; everything after that runs locally. Results go to `results/<arena>/<checkpoint>/`, and a rerun reuses the fits already there.
