# benchmark

Ranks pretrained [Kumi](https://github.com/lpfgarcia/kumi) checkpoints on the leaderboards of [TabArena](https://tabarena.ai) and [BeyondArena](https://arxiv.org/abs/2606.30410).

Requires Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). `uv sync` installs Kumi and TabArena from GitHub, pinned to the commits in `pyproject.toml`.

```bash
uv sync
uv run run_arena.py checkpoints/kumi-small-stage3-sdm.pt --lite                      # TabArena-Lite (first split)
uv run run_arena.py checkpoints/kumi-small-stage3-sdm.pt                             # TabArena, every split
uv run run_arena.py checkpoints/kumi-small-stage3-sdm.pt --arena beyondarena --lite  # BeyondArena, first split
uv run run_arena.py checkpoints/kumi-small-stage3-sdm.pt --arena beyondarena         # BeyondArena (core2k)
```

The checkpoint is added as a custom model the way TabArena documents it: `kumi_model.py` wraps it as an AutoGluon `AbstractTorchModel`, and `run_arena.py` builds the default-config experiment with the arena's official bundle, fits it with the arena's validation protocol (bagging, then a refit) on its classification tasks, and ranks it (Elo) against the published results of every other method on those same tasks. Each arena's data and published results are downloaded on the first run and cached. Results go to `results/<arena>/<checkpoint>/`: `experiments/` holds the fits (a rerun reuses them), `leaderboard.csv` the leaderboard, `eval/` the figures.
