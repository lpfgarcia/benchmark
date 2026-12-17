"""Fit a Kumi checkpoint with an arena's official protocol and rank it against the arena's published results.

The flow is TabArena's custom-model quickstart (``examples/benchmarking/run_quickstart_tabarena_model.py``):
an experiment bundle builds the default-config bagged experiment, the arena context runs it on the
classification tasks and registers the results, and ``compare`` scores them (Elo, rank, win rate) against
every published method on the same tasks.

    uv run run_arena.py checkpoints/kumi-small-stage3-sdm.pt --lite                     # TabArena-Lite
    uv run run_arena.py checkpoints/kumi-small-stage3-sdm.pt                            # TabArena, every split
    uv run run_arena.py checkpoints/kumi-small-stage3-sdm.pt --arena beyondarena --lite # BeyondArena, split 0
    uv run run_arena.py checkpoints/kumi-small-stage3-sdm.pt --arena beyondarena        # BeyondArena core2k

Results go to ``results/<arena>/<checkpoint>/``: ``experiments/`` is the resumable fit cache (a rerun
fits only the splits missing there), ``leaderboard.csv`` the full leaderboard, ``eval/`` its figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tabarena.contexts import BeyondArenaContext, TabArenaContext
from tabarena.legacy.benchmark.experiment.bundle import BeyondArenaExperimentBundle, TabArenaV0pt1ExperimentBundle

from kumi_model import KumiModel, config_generator

#: Each arena's context, official experiment bundle and task subsets. Kumi classifies only, so every
#: subset keeps the binary and multiclass tasks; ``full`` is the arena's default protocol (every
#: TabArena split, BeyondArena's core2k splits) and ``lite`` the first split of every dataset.
ARENAS = {
    'tabarena': (TabArenaContext, TabArenaV0pt1ExperimentBundle, ['classification']),
    'beyondarena': (BeyondArenaContext, BeyondArenaExperimentBundle, ['classification', 'core2k']),
}
LITE = ['classification', 'lite']
COLUMNS = ['method', 'elo', 'rank', 'winrate', 'improvability']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--arena', choices=sorted(ARENAS), default='tabarena')
    parser.add_argument('--lite', action='store_true', help='first split of every dataset only')
    parser.add_argument('--time-limit', type=int, help="seconds per fit; default: the arena's (1 h TabArena, 4 h BeyondArena)")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'no checkpoint at {args.checkpoint}')

    output = Path('results') / args.arena / args.checkpoint.stem

    context_cls, bundle_cls, full = ARENAS[args.arena]
    context = context_cls()
    experiments = bundle_cls(models=[(config_generator(args.checkpoint), 0)]).build_experiments(time_limit=args.time_limit)
    context.build_and_run_jobs(
        experiments,
        expname=output / 'experiments',
        subset=LITE if args.lite else full,
    )

    # Scored only on the tasks this run fitted, against every published method on them.
    leaderboard = context.compare(output_dir=output / 'eval', only_valid_tasks=True, figure_file_type='png')
    leaderboard.to_csv(output / 'leaderboard.csv', index=False)

    leaderboard = leaderboard[COLUMNS].reset_index(drop=True)
    print(leaderboard.head(20).to_string())
    print(leaderboard[leaderboard['method'].str.startswith(KumiModel.ag_key)].to_string())
    print(f'\nLeaderboard: {output / "leaderboard.csv"}')


if __name__ == '__main__':
    main()
