"""Rank a Kumi checkpoint on the leaderboard of TabArena or BeyondArena.

    uv run evaluate.py checkpoints/kumi-small-stage3-sdm.pt
    uv run evaluate.py checkpoints/kumi-small-stage3-sdm.pt --arena beyondarena
    uv run evaluate.py checkpoints/kumi-small-stage3-sdm.pt --lite

The checkpoint is fitted with the arena's official protocol on its classification
datasets with at most 10 classes, and ranked against the published results of
every other method on those datasets. Results go to results/<arena>/<checkpoint>/;
a rerun reuses the fits already there.
"""

import argparse
from pathlib import Path

from tabarena.contexts import BeyondArenaContext, TabArenaContext
from tabarena.legacy.benchmark.experiment import BeyondArenaExperimentBundle, TabArenaV0pt1ExperimentBundle
from tabarena.utils.config_utils import ConfigGenerator

from kumi_model import KumiModel

MAX_CLASSES = 10

# Context, experiment bundle and official subset of each arena.
ARENAS = {
    'tabarena': (TabArenaContext, TabArenaV0pt1ExperimentBundle, []),
    'beyondarena': (BeyondArenaContext, BeyondArenaExperimentBundle, ['core2k']),
}

def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', help='Kumi .pt checkpoint')
    parser.add_argument('--arena', default='tabarena', choices=ARENAS)
    parser.add_argument('--lite', action='store_true', help='only the first split of each dataset (fast, less precise)')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    output = Path('results') / args.arena / checkpoint.stem

    context_cls, bundle_cls, subset = ARENAS[args.arena]
    context = context_cls()

    tasks = context.task_metadata
    datasets = sorted(tasks.loc[tasks['is_classification'] & (tasks['n_classes'] <= MAX_CLASSES), 'dataset'])

    config = ConfigGenerator(model_cls=KumiModel, search_space={}, manual_configs=[{'checkpoint': str(checkpoint)}])
    experiments = bundle_cls(models=[(config, 0)]).build_experiments()

    context.build_and_run_jobs(
        experiments,
        expname=str(output / 'experiments'),
        subset=subset + (['lite'] if args.lite else []),
        build_kwargs={'dataset_names': datasets},
        new_result_prefix=f'[{checkpoint.stem}] ',
        debug_mode=True,
    )

    leaderboard = context.compare(output_dir=None, datasets=datasets)
    leaderboard = context.leaderboard_to_website_format(leaderboard=leaderboard)
    leaderboard.to_csv(output / 'leaderboard.csv', index=False)
    print(leaderboard.to_markdown(index=False))

    place = leaderboard['Model'].str.startswith(f'[{checkpoint.stem}]').to_numpy().argmax() + 1
    print(f'\n{checkpoint.stem}: {place} of {len(leaderboard)} on {args.arena} ({len(datasets)} datasets)')

if __name__ == "__main__":
    main()
