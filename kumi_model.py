"""A Kumi checkpoint as an AutoGluon model, so that TabArena and BeyondArena can fit and rank it.

Follows TabArena's contract for foundation models (``.claude/skills/add-model`` in the TabArena repo) and
mirrors its Kumo Tabular wrapper (``tabarena.models.kumo_tabular``), whose architecture Kumi shares:
same preprocessing, context subsampling, float16 autocast on CUDA and out-of-memory fallback.

Kumi is an in-context learner: ``_fit`` only stores the context rows, and ``_predict_proba`` runs one
stateless forward over context and query. The network is built once per process and checkpoint and
shared by the bagged fold models and the refit (``shared_weights``), so it is never pickled.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from autogluon.core.constants import BINARY, MULTICLASS
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel
from tabarena.models.kumo_tabular.model import context_subsample_index, stack_member_contexts, to_signed_integers
from tabarena.utils.config_utils import ConfigGenerator

_TARGET = '__target__'
#: Smallest query pass the out-of-memory fallback splits down to.
_MIN_QUERY_PASS_ROWS = 512


def load_network(checkpoint: str, size: str, device: str):
    """Build Kumi from ``checkpoint`` on ``device``: the loader ``shared_weights`` memoizes per process."""
    from kumi import KumiTabular

    return KumiTabular(checkpoint, size=size, device=device)


class _Fitted:
    """What a fit keeps: the shared network (dropped on pickle, put back on load) and the context rows."""

    def __init__(self, network, context):
        self.network = network
        self.context = context


class KumiModel(AbstractTorchModel):
    """Kumi: Kumo Tabular's encoder with an attention-retrieval classification head (at most 64 classes)."""

    ag_key = 'KUMI'
    ag_name = 'Kumi'
    ag_priority = 65
    seed_name = 'random_state'
    _supported_problem_types: ClassVar[list[str]] = [BINARY, MULTICLASS]
    default_num_gpus = 1
    minimum_num_gpus = 1
    default_resources_physical_cores_only = True
    gpu_strongly_recommended = True
    # As Kumo Tabular: bag for the out-of-fold predictions, then one refit model predicts the test set.
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        'fold_fitting_strategy': 'sequential_local',
        'refit_folds': True,
        'vary_seed_across_folds': False,
    }
    shared_weights: ClassVar[SharedWeights] = SharedWeights(loader='kumi_model:load_network', key=('checkpoint', 'size'))
    cheap_hyperparameters: ClassVar[dict] = {'num_estimators': 1}

    def _set_default_params(self):
        self._set_default_param_value('checkpoint', None)
        self._set_default_param_value('size', 'small')
        self._set_default_param_value('num_estimators', 8)
        self._set_default_param_value('max_context_size', 200_000)

    def _preprocess(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        return to_signed_integers(super()._preprocess(X, **kwargs))

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus: int = 1, num_gpus: int = 0, **kwargs):
        """Store the context rows. No training loop, so ``X_val`` / ``y_val`` and ``time_limit`` are unused."""
        import sdm

        params = self._get_model_params()
        if params['checkpoint'] is None:
            raise ValueError("KumiModel needs the 'checkpoint' hyperparameter")
        network = load_network(
            checkpoint=str(params['checkpoint']),
            size=params['size'],
            device=self._resolve_fit_device(num_gpus),
        )

        X = self.preprocess(X, y=y)
        self._stypes = sdm.infer_stypes(X)
        x_context = sdm.TableTensor.from_pandas(df=X, stypes=self._stypes)
        y_context = sdm.TableTensor.from_pandas(df=y.rename(_TARGET).to_frame(), stypes={_TARGET: 'categorical'})
        index = context_subsample_index(len(X), params['num_estimators'], params['max_context_size'], self.random_seed)
        self._num_cpus = num_cpus
        self.model = _Fitted(network, (x_context, y_context, index))

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        import sdm
        import torch

        device = torch.device(self.get_device())
        X = self.preprocess(X, **kwargs)
        query = sdm.TableTensor.from_pandas(df=X, stypes=self._stypes)
        labels, values = self._predict_values(query, device)

        prob = np.zeros((len(X), self.num_classes), dtype=np.float32)
        prob[:, [int(label) for label in labels]] = values
        return self._convert_proba_to_unified_form(prob)

    def _predict_values(self, query, device) -> tuple[list, np.ndarray]:
        """Each query row attends to the context only, so on CUDA out-of-memory the query is halved."""
        import torch

        try:
            return self._forward(query, device)
        except torch.OutOfMemoryError:
            if len(query) <= _MIN_QUERY_PASS_ROWS:
                raise
        # Outside the except block, so the failed pass's tensors are released before the retry.
        torch.cuda.empty_cache()
        half = len(query) // 2
        labels, first = self._predict_values(query[:half], device)
        _, second = self._predict_values(query[half:], device)
        return labels, np.concatenate([first, second])

    def _forward(self, query, device) -> tuple[list, np.ndarray]:
        import sdm
        import torch

        params = self._get_model_params()
        x, y, index = self.model.context
        num_estimators = params['num_estimators']
        if index is not None:  # One context subsample per estimator, along a leading axis.
            x, y = stack_member_contexts(x, y, index)
            query = query.expand(num_estimators, *query.size())
            num_estimators = None

        generator = torch.Generator(device).manual_seed(self.random_seed) if isinstance(self.random_seed, int) else None
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(self._num_cpus)
            with (
                torch.inference_mode(),
                torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'),
            ):
                out = self.model.network(
                    x_context=x.to(device),
                    y_context=y.to(device),
                    x_query=query.to(device),
                    num_estimators=num_estimators,
                    generator=generator,
                )
        finally:
            torch.set_num_threads(previous_threads)
        return list(out.columns[sdm.Stype.numerical]), out.numerical.float().cpu().numpy()

    def get_device(self) -> str:
        param = next(self.model.network.parameters(), None)
        return str(param.device) if param is not None else 'cpu'

    def _set_device(self, device: str):
        self.model.network.to(device)

    def set_device(self, device: str):
        # The shared-weights device walker would also move the context rows onto the GPU.
        context = self.model.context
        self.model.context = None
        try:
            super().set_device(device)
        finally:
            self.model.context = context

    def _more_tags(self) -> dict:
        return {'can_refit_full': True}


def config_generator(checkpoint: str | Path) -> ConfigGenerator:
    """The default-only config of ``checkpoint``: a foundation model is benchmarked without tuning."""
    return ConfigGenerator(
        model_cls=KumiModel,
        search_space={},
        manual_configs=[{'checkpoint': str(Path(checkpoint).resolve())}],
    )
