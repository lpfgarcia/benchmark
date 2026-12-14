"""A Kumi checkpoint as an AutoGluon model, so that TabArena can fit and rank it.

Mirrors TabArena's Kumo Tabular wrapper (`tabarena.models.kumo_tabular`): same
preprocessing, bagging settings, context subsampling, float16 on CUDA and
out-of-memory fallback. Prediction is a single forward over context and query.
"""

from functools import cache

import numpy as np
import pandas as pd
import sdm
import torch
from autogluon.core.models import AbstractModel
from kumi import KumiTabular
from tabarena.models.kumo_tabular.model import context_subsample_index, stack_member_contexts, to_signed_integers

TARGET = '__target__'

@cache
def load_kumi(checkpoint, device):
    return KumiTabular(checkpoint, size='small', device=device)

class KumiModel(AbstractModel):

    ag_key = 'KUMI'
    ag_name = 'Kumi'
    seed_name = 'random_state'
    default_num_gpus = 1
    # As Kumo Tabular: the fold models and the refit, which predicts the test set, share one seed.
    _default_ag_args_ensemble_extra = {
        'fold_fitting_strategy': 'sequential_local',
        'refit_folds': True,
        'vary_seed_across_folds': False,
    }

    def _set_default_params(self):
        self._set_default_param_value('checkpoint', None)
        self._set_default_param_value('num_estimators', 8)
        self._set_default_param_value('max_context_size', 200_000)

    @classmethod
    def supported_problem_types(cls):
        return ['binary', 'multiclass']

    def _preprocess(self, X, **kwargs):
        return to_signed_integers(super()._preprocess(X, **kwargs))

    def _fit(self, X, y, num_gpus=0, **kwargs):
        X = self.preprocess(X)
        params = self._get_model_params()

        self._device = 'cuda' if num_gpus > 0 and torch.cuda.is_available() else 'cpu'
        self._stypes = sdm.infer_stypes(X)

        x = sdm.TableTensor.from_pandas(df=X, stypes=self._stypes)
        y = sdm.TableTensor.from_pandas(df=pd.DataFrame({TARGET: np.asarray(y)}), stypes={TARGET: 'categorical'})
        index = context_subsample_index(len(X), params['num_estimators'], params['max_context_size'], self.random_seed)
        self.model = (x, y, index)

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X, **kwargs)
        labels, values = self._predict(sdm.TableTensor.from_pandas(df=X, stypes=self._stypes))

        prob = np.zeros((len(X), self.num_classes), dtype=np.float32)
        prob[:, [int(label) for label in labels]] = values
        return self._convert_proba_to_unified_form(prob)

    def _predict(self, query):
        # A query row only attends to the context, so splitting the query changes nothing.
        try:
            return self._forward(query)
        except torch.OutOfMemoryError:
            if len(query) <= 512:
                raise
        torch.cuda.empty_cache()
        half = len(query) // 2
        labels, first = self._predict(query[:half])
        _, second = self._predict(query[half:])
        return labels, np.concatenate([first, second])

    def _forward(self, query):
        params = self._get_model_params()
        model = load_kumi(params['checkpoint'], self._device)
        device = torch.device(self._device)

        x, y, index = self.model
        num_estimators = params['num_estimators']
        if index is not None:  # One context subsample per estimator.
            x, y = stack_member_contexts(x, y, index)
            query = query.expand(num_estimators, *query.size())
            num_estimators = None

        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            out = model(
                x_context=x.to(device),
                y_context=y.to(device),
                x_query=query.to(device),
                num_estimators=num_estimators,
                generator=torch.Generator(device).manual_seed(self.random_seed),
            )
        return list(out.columns['numerical']), out.numerical.float().cpu().numpy()
