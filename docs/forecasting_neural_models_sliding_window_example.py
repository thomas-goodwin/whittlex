"""Train NHITS on simulated data with known covariates and verify forecasts.

Run from the project root:
    .venv/bin/python docs/forecasting_neural_models_sliding_window_example.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from neuralforecast.models import NHITS
from neuralforecast.losses.pytorch import DistributionLoss

from dlr_artfima.neural_forecasting import sliding_window_NeuralForecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accelerator', choices=['auto', 'cpu', 'mps', 'gpu'], default='auto')
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--train-size', type=int, default=200)
    parser.add_argument('--ntest', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path('results/simulated_neural_forecasts.csv'))
    args = parser.parse_args()
    if args.steps < 1 or args.train_size < 32 or args.ntest < 3:
        parser.error('Need steps >= 1, train-size >= 32, and ntest >= 3')

    rng = np.random.default_rng(23423525)
    n = args.train_size + args.ntest
    x = rng.normal(size=n)
    noise = rng.normal(scale=0.3, size=n)
    eta = np.zeros(n)
    for i in range(1, n):
        eta[i] = 0.6 * eta[i - 1] + noise[i]
    # The simulated target actually depends on the supplied covariate.
    df = pd.DataFrame({'unique_id': 1, 'ds': np.arange(n), 'x': x, 'y': 3 * x + eta})
    accelerator = args.accelerator
    if accelerator == 'auto':
        accelerator = 'gpu' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu'
        )
    print(f'Training real NHITS models on {accelerator}; known covariate: x', flush=True)
    hs = [1, 3]
    forecasts, _ = sliding_window_NeuralForecast(
        hs, NHITS, df, args.ntest,
        model_kwargs={
            'input_size': 24,
            'loss': DistributionLoss(distribution='Normal', return_params=True),
            'accelerator': accelerator, 'devices': 1,
            'enable_progress_bar': False, 'enable_model_summary': False,
            'logger': False, 'enable_checkpointing': False,
            'random_seed': 12345,
        },
        historical_exog_list=None, future_exog_list=['x'],
        n_epochs=args.steps, save_models=False,
    )
    expected = sum(args.ntest - h + 1 for h in hs)
    if len(forecasts) != expected:
        raise AssertionError(f'Expected {expected} forecast windows, got {len(forecasts)}')
    frames = []
    for i, forecast in enumerate(forecasts):
        required = ['NHITS-loc', 'NHITS-scale', 'y_test_true']
        if not np.isfinite(forecast[required].to_numpy()).all():
            raise AssertionError('Forecasts contain missing or non-finite values')
        if not (forecast['NHITS-scale'] > 0).all():
            raise AssertionError('Forecast scales must be positive')
        np.testing.assert_allclose(forecast.y_test_true, df.set_index('ds').loc[forecast.ds, 'y'])
        frames.append(forecast.assign(window=i, horizon=len(forecast)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(args.output, index=False)
    print(f'PASS: {expected} fitted windows; horizons {hs}; finite forecasts, positive scales, aligned truth.')
    print(f'Saved forecasts: {args.output.resolve()}')


if __name__ == '__main__':
    main()
