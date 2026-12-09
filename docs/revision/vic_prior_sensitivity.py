"""Fit the Victorian SARTFIMA model under three priors for d."""
import argparse
import csv
from pathlib import Path

import numpy as np
from numdifftools import Hessian
from scipy.optimize import minimize

from dlr_artfima import DLR_ARTFIMA, Data, Whittle
from dlr_artfima.adaptive_mcmc import AdaptiveOptimalScaling_MH

DATA_DIR = Path(__file__).resolve().parents[1] / "vic_elec"
INITIAL = np.array([0, .998, .288, 2.645, -.305, .011, .904, -9.669])


class SeasonalWhittle(Whittle):
    """Evaluate the existing spectrum using cached Fourier factors."""

    def __init__(self, data, model):
        super().__init__(data, model)
        self.z = np.exp(-2j * np.pi * self.idx_range / data.N)
        self.z2 = self.z**2
        self.z47 = self.z**47
        self.z48 = self.z**48
        self.z49 = self.z48 * self.z
        self.y_fft = data.y_fft[self.idx_range]
        self.x_fft = data.xs_fft[0][self.idx_range]

    def __call__(self, params):
        beta, phi, d, tempering, theta, variance = self.model.unpack(params)
        ar = 1 - phi[0] * self.z - phi[1] * self.z2
        ma = (1 + theta[0] * self.z + theta[1] * self.z2 + theta[46] * self.z47
              + theta[47] * self.z48 + theta[48] * self.z49)
        log_f = (
            np.log(variance[0] / (2 * np.pi))
            - 2 * d[0] * np.log(np.abs(1 - np.exp(-tempering[0]) * self.z))
            + 2 * np.log(np.abs(ma)) - 2 * np.log(np.abs(ar))
        )
        power = np.abs(self.y_fft - beta[0] * self.x_fft)**2
        return -np.sum(log_f + power * np.exp(-log_f)) - self.data.N * np.log(2 * np.pi)


def run(output, iterations, burn_in, chains):
    demand, temperature = [
        np.loadtxt(DATA_DIR / name, usecols=1)[:50200]
        for name in ("vic_demand_cleaned.txt", "vic_temp_cleaned.txt")
    ]
    data = Data(y=demand, xs=[temperature], lagged_predictors=True)
    model = DLR_ARTFIMA(k=1, p=2, q=1, d_bool=True, lambda_bool=True, P=0, Q=1, seasonal_lag=48)
    likelihood = SeasonalWhittle(data, model)
    reference = Whittle(data, model)
    for shift in (0, .0001, -.0002):
        np.testing.assert_allclose(likelihood(INITIAL + shift), reference(INITIAL + shift), rtol=1e-10)

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for sd in (.5, 1., 2.):
        def target(params):
            prior = likelihood.logprior(params)
            if not np.isfinite(prior):
                return -np.inf
            value = likelihood(params) + prior - .5 * (params[3] / sd)**2
            return value if np.isfinite(value) else -np.inf

        # Scale the optimizer coordinates to the local curvature near the starting fit.
        scale = np.array([.000025, .002, .015, .4, .01, .008, .014, .02])
        bounds = [(None, None)] * len(INITIAL)
        for index in (1, 2, 5, 6):
            bounds[index] = ((-.999999 - INITIAL[index]) / scale[index],
                             (.999999 - INITIAL[index]) / scale[index])
        result = minimize(
            lambda z: -target(INITIAL + scale * z), np.zeros(len(INITIAL)),
            bounds=bounds, method="L-BFGS-B", options={"ftol": 1e-13, "maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(result.message)
        mode = INITIAL + scale * result.x
        hessian = Hessian(lambda z: -target(mode + scale * z), step=.01)(np.zeros(len(mode)))
        eigenvalues, vectors = np.linalg.eigh(hessian)
        transform = scale[:, None] * (vectors / np.sqrt(eigenvalues.clip(.01)))
        print(f"d prior SD {sd}, T={data.N}, MAP={mode}, curvature={eigenvalues}", flush=True)
        runs = []
        for chain in range(chains):
            np.random.seed(12345 + chain)
            start = np.random.normal(size=len(mode))
            start *= .25
            sampler = AdaptiveOptimalScaling_MH(
                lambda z: target(mode + transform @ z), dim=len(mode), x0=start,
            )
            draws = sampler.run(iterations, burn_in=burn_in, n_disp=5000)
            runs.append(mode + draws @ transform.T)
        raw = np.stack(runs)
        np.save(output / f"vic_prior_sd_{sd:g}_chains.npy", raw)
        values = np.stack((raw[..., 3], np.exp(raw[..., 4]), raw[..., 0]), axis=-1)
        # Between-chain diagnostic on split chains.
        half = values.shape[1] // 2
        splits = np.concatenate((values[:, :half], values[:, -half:]), axis=0)
        within = splits.var(axis=1, ddof=1).mean(axis=0)
        between = half * splits.mean(axis=1).var(axis=0, ddof=1)
        rhat = np.sqrt(((half - 1) * within + between) / (half * within))
        for name, samples, r in zip(("d", "lambda", "beta"), values.transpose(2, 0, 1), rhat):
            lower, upper = np.quantile(samples, [.025, .975])
            rows.append((sd, name, samples.mean(), lower, upper, r))
        with (output / "vic_prior_sensitivity.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("prior_sd", "parameter", "mean", "lower_95", "upper_95", "split_rhat"))
            writer.writerows(rows)
    write_table(output, rows)


def write_table(output, rows):
    """Write a supplementary LaTeX table from the posterior summaries."""
    priors = {0.5: "0.5^2", 1.0: "1", 2.0: "2^2"}
    entries = {(sd, name): (mean, lower, upper)
               for sd, name, mean, lower, upper, _ in rows}
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"Prior for $d$ & $d$ & $\lambda$ & $10^4\beta$ \\",
        r"\hline",
    ]
    for sd, variance in priors.items():
        cells = [rf"$\mathcal{{N}}(0,{variance})$"]
        for name in ("d", "lambda", "beta"):
            scale = 1e4 if name == "beta" else 1
            values = (scale * value for value in entries[(sd, name)])
            cells.append("$" + r"{:.3f}\;[{:.3f}, {:.3f}]$".format(*values))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\caption{Posterior means and equal-tailed 95\% credible intervals for the Victorian "
        r"electricity model with SARTFIMA errors ($p=2$, $q=1$, $Q=1$, $s=48$) "
        r"under three priors for $d$.}",
        r"\label{tab:vic-prior-sensitivity}",
        r"\end{table}",
    ])
    (output / "vic_prior_sensitivity.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/revision"))
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--burn-in", type=int, default=3000)
    parser.add_argument("--chains", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.burn_in <= args.iterations - 4 or args.chains < 2:
        parser.error("require at least two chains and four post-burn-in iterations")
    run(args.output, args.iterations, args.burn_in, args.chains)
