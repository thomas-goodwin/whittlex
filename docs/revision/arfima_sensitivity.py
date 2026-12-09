"""Reconstruct the Section 4.2 ARFIMA experiment with common Gaussian draws.

Supply the original fixed regressor as a one-column text file when available.
With no file, the runner uses a seeded ARMA(1,1) regressor with coefficients
0.5 and 0.3. The Whittle MAP for beta holds the spectrum at its generating
value. These are explicit reconstruction settings for the archived figure.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import irfft, rfft
from scipy.signal import lfilter
from scipy.stats import expon

from dlr_artfima.acf_ARTFIMA import acf_ARTFIMA, f_ARTFIMA

PHI = np.array([1.466, -.525])
D_VALUES = (.2, .35, .493)
LENGTHS = (1001, 10001, 20001)
BETA = .1
BETA_PRIOR_VAR = 100.


def embedding_roots():
    """Find a positive circulant embedding for all three stationary models."""
    half = 2**15
    while half <= 2**20:
        roots = []
        for d in D_VALUES:
            acf = acf_ARTFIMA(PHI, d, 0., np.empty(0), 1., half)
            eigenvalues = rfft(np.r_[acf, acf[-2:0:-1]]).real
            if eigenvalues.min() < 0:
                break
            roots.append(np.sqrt(eigenvalues))
        if len(roots) == len(D_VALUES):
            return 2 * half, roots
        half *= 2
    raise RuntimeError("Could not find a positive circulant embedding")


def simulate(replicates, seed, regressor):
    size, roots = embedding_roots()
    rng = np.random.default_rng(seed)
    x_fft = [rfft(regressor[:n])[1:] / np.sqrt(2 * np.pi * n) for n in LENGTHS]
    spectra = [
        [f_ARTFIMA(np.arange(1, n//2 + 1), PHI, d, 0., np.empty(0), 1., n)[0]
         for n in LENGTHS]
        for d in D_VALUES
    ]
    ratios = np.empty((len(D_VALUES), len(LENGTHS), replicates, 3))
    for start in range(0, replicates, 32):
        stop = min(start + 32, replicates)
        # The same transformed Gaussian vector is used for every d.
        white = rfft(rng.standard_normal((stop-start, size)), axis=-1)
        for di, (root, spectral_grid) in enumerate(zip(roots, spectra)):
            errors = irfft(white * root, n=size, axis=-1)
            for ti, (n, x, f) in enumerate(zip(LENGTHS, x_fft, spectral_grid)):
                y = rfft(errors[:, :n], axis=-1)[:, 1:] / np.sqrt(2 * np.pi * n) + BETA * x
                precision = 2 * np.sum(np.abs(x)**2 / f) + 1 / BETA_PRIOR_VAR
                beta_map = 2 * np.real(y @ (x.conj() / f)) / precision
                residual = y[:, :3] - beta_map[:, None] * x[:3]
                ratios[di, ti, start:stop] = np.abs(residual)**2 / f[:3]
    return ratios


def plot(ratios, output):
    output.mkdir(parents=True, exist_ok=True)
    probabilities = np.linspace(.005, .995, 100)
    theoretical = expon.ppf(probabilities)
    empirical = np.quantile(ratios, probabilities, axis=2)
    ymax = max(theoretical[-1], empirical.max()) * 1.04
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False}):
        for di, d in enumerate(D_VALUES):
            fig, axes = plt.subplots(3, 1, figsize=(5.3, 8), sharex=True, sharey=True,
                                     layout="constrained")
            for ti, (n, ax) in enumerate(zip(LENGTHS, axes)):
                ax.plot([0, ymax], [0, ymax], color="black", linewidth=1)
                for k, points in enumerate(empirical[:, di, ti].T, 1):
                    ax.scatter(theoretical, points, s=10, label=rf"$\omega_{k}={2*np.pi*k/n:.4g}$")
                ax.set(title=f"T = {n:,}", xlim=(0, theoretical[-1]*1.04), ylim=(0, ymax))
                ax.legend(loc="upper left", frameon=False)
            fig.suptitle(f"ARFIMA, d = {d:g}")
            fig.supxlabel(r"Theoretical quantiles of $\chi^2_2/2$")
            fig.supylabel("Empirical quantiles")
            fig.savefig(output / f"arfima_qq_d_{d:g}.pdf")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regressor", type=Path)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output", type=Path, default=Path("results/revision/qq_reconstruction"))
    args = parser.parse_args()
    if args.replicates < 2:
        parser.error("at least two replications are required")
    if args.regressor:
        x = np.loadtxt(args.regressor, ndmin=1)
    else:
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
        x = lfilter([1., .3], [1., -.5], rng.standard_normal(max(LENGTHS) + 200))[200:]
    if x.ndim != 1 or len(x) < max(LENGTHS) or not np.isfinite(x).all():
        parser.error(f"require at least {max(LENGTHS)} finite one-column regressor observations")
    plot(simulate(args.replicates, args.seed, x), args.output)


if __name__ == "__main__":
    main()
