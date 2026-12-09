# Third-party code

The MIT license covers original DLR-ARTFIMA material. Third-party material is
subject to its own terms.

- `crps_empirical` in `dlr_artfima/utils.py` adapts code from Pyro, copyright
  (c) 2017–2019 Uber Technologies, Inc., under Apache-2.0. [Upstream source](https://docs.pyro.ai/en/stable/_modules/pyro/ops/stats.html#crps_empirical) · [License text](LICENSE-PYRO)
- `dlr_artfima/acf_ARTFIMA.py` credits the R package artfima and explicitly
  follows its approximation for negative fractional orders. Confirm the
  provenance of the Python implementation before publishing. [Upstream package metadata](https://github.com/cran/artfima/blob/master/DESCRIPTION) · [Upstream R code](https://github.com/cran/artfima/blob/master/R/artfimaTACVF.R)
- `dlr_artfima/adaptive_mcmc.py` credits the supplementary R implementation of
  Garthwaite, Fan and Sisson's adaptive optimal scaling method. Confirm the
  provenance of the Python implementation before publishing. [Supplementary R code](https://web.maths.unsw.edu.au/~yanan/RM.html)
