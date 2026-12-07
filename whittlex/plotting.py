import numpy as np
from math import prod
from statsmodels.graphics.tsaplots import plot_acf
from typing import Union, List, Optional, Tuple
import seaborn as sns
from matplotlib import gridspec
from matplotlib.dates import YearLocator
import matplotlib.pyplot as plt


def plot_time_series_and_acf(series: list, times: None|np.ndarray=None, labels: None|list=None, nlags:int=200, figsize:tuple=(15,7)):
    # TODO: names of series variables=labels
    nplots = len(series)
    Ns =[len(x) for x in series]
    
    if labels is None:
        labels=[f"time series #{i+1}" for i in range(nplots)]
    if times is None:
        times = np.arange(max(Ns))
    
    gs = gridspec.GridSpec(nplots, 3)
    fig = plt.figure(figsize=figsize) # dpi=200
    
    for i in range(nplots):

        ax1 = plt.subplot(gs[i, :2]) # row i, col 0:1
        ax1.plot(times[:Ns[i]], series[i], c="#ff7f0e")
        ax1.xaxis.set_major_locator(YearLocator())
        ax1.spines[["right", "top"]].set_visible(False)
        
        # if i==0:
            # ax1.set_title(labels[i], fontsize=20)
        # else:
        ax1.set_title(labels[i], fontsize=20)

    
        ax2 = plt.subplot(gs[i, -1]) # row 0, col 1
        plot_acf(series[i], lags=nlags, bartlett_confint=True, use_vlines=False, ax=ax2)
        ax2.plot(np.zeros(nlags+1), c="k", linewidth=1.)
        ax2.set_title("")
        ax2.tick_params(axis="both", which="major", labelsize=13)
        ax2.spines[["right", "top"]].set_visible(False)
        
    axes = fig.get_axes()
    [ax.tick_params(axis="both", which="major", labelsize=14) for ax in axes[::2]]
    axes[1].set_title("Autocorrelation", fontsize=18)
    axes[-2].set_xlabel("time", fontsize=18)
    axes[-1].set_xlabel("lag", fontsize=18)
    fig.tight_layout()
    plt.show()
    return fig


def plot_forecasts(y: np.ndarray,
                   y_test: np.ndarray,
                   forecasts_mean: np.ndarray,
                   forecasts_lower_bound: Optional[List[np.ndarray]] = None,
                   forecasts_upper_bound: Optional[List[np.ndarray]] = None,
                   nback: int = 20,
                   dates: Optional[np.ndarray] = None,
                   title: str = "forecasts",
                   figsize=(15,7)
                   ):
    """
    Plot forecasts of series and optional its forecast intervals.
    
    nback is the index number to start back

    lower_bound and upper_bound are lists (or arrays) in shape: (# of levels, ntest).                                                  
    """
    
    assert len(y_test) == len(forecasts_mean)
    
    T = len(y)
    ntest = len(y_test)
    
    # full data
    y_full = np.r_[y, y_test]
    
    if dates is None:
        dates = np.arange(1, T + ntest + 1)
    
    
    fig, ax = plt.subplots(1,1, figsize=figsize)
    ax.set_title(title, fontsize=20)
    
    # plot data
    ax.plot(dates[-(ntest + nback):], y_full[-(ntest + nback):],  c="C0", linewidth = 4, label = "y")
    # plot forecast mean
    ax.plot(dates[T:T + ntest], forecasts_mean, "-", c="C1", linewidth = 4, label = "forecast")
    
    # plot forecast intervals
    if forecasts_lower_bound is not None:
        for i, (lower, upper) in enumerate(zip(forecasts_lower_bound, forecasts_upper_bound)):
            # plot forecast intervals
            ax.fill_between(dates[T:T + ntest], lower, upper, color="C1", alpha = 0.4) # , alpha=0.4 / (2 ** i))
            
    fig.legend(fontsize=16)
    fig.tight_layout()
    plt.show()
    return ax

def _plot_forecast(truth: np.ndarray, mean: np.ndarray, variances: np.ndarray):
    
    std = np.sqrt(variances)
    lower_bound = mean - 1.96 * std
    upper_bound = mean + 1.96 * std
    
    plt.figure(figsize=(15,7))
    plt.plot(truth, c="blue")
    plt.plot(mean, c="orange")
    plt.fill_between(np.arange(len(truth)), lower_bound, upper_bound, color="orange", alpha=0.3)
    plt.show()
    return


def plot_forecasts_from_samples(forecasts: List, 
                   quantiles = [0.25, 0.75], 
                   truths: Optional[np.ndarray] = None,
                   title: Optional[str] = None,
                   labels: Optional[List] = None,
                   figsize: Tuple[int] = (10,7)):
    """
    Plot forecasting intervals.
    forecasts is a list of n tensors, each with size (T, dim).
    """
    qs = np.quantile(forecasts, quantiles, axis=0)

    n_qs, T = forecasts.shape
    times = np.arange(T)

    plt.figure(figsize = figsize)
    plt.plot(times, forecasts.mean(axis=0), alpha=0.6, color="orange")
    plt.fill_between(times, qs[0, :], qs[1, :], alpha = 0.3, color = "orange")
    
    if truths is not None:
        plt.plot(truths[:T], color="blue", zorder = 1)


    if title is not None:
        plt.title(title, fontsize=24)

    # if labels is not None:
    #     fig.legend(labels, fontsize=24)

    # fig.tight_layout()
    plt.show()

def plot_marginals(list_draws: List[np.ndarray],
                               truths:Union[np.ndarray, None]=None,
                               title:Union[str, None]=None,
                               axis_labels:Union[List, None]=None,
                               density_labels:Union[List, None]=None,
                               shape:Union[tuple, None]=None,
                               figsize:tuple=(15,7), 
                               cmap:Union[str, None]=None, **plotargs):
    
    """draws: list of arrays of samples to plot"""
    # TODO: fix single 1-d case, make some tests!
    dims   = [draws.shape[1] if draws.ndim>1 else 1 for draws in list_draws]
    nplots = max(dims)
    if nplots==1:
        nplots = sum(dims)
    
    ndistributions = len(list_draws)
    # color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    
    if axis_labels is None:
        axis_labels = list(range(nplots))
    
    if shape is None:
        shape = (1,nplots)
    else:
        assert prod(shape) >= nplots , "shape not >= dim(theta)"
    
    if cmap is None:
        cmap = "viridis"
    cm = plt.get_cmap(cmap)
    
    fig,ax_list = plt.subplots(*shape, figsize=figsize)
    for i, ax in enumerate(ax_list.flatten()):
        
        if i>=nplots:
            fig.delaxes(ax_list.flatten()[i])
            continue
        
        if truths is not None:
            ax.axvline(truths[i], c="k", linewidth=3., linestyle = "--",zorder=3, label="True value")
        
        if max(dims)==1:   # for 1-d case
            sns.kdeplot(list_draws[i], fill=False, ax=ax, legend=False, label="density", linewidth=5., color=cm(1/ndistributions), **plotargs)            
        else:
            for j in range(ndistributions):
                if i>dims[j]-1:
                    continue
                sns.kdeplot(list_draws[j][:,i], fill=False, ax=ax, legend=False, linewidth=3., color=cm(j/ndistributions), **plotargs)
                    
        
        ax.set_xlabel(axis_labels[i], fontsize=24)
        ax.tick_params(axis="x", labelsize=18)
            
        ax.set_yticks([])
        ax.set_ylabel("")             # .axes.get_yaxis().set_visible(False)
        ax.spines[["top", "left", "right"]].set_visible(False)
    
    if title is None:
        title = "Marginal densities"
    fig.suptitle(title, fontsize=26, y=1.10)
    
    if density_labels is None:
        if max(dims)==1:
            legend_labels = ["density"]
        else:
            legend_labels = [f"density #{i}" for i in range(ndistributions)]
    else:
        legend_labels = density_labels.copy()
    if truths is not None:
        legend_labels.insert(0, "True value")
    
    # ax_list[1].set_xlim([-1,1])     # bounds
    # if max(dims)==1:
        # print(ax.get_legend_handles_labels())
        # fig.legend(*ax.get_legend_handles_labels(), fontsize=20)
    fig.legend(legend_labels, fontsize=20, bbox_to_anchor=(1.10,1.12))
    fig.tight_layout()
    plt.show()
    return


# def plot_prediction_rmse(model: Union[models.DLR_ARTFIMA, models.ARIMAx, models.ARTFIMA], msteps: list = [1,2,5,10,20,30,40,50]):
#     if not hasattr(model, "post_draws"):
#         raise ValueError("Must fit and estimate model first")
        
#     forecast_model = Forecasting(model=model, post_draws = model.post_draws)
    
#     rmse_means = [forecast_model.predict(m)[-1] for m in msteps]
    
#     plt.figure(figsize=(15,7))
#     plt.plot(msteps, rmse_means, linewidth=3)
#     plt.ylabel("RMSE", fontsize=20)
#     plt.xlabel("Forecast horizon", fontsize=20)
#     plt.show()
    
#     return rmse_means

if __name__ == "__main__":
    
    data = [np.random.randn(1000) for _ in range(3)]
    labels = ["a","b","c"]
    time = None
    
    plot_time_series_and_acf(data, labels=labels)

