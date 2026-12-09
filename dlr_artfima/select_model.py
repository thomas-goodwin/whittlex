import numpy as np

from dlr_artfima.forecasting import Forecast
from dlr_artfima.data import Data
from dlr_artfima.models import DLR_ARTFIMA
from dlr_artfima.likelihoods import Whittle
from dlr_artfima.adaptive_mcmc import AdaptiveOptimalScaling_MH

import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore")


class Select_Model:

    def __init__(self, data: Data):


        self.data = data

    @property
    def k(self):
        return len(self.data.xs)

    def select_BIC(self,
                   process: str,
                   max_p: int = 4, max_q: int=3,
                   P: int = 0, Q: int = 0, seasonal_lag: int = 0,
                   niter: int = 100, optim_kwargs: None | dict = None, **model_args):

        if process == "ARTFIMA":
            self.d_bool = True
            self.lambda_bool = True
        elif process == "ARFIMA":
            self.d_bool = True
            self.lambda_bool = False
        elif process == "ARMA":
            self.d_bool = False
            self.lambda_bool = False
        else:
            raise NameError("process must be: ARTFIMA, ARFIMA, or ARMA")

        if optim_kwargs is None:
            optim_kwargs={}

        self.n_models = max_p * max_q
        setattr(self, f"{process}_models", [])
        list_all_models = getattr(self, f"{process}_models")
        BICs = []
        print(*([f'{process:<14}'] + [f'{f"q={q}":<14}' for q in range(max_q)]))
        for p in range(max_p):
            print(f'{f"p={p}:":<15}', end="")
            for q in range(max_q):

                model = DLR_ARTFIMA(k=self.k, p=p, q=q,
                                      d_bool=self.d_bool, lambda_bool=self.lambda_bool,
                                      P=P, Q=Q,seasonal_lag=seasonal_lag,
                                      **model_args)


                whittle_model = Whittle(self.data, model)
                whittle_model.fit(x0 = np.zeros(model.n_params),
                                  basin_hopping = True,
                                  print_res = False, **optim_kwargs)


                setattr(model, "BIC", whittle_model.BIC)
                setattr(model, "res", whittle_model.res)
                BICs.append(model.BIC)
                list_all_models.append(model)

                print(f"{round(model.BIC,3):<15}", end="")
            print()


        BIC_rankings   = np.argsort(BICs)
        best_BIC_model = list_all_models[BIC_rankings[0]]

        setattr(self, f"{process}_BICs", BICs)
        setattr(self, f"{process}_BIC_rankings",   BIC_rankings)
        setattr(self, f"best_{process}_BIC_model", best_BIC_model)

        print(f"Best BIC model:  {best_BIC_model}")
        return best_BIC_model

    def select_DIC(self,
                   process: str,
                   max_p: int = 3,
                   max_q: int = 2,
                   P: int = 0,
                   Q: int = 0,
                   seasonal_lag: int = 0,
                   n_mcmc: int = 10000,
                   burn_in: int = 3000,
                   thin: int = 2,
                   sigma0: float = 1e-5,
                   optimize: bool = True,
                   optim_niter: int = 50,
                   **model_args):

        if process == "ARTFIMA":
            self.d_bool = True
            self.lambda_bool = True
        elif process == "ARFIMA":
            self.d_bool = True
            self.lambda_bool = False
        elif process == "ARMA":
            self.d_bool = False
            self.lambda_bool = False
        else:
            raise NameError("process must be: ARTFIMA, ARFIMA, or ARMA")


        self.n_models = max_p * max_q
        setattr(self, f"{process}_models", [])
        list_all_models = getattr(self, f"{process}_models")
        DICs = []
        for p in range(max_p):
            for q in range(max_q):

                print(f"p={p},q={q}")

                model = DLR_ARTFIMA(k=self.k, p=p, q=q,
                                      d_bool=self.d_bool, lambda_bool=self.lambda_bool,
                                      P=P, Q=Q,seasonal_lag=seasonal_lag,
                                      **model_args)

                whittle_model = Whittle(self.data, model)

                if optimize:
                    whittle_model.fit(x0=np.zeros(model.n_params), basin_hopping=True, niter=optim_niter)
                    x0 = whittle_model.res.x
                else:
                    x0 = None


                mcmc = AdaptiveOptimalScaling_MH(whittle_model.logpost, dim=model.n_params, x0 = x0, sigma0 = sigma0)
                draws = mcmc.run(n_mcmc, thin = thin, burn_in = burn_in, n_disp = 1000)
                whittle_model.compute_DIC(draws)

                setattr(model, "DIC", whittle_model.DIC)
                setattr(model, "MAP", draws.mean(axis=0))
                DICs.append(model.DIC)
                list_all_models.append(model)

                print(f"##### {model} DIC: {round(whittle_model.DIC,3)} #####")


        DIC_rankings   = np.argsort(DICs)
        best_DIC_model = list_all_models[DIC_rankings[0]]

        setattr(self, f"{process}_DICs", DICs)
        setattr(self, f"{process}_DIC_rankings",   DIC_rankings)
        setattr(self, f"best_{process}_DIC_model", best_DIC_model)

        print(f"Best DIC model:  {best_DIC_model}")
        return best_DIC_model

    def select_predict(self, hs:tuple=(1,2,3), convert2original:bool=False, plot_forecasts:bool=True, **original_data):

        if not hasattr(self, "all_models"):
            raise ValueError("Must fit models first using select_BIC method")

        n_h = len(hs)
        self.all_models_rmses = np.zeros((self.n_models,n_h))
        self.all_models_winkler = np.zeros((self.n_models,n_h))
        for i, model in enumerate(self.all_models):
            model_forecast = Forecast(model=model, convert2original=convert2original, **original_data)
            print(model)

            model_forecast.predict_hs(hs, plot_forecasts)
            self.all_models_rmses[i] = model_forecast.rmse_scores
            self.all_models_winkler[i] = model_forecast.winkler_scores


        self.all_models_rmses_sum = np.sum(self.all_models_rmses, axis=1)
        self.RMSE_rankings = np.argsort(self.all_models_rmses_sum)
        for i,number in enumerate(self.RMSE_rankings):
            print(f"#{i+1}: model {number}")

        setattr(self,"best_RMSE_model", self.all_models[self.RMSE_rankings[0]])
        print(f"Best RMSE model:  {self.best_RMSE_model}")


        self.all_models_winkler_sum = np.sum(self.all_models_winkler, axis=1)
        self.winkler_rankings = np.argsort(self.all_models_winkler_sum)
        for i,number in enumerate(self.winkler_rankings):
            print(f"#{i+1}: model {number}")


        setattr(self,"best_winkler_model", self.all_models[self.winkler_rankings[0]])
        print(f"Best winkler model:  {self.best_winkler_model}")


        fig,ax = plt.subplots(2,1, figsize=(15,7))
        ax[0].plot(hs, self.all_models_rmses.T, "o-")
        ax[0].set_title("RMSES", fontsize=16)
        ax[1].plot(hs, self.all_models_winkler.T, "o-")
        ax[1].set_title("Winkler score", fontsize=16)
        fig.legend(self.all_models)
        fig.tight_layout()
        plt.show()

        return
