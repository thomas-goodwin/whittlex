import numpy as np

from whittlex import utils
from whittlex import models
from whittlex.forecasting import Forecast
from whittlex.data import Data
from whittlex.models import DLR_ARTFIMA
from whittlex.likelihoods import Whittle
from whittlex.adaptive_mcmc import AdaptiveOptimalScaling_MH

import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore")


class Select_Model:

    def __init__(self, data: Data):

        # self.model_name = model_name
        # if self.model_name not in {"DLR", "ARIMAx", "ARTFIMA", "ARMA"}:
        #     raise NameError("process must be: DLR, ARIMAx, ARTFIMA, ARMA")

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
        list_all_models = getattr(self, f"{process}_models")    # save attribute as soon as its computed
        BICs = []
        print(*([f'{process:<14}'] + [f'{f"q={q}":<14}' for q in range(max_q)]))
        for p in range(max_p):
            print(f'{f"p={p}:":<15}', end="")
            for q in range(max_q):

                # print(p,q)
                model = DLR_ARTFIMA(k=self.k, p=p, q=q,                    # only one type of model class for now
                                      d_bool=self.d_bool, lambda_bool=self.lambda_bool,
                                      P=P, Q=Q,seasonal_lag=seasonal_lag,
                                      **model_args)


                whittle_model = Whittle(self.data, model)  # TODO: add gauss likelihood?
                whittle_model.fit(x0 = np.zeros(model.n_params),
                                  basin_hopping = True,
                                  print_res = False, **optim_kwargs)   # use niter = int for basin_hopping


                setattr(model, "BIC", whittle_model.BIC)
                setattr(model, "res", whittle_model.res)
                BICs.append(model.BIC)
                list_all_models.append(model)

                print(f"{round(model.BIC,3):<15}", end="")
            print()


        # TODO: bit messy, make separate method or dict?
        BIC_rankings   = np.argsort(BICs)      # descending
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
        list_all_models = getattr(self, f"{process}_models")    # save attribute as soon as its computed
        DICs = []
        for p in range(max_p):
            for q in range(max_q):

                print(f"p={p},q={q}")

                # construct time series model
                model = DLR_ARTFIMA(k=self.k, p=p, q=q,                    # only one type of model class for now
                                      d_bool=self.d_bool, lambda_bool=self.lambda_bool,
                                      P=P, Q=Q,seasonal_lag=seasonal_lag,
                                      **model_args)

                # prepare Whittle likelihood
                whittle_model = Whittle(self.data, model)  # TODO: add gauss likelihood?

                # optional: find the (local) MAP via Basin-hopping
                if optimize:
                    whittle_model.fit(x0=np.zeros(model.n_params), basin_hopping=True, niter=optim_niter)
                    x0 = whittle_model.res.x
                else:
                    x0 = None


                # sample posterior
                mcmc = AdaptiveOptimalScaling_MH(whittle_model.logpost, dim=model.n_params, x0 = x0, sigma0 = sigma0)
                draws = mcmc.run(n_mcmc, thin = thin, burn_in = burn_in, n_disp = 1000)
                whittle_model.compute_DIC(draws)

                # append results
                setattr(model, "DIC", whittle_model.DIC)
                setattr(model, "MAP", draws.mean(axis=0))
                DICs.append(model.DIC)
                list_all_models.append(model)

                print(f"##### {model} DIC: {round(whittle_model.DIC,3)} #####")
            # print()


        # TODO: bit messy, make separate method or dict?
        DIC_rankings   = np.argsort(DICs)      # descending
        best_DIC_model = list_all_models[DIC_rankings[0]]

        setattr(self, f"{process}_DICs", DICs)
        setattr(self, f"{process}_DIC_rankings",   DIC_rankings)
        setattr(self, f"best_{process}_DIC_model", best_DIC_model)

        print(f"Best DIC model:  {best_DIC_model}")
        return best_DIC_model

    def select_predict(self, hs:tuple=(1,2,3), convert2original:bool=False, plot_forecasts:bool=True, **original_data):
        # TODO: doesnt work, old version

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

        return # self.best_RMSE_model


    # def select_prediction(self, niter: int, M: int):

    #     if not hasattr(self, "all_models"):
    #         raise ValueError("Must fit models fit using select_BIC method")


    #     for model in self.all_models:
    #         model.post_draws, model.post_draws_acceptance = he.RW_MH(niter, model.res.x, model.propcov, model.whittle_logpost, idx_range=model.idx_range)

    #         model.forecast = Forecasting(self.model_name, model, model.post_draws)
    #         predictions_mean, predictions  = model.forecast.predict(M)

    #         setattr(model,"rmse_m_predict", ff.rmse(model.y_test, predictions_mean))
    #         print(model.rmse_m_predict)


    #     idx = min(range(len(self.all_models)), key=lambda k: self.all_models[k].rmse_m_predict)
    #     setattr(self,"best_RMSE_model", self.all_models[idx])
    #     print("Best RMSE model:  {self.best_RMSE_model}")
    #     return self.best_RMSE_model




def main():


    row1 = [0,1,2,3]
    for val in row1:    # first row
        print(f'{val:^12}', end='')
    print()
    dota_teams = ["Liquid", "Virtus.pro", "PSG.LGD", "Team Secret"]
    data = [[1, 2, 1, 'x'],
    ['x', 1, 1, 'x'],
    [1, 'x', 0, 1],
    [2, 0, 2, 1]]

    for label, row in zip(dota_teams,data):
        print(label,row)
    print()


    # print(f'{"initializing RWMH":^50}')
    dota_teams = ["Liquid", "Virtus.pro", "PSG.LGD", "Team Secret"]
    data = [[1, 2, 1, 'x'],
    ['x', 1, 1, 'x'],
    [1, 'x', 0, 1],
    [2, 0, 2, 1]]
    format_row = "{:>12}" * (len(dota_teams) + 1)
    print(format_row.format("", *dota_teams))
    for team, row in zip(dota_teams, data):
        print(format_row.format(team, *row))

    print('\n')
    # import time
    print(*([f'{"":<11}'] + [f'{f"q={q}":<11}' for q in range(3)]))
    for p in range(4):
        print(f'{f"p={p}:":<12}', end='')
        for q in range(3):
            # time.sleep(.5)
            data = 5.
            print(f'{data:<12}', end='')
        print()
            # format_row.


if __name__ == '__main__':
    main()
