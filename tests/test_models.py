import numpy as np
from whittlex import ARTFIMA, DLR_ARTFIMA
from whittlex.data import split_test_train
from numpy.testing import assert_allclose, assert_array_almost_equal
import whittlex.utils as he
import matplotlib.pyplot as plt
from whittlex.plotting import plot_time_series_and_acf as plot_time_series

# dlr1 = DLR_ARTFIMA(k=1, p=1, d_bool=True, lambda_bool=True, q=1, P=1, Q=1)
# dlr2 = DLR_ARTFIMA(k=1, p=1, d_bool=True, lambda_bool=True, q=1, P=0, Q=0)

# artfima = ARTFIMA( p=1, d_bool=True, lambda_bool=True, q=1, P=1, Q=1)
# artfima2 = ARTFIMA( p=1, d_bool=False, lambda_bool=False, q=1, P=1, Q=0)

        
def test_model_dict():
    
    k,p,d_bool,lambda_bool,q,P,Q,seasonal_lag =1,1,True, True, 1,1,1,7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q, 
                      P=P, Q=Q, seasonal_lag=seasonal_lag)
    
    dict1 = {'k':k, 'p':p, 'd_bool':d_bool, 'lambda_bool':lambda_bool, 
             'q':q, 'P':P, 'Q':Q, 'seasonal_lag':seasonal_lag, 'd':0, 'D':0}
    dict2 = dlr.model_dict
    
    assert dict1 == dict2
    
    
    
    
def test_model_list():
    
    k,p,d_bool,lambda_bool,q,P,Q,seasonal_lag =1,1, False, True, 1,1,1,7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q, 
                      P=P, Q=Q, seasonal_lag=seasonal_lag)
    
    assert [k, p, d_bool, lambda_bool, q, P, Q] == dlr.model_list
        
def test_n_params():
    
    k,p,d_bool,lambda_bool,q,P,Q,seasonal_lag =1,1, False, True, 1,1,1,7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q, 
                      P=P, Q=Q, seasonal_lag=seasonal_lag)

    assert k+p+d_bool+lambda_bool+q+P+Q+1 ==  dlr.n_params
    
    
def test_n_unpack():
    
    k,p,d_bool,lambda_bool,q,P,Q,seasonal_lag =2,3, True, True, 1,1,1,7
    dlr_artfima = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q, 
                      P=P, Q=Q, seasonal_lag=seasonal_lag)
    
    beta = np.random.rand(k)
    rphi = np.random.rand(p)
    rd = np.random.rand(int(d_bool))
    rlambda_ = np.random.rand(int(lambda_bool))
    rtheta = np.random.rand(q)
    s_rphi = np.random.rand(P)
    s_rtheta = np.random.rand(Q)
    logvar = np.random.rand()
    
    rparams = np.r_[beta, rphi, rd, rlambda_, rtheta, s_rphi, s_rtheta, logvar]
    beta, phi, d, lambda_, theta, var = dlr_artfima.unpack(rparams, transform=True)
    
    assert len(beta) == k # and len(phi) == p and len(phi) == p 
    
    # TODO: inverse transform to make sure transformation is 1-1
    assert all( he.roots(phi) > 1 )
    assert all( he.roots(theta, MA=True) > 1 )
               
    assert d == rd
    assert_allclose(lambda_, np.exp(rlambda_))
    assert_allclose(np.log(var), logvar)
    
    dlr_arfima = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=False, q=q, 
                      P=P, Q=Q, seasonal_lag=seasonal_lag)
    
    rparams = np.r_[beta, rphi, rd, rtheta, s_rphi, s_rtheta, logvar]
    beta, phi, d, lambda_, theta, var = dlr_arfima.unpack(rparams, transform=True)
    
    assert_allclose(np.arctanh(2*d), rd)
    assert lambda_ == np.zeros(1)
    
def test_covfunc():
    
    k,p,d_bool,lambda_bool,q,P,Q, = 1, 2, True, True, 1, 1, 1
    seasonal_lag = 7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q, 
                      P=P, Q=Q, seasonal_lag=seasonal_lag)
    
    beta = np.random.rand(k)
    rphi = np.random.rand(p) # np.array([0.5,0.2]) 
    
    rd   = abs(np.random.rand(int(d_bool))*3)    # np.random.rand(int(d_bool))-0.5  # 0.499 
    rlambda_ = np.random.rand(int(lambda_bool))
    
    rtheta = np.random.rand(q) # np.array([0.3])
    s_rphi = np.random.rand(P)
    s_rtheta = np.random.rand(Q)
    logvar = np.random.rand()  # 0.
    
    # print(rd, rlambda_)
    rparams = np.r_[beta, rphi, rd, rlambda_, rtheta, s_rphi, s_rtheta, logvar]
    beta, phi, d, lambda_, theta, var = dlr.unpack(rparams, transform=True)
    print(rphi, d, lambda_)
    
    assert all( he.roots(phi) > 1 )
    assert all( he.roots(theta, MA=True) > 1 )
    
    acf = dlr.cov_func(rparams, max_lag=100)
    plt.plot(acf)
    plt.show()
    
    
def test_f_and_cov():
    '''
    Tests spectral density and makes sure parameters 
    are the same as the artfima package in R for the covariance function,
    which is used for forecasting.
    If this fails, multiply ar and ma params by 0.8.
    '''
    
    k,p,d_bool,lambda_bool,q,P,Q, = 1, 2, True, True, 1, 1, 1
    seasonal_lag = 7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q, 
                      P=P, Q=Q, seasonal_lag=seasonal_lag)
    
    beta = np.random.rand(k)
    rphi = np.random.rand(p) # np.array([0.5,0.2]) 
    
    rd   = abs(np.random.rand(int(d_bool))*3)    # np.random.rand(int(d_bool))-0.5  # 0.499 
    rlambda_ = np.random.rand(int(lambda_bool))
    # print(rd, rlambda_)
    
    rtheta = np.random.rand(q) # np.array([0.3])
    s_rphi = np.random.rand(P)
    s_rtheta = np.random.rand(Q)
    logvar = np.random.rand()  # 0.
    
    params = np.r_[beta, rphi, rd, rlambda_, rtheta, s_rphi, s_rtheta, logvar]
    beta, phi, d, lambda_, theta, var = dlr.unpack(params, transform=True)
    
    max_lag = 200
    acf1 = dlr.cov_func(params, max_lag=max_lag)
    acf2 = dlr.cov_func_from_f(params, max_lag, N=100001)

    fig,ax = plt.subplots(1,1, figsize=(10,10))
    ax.plot(acf1, label='R', linewidth=3)
    ax.plot(acf2, label='fft', linewidth=3)
    ax.legend(fontsize=22)
    plt.show()
    
    assert_array_almost_equal(acf1,acf2, decimal=6)
    
def test_sim_artfima():
    
    k,p,d_bool,lambda_bool,q,P,Q, = 1, 2, True, True, 1, 1, 1
    seasonal_lag = 7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q, 
                      P=P, Q=Q, seasonal_lag=seasonal_lag)
    
    beta = np.random.rand(k)
    rphi = np.random.rand(p) # np.array([0.5,0.2]) 
    
    rd   = abs(np.random.rand(int(d_bool))*3)    # np.random.rand(int(d_bool))-0.5  # 0.499 
    rlambda_ = np.random.rand(int(lambda_bool))
    # print(rd, rlambda_)
    
    rtheta = np.random.rand(q) # np.array([0.3])
    s_rphi = np.random.rand(P)
    s_rtheta = np.random.rand(Q)
    logvar = np.random.rand()  # 0.
    
    params = np.r_[beta, rphi, rd, rlambda_, rtheta, s_rphi, s_rtheta, logvar]
    beta, phi, d, lambda_, theta, var = dlr.unpack(params, transform=True)
    
    acf1 = dlr.cov_func(params, max_lag=200)
    plt.plot(acf1)
    plt.show()
    
    N = 257  # Enough to exercise simulation without a ~800 MB covariance matrix.
    z = dlr.sim_artfima(params, N=N)
    assert len(z) == N
    assert all( np.isfinite(z) )
    plot_time_series([z])

if __name__ == "__main__":
        
    test_model_dict()
    test_model_list()
    test_n_params()
    test_n_unpack()
    test_covfunc()
    test_f_and_cov()
    test_sim_artfima()