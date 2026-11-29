
# Libraries
# ==============================================================================
import numpy as np
import pandas as pd
import os
from io import StringIO
import contextlib
import re
import matplotlib.pyplot as plt

# statsmodels
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

# skforecast
import skforecast
from skforecast.datasets import fetch_dataset
from skforecast.plot import set_dark_theme, plot_prediction_intervals
from skforecast.stats import Sarimax, Arima
from skforecast.recursive import ForecasterStats
from skforecast.utils import expand_index
from skforecast.model_selection import TimeSeriesFold, backtesting_stats, grid_search_stats

from sg_energy_forecasting.my_ts_library import stationary_statistical_test_analysis


import warnings
warnings.filterwarnings('once')
warnings.filterwarnings('ignore', category=DeprecationWarning)



# setting the output folder path for saving figures:
output_folder_path="figures"


stationariety_test_significance_level = 0.05



#----------------------------------------------------------------
# delete old plots:
folder = "figures/"
for file in os.listdir(folder):
    if file.endswith((".png", ".jpg", ".jpeg", ".html")):
        os.remove(os.path.join(folder, file))



# Data loading and preprocessing:
# ==============================================================================
data_df = pd.read_csv('data/energy_database.csv')
print(data_df.head())

data_df['date'] = pd.to_datetime(data_df['date'], format='%Y-%m-%d')
data_df = data_df.set_index('date')
data_df = data_df.loc[:'1990-01-01 00:00:00']
data_df = data_df.asfreq('MS')
data_df['MW'] = data_df['kW']/1000

data_ts = data_df['MW']
print(data_ts.head(4))



# Train-Test data split:
# ==============================================================================
end_train = '1983-01-01 23:59:59'

data_train = data_ts.loc[:end_train]
data_test  = data_ts.loc[end_train:]

print(
    f"Train dates : {data_train.index.min()} --- {data_train.index.max()}  "
    f"(n={len(data_train)})"
)
print(
    f"Test dates  : {data_test.index.min()} --- {data_test.index.max()}  "
    f"(n={len(data_test)})"
)


# Plot
# ==============================================================================
fig, ax=plt.subplots(figsize=(7, 3))
data_train.plot(ax=ax, label='train')
data_test.plot(ax=ax, label='test')
ax.set_title('Monthly energy consumption [MW]')
ax.legend();
#
file_full_path = os.path.join(output_folder_path, f"1_Monthly_energy_consumption.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# Data Differencing
# ==============================================================================
data_dif1 = data_train.diff(1).dropna()
data_dif1_dif1 = data_dif1.diff(1).dropna()
data_dif1_dif12 = data_train.diff(1).diff(12).dropna()



# Test stationarity
# ==============================================================================
# Suppress warnings for stationarity tests
with warnings.catch_warnings():
    warnings.filterwarnings('ignore')


    print('\n\nTest stationarity for original series:')
    print('-------------------------------------')
    stationary_statistical_test_analysis(
    ts=data_ts,   
    #ts=data_imputed["actual_generation_mw"], 
    significance_level=stationariety_test_significance_level
    )


 

    print('\n\nTest stationarity for differenced series (order=1)')
    print('-------------------------------------')
    stationary_statistical_test_analysis(
    ts=data_dif1,   
    #ts=data_imputed["actual_generation_mw"], 
    significance_level=stationariety_test_significance_level
    )


 
    print('\n\nTest stationarity for differenced series (order=2)')
    print('-------------------------------------')
    stationary_statistical_test_analysis(
    ts=data_dif1_dif1,   
    #ts=data_imputed["actual_generation_mw"], 
    significance_level=stationariety_test_significance_level
    )

    print('\n\nTest stationarity for differenced series (dif1 dif12)')
    print('-------------------------------------')
    stationary_statistical_test_analysis(
    ts=data_dif1_dif12,   
    #ts=data_imputed["actual_generation_mw"], 
    significance_level=stationariety_test_significance_level
    )

 


# Plot series
# ==============================================================================
fig, axs = plt.subplots(nrows=4, ncols=1, figsize=(7, 5), sharex=True)
data_ts.plot(ax=axs[0], title='Original time series')
data_dif1.plot(ax=axs[1], title='Dif-1')
data_dif1_dif1.plot(ax=axs[2], title='Dif-1, Dif-1')
data_dif1_dif12.plot(ax=axs[3], title='Dif-1, Dif-12')
#
file_full_path = os.path.join(output_folder_path, f"2_ts_differenced.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")



# Autocorrelation plot for original and differentiated series
# ==============================================================================
fig, axs = plt.subplots(nrows=4, ncols=1, figsize=(8, 6), sharex=True)
fig.suptitle('ACF', fontsize=14)

plot_acf(data_ts, ax=axs[0], lags=50, alpha=0.05, fft=True)
axs[0].set_title('Original series')

plot_acf(data_dif1, ax=axs[1], lags=50, alpha=0.05, fft=True)
axs[1].set_title('dif-1')

plot_acf(data_dif1_dif1, ax=axs[2], lags=50, alpha=0.05, fft=True)
axs[2].set_title('dif-1, dif-1')

plot_acf(data_dif1_dif12, ax=axs[3], lags=50, alpha=0.05, fft=True)
axs[3].set_title('dif-1, dif-12')
#
file_full_path = os.path.join(output_folder_path, f"3_ACF_differenced.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")







# Partial autocorrelation plot for original and differenced series
# ==============================================================================
fig, axs = plt.subplots(nrows=4, ncols=1, figsize=(8, 6), sharex=True)
fig.suptitle('PACF', fontsize=14)

plot_pacf(data_ts, ax=axs[0], lags=50, alpha=0.05, method='burg')
axs[0].set_title('Original series')

plot_pacf(data_dif1, ax=axs[1], lags=50, alpha=0.05, method='burg')
axs[1].set_title('dif-1')

plot_pacf(data_dif1_dif1, ax=axs[2], lags=50, alpha=0.05, method='burg')
axs[2].set_title('dif-1, dif-1')
plt.tight_layout()

plot_pacf(data_dif1_dif12, ax=axs[3], lags=50, alpha=0.05, method='burg')
axs[3].set_title('dif-1, dif-12')
plt.tight_layout()
#
file_full_path = os.path.join(output_folder_path, f"4_PACF_differenced.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# Time series decomposition of original versus differenced series
# ==============================================================================
res_decompose = seasonal_decompose(data_ts, model='additive', extrapolate_trend='freq')
res_descompose_diff_2 = seasonal_decompose(data_dif1, model='additive', extrapolate_trend='freq')

fig, axs = plt.subplots(nrows=4, ncols=2, figsize=(9, 6), sharex=True)

res_decompose.observed.plot(ax=axs[0, 0])
axs[0, 0].set_title('Original series', fontsize=12)
res_decompose.trend.plot(ax=axs[1, 0])
axs[1, 0].set_title('Trend', fontsize=12)
res_decompose.seasonal.plot(ax=axs[2, 0])
axs[2, 0].set_title('Seasonal', fontsize=12)
res_decompose.resid.plot(ax=axs[3, 0])
axs[3, 0].set_title('Residuals', fontsize=12)
res_descompose_diff_2.observed.plot(ax=axs[0, 1])
axs[0, 1].set_title('Differenced series (order=1)', fontsize=12)
res_descompose_diff_2.trend.plot(ax=axs[1, 1])
axs[1, 1].set_title('Trend', fontsize=12)
res_descompose_diff_2.seasonal.plot(ax=axs[2, 1])
axs[2, 1].set_title('Seasonal', fontsize=12)
res_descompose_diff_2.resid.plot(ax=axs[3, 1])
axs[3, 1].set_title('Residuals', fontsize=12)
fig.suptitle('Time series decomposition original series versus differenced series', fontsize=14)
fig.tight_layout();
#
file_full_path = os.path.join(output_folder_path, f"5_decompositions.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


#=================================================================================
#=================================================================================


# # ARIMA model with statsmodels.Sarimax
# # ==============================================================================
# warnings.filterwarnings("ignore", category=UserWarning, message='Non-invertible|Non-stationary')
# model = SARIMAX(endog = data_train, order = (1, 1, 1), seasonal_order = (1, 1, 1, 12))
# model_fit = model.fit(disp=0)

# print('\n\nSTATSMODELS:')
# print('#==================================')
# print(f'model_fit.summary() = {model_fit.summary()}')

# # Point Prediction:
# # ==============================================================================
# predictions_statsmodels = model_fit.get_forecast(steps=len(data_test)).predicted_mean
# predictions_statsmodels.name = 'predictions_statsmodels'
# #print(predictions_statsmodels.head(4))



# # ARIMA model with skforecast Sarimax
# # ==============================================================================
# warnings.filterwarnings("ignore", category=UserWarning, message='Non-invertible|Non-stationary')
# model = Sarimax(order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
# model.fit(y=data_train)

# print('\n\nSKFORECAST-Sarimax:')
# print('#==================================')
# print(f'model.summary() = {model.summary()}')
# # Prediction
# # ==============================================================================
# predictions_skforecast_sarimax = model.predict(steps=len(data_test))
# predictions_skforecast_sarimax = pd.DataFrame(predictions_skforecast_sarimax, index=data_test.index)
# predictions_skforecast_sarimax.columns = ['skforecast']
# #print(predictions_skforecast_sarimax.head(4))

# ARIMA 111 model with skforecast Arima
# ==============================================================================
model = Arima(order=(1, 1, 1), seasonal_order=(1, 1, 1), m=12)
model_fit = model.fit(y=data_train, suppress_warnings=True)

print('\n\nSKFORECAST-Arima 111:')
print('#==================================')
print(model_fit.summary())

# Prediction
# ==============================================================================
predictions_skforecast_arima = model_fit.predict(steps=len(data_test))
pred_index = expand_index(index=data_train.index, steps=len(data_test))
predictions_skforecast_arima_111_111 = pd.Series(predictions_skforecast_arima, index=pred_index)
#print(predictions_skforecast_arima.head(4))

# Plot predictions
# ==============================================================================
fig, ax = plt.subplots(figsize=(7, 3))
data_train.plot(ax=ax, label='Training data')
data_test.plot(ax=ax, label='Test data', linestyle='-', color='lightblue')
#predictions_statsmodels.plot(ax=ax, label='statsmodels', linestyle='-', color='green')
#predictions_skforecast_sarimax.plot(ax=ax, label='skforecast sarimax', linestyle='--', color='red')
predictions_skforecast_arima_111_111.plot(ax=ax, label='SARIMA (111)(111)12', linestyle='-', color='red')
ax.set_title('Multi-step predictions')
ax.legend();
#
file_full_path = os.path.join(output_folder_path, f"6_prediction_with_SARIMA.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")







# ARIMA 010 model with skforecast Arima
# ==============================================================================
model = Arima(order=(0, 1, 0), seasonal_order=(1, 1, 1), m=12)
model_fit = model.fit(y=data_train, suppress_warnings=True)

print('\n\nSKFORECAST-Arima:')
print('#==================================')
print(model_fit.summary())

# Prediction
# ==============================================================================
predictions_skforecast_arima = model_fit.predict(steps=len(data_test))
pred_index = expand_index(index=data_train.index, steps=len(data_test))
predictions_skforecast_arima_010_111 = pd.Series(predictions_skforecast_arima, index=pred_index)
 





# ARIMA 110 model with skforecast Arima
# ==============================================================================
model = Arima(order=(1, 1, 0), seasonal_order=(1, 1, 1), m=12)
model_fit = model.fit(y=data_train, suppress_warnings=True)

print('\n\nSKFORECAST-Arima 110:')
print('#==================================')
print(model_fit.summary())

# Prediction
# ==============================================================================
predictions_skforecast_arima = model_fit.predict(steps=len(data_test))
pred_index = expand_index(index=data_train.index, steps=len(data_test))
predictions_skforecast_arima_110_111 = pd.Series(predictions_skforecast_arima, index=pred_index)
 

# ARIMA (111)(011) model with skforecast Arima
# ==============================================================================
model = Arima(order=(1, 1, 1), seasonal_order=(0, 1, 1), m=12)
model_fit = model.fit(y=data_train, suppress_warnings=True)

print('\n\nSKFORECAST-Arima 111_011:')
print('#==================================')
print(model_fit.summary())

# Prediction
# ==============================================================================
predictions_skforecast_arima = model_fit.predict(steps=len(data_test))
pred_index = expand_index(index=data_train.index, steps=len(data_test))
predictions_skforecast_arima_111_011 = pd.Series(predictions_skforecast_arima, index=pred_index)



# Plot predictions
# ==============================================================================
fig, ax = plt.subplots(figsize=(7, 3))
#data_train.plot(ax=ax, label='train')
data_test.plot(ax=ax, label='Test data', linestyle='-', color='lightblue')
predictions_skforecast_arima_111_111.plot(ax=ax, label='SARIMA (111)(111)12', linestyle='-', color='red')
predictions_skforecast_arima_110_111.plot(ax=ax, label='SARIMA (110)(111)12', linestyle=':', color='black')
predictions_skforecast_arima_010_111.plot(ax=ax, label='SARIMA (010)(111)12', linestyle='-', color='green')
predictions_skforecast_arima_111_011.plot(ax=ax, label='SARIMA (111)(011)12', linestyle='-', color='blue')
ax.set_title('Multi-step predictions')
ax.legend();
#
file_full_path = os.path.join(output_folder_path, f"6bis_prediction_with_SARIMA_zoom.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")












# ==============================================================================
# Skforecast Auto Arima
# ==============================================================================

print("\n\n\n")

information_criterion_setting = "aic"  # "bic" ; "aic"

auto_arima = Arima(
    order          = None,  # Must be None to use AutoArima
    seasonal_order = None,  # Must be None to use AutoArima
    start_p        = 0,
    start_q        = 0,
    max_p          = 5,
    max_q          = 5,
    max_P          = 5,
    max_Q          = 2,
    max_order      = 5,
    max_d          = 2,
    max_D          = 1,
    ic             = information_criterion_setting,
    m              = 12,
    stepwise       = True,  # True for faster results
    trace          = True,  # True for detailed information of the process
)
auto_arima.fit(y=data_train, suppress_warnings=True)



print("\n\n\n################################")
print("AUTO ARIMA FITTING RESULTS:")

# Selected ARIMA/SARIMA parameters
print(f" - Best hyperparameters: {auto_arima.best_params_}")

# Coefficient names = Estimated values
print(f" - Estimated coefficients:\n")
print(f"   {auto_arima.coef_names_} = {auto_arima.coef_}")




print("\n\n\n#################################")
print("CONTENT OF THE OBJECT auto_arima:")
print(auto_arima)




# Split Train-validation-test data
# ======================================================================================
end_train = '1979-01-01 23:59:59'
end_val   = '1983-01-01 23:59:59'

print(
    f"Train dates      : {data_ts.index.min()} --- {data_ts.loc[:end_train].index.max()}  "
    f"(n={len(data_ts.loc[:end_train])})"
)
print(
    f"Validation dates : {data_ts.loc[end_train:].index.min()} --- {data_ts.loc[:end_val].index.max()}  "
    f"(n={len(data_ts.loc[end_train:end_val])})"
)
print(
    f"Test dates       : {data_ts.loc[end_val:].index.min()} --- {data_ts.index.max()}  "
    f"(n={len(data_ts.loc[end_val:])})"
)

# Plot
# ==============================================================================
fig, ax = plt.subplots(figsize=(7, 3))
data_ts.loc[:end_train].plot(ax=ax, label='train')
data_ts.loc[end_train:end_val].plot(ax=ax, label='validation')
data_ts.loc[end_val:].plot(ax=ax, label='test')
ax.set_title('Monthly fuel consumption in Spain')
ax.legend();
#
file_full_path = os.path.join(output_folder_path, f"8_train_validation_test.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")

# Grid search hyperparameter
# ======================================================================================
forecaster = ForecasterStats(
                 estimator=Arima(order=(1, 0, 0))  # Placeholder replaced in the grid search
             )

param_grid = {
    'order': [(0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1), (2, 1, 1)],
    'seasonal_order': [(0, 0, 0,), (0, 1, 0), (1, 1, 1)],
    'm': [1, 12]
}

cv = TimeSeriesFold(steps=12, initial_train_size=len(data_ts.loc[:end_train]))

results_grid = grid_search_stats(
                   forecaster        = forecaster,
                   y                 = data_ts.loc[:end_val],
                   param_grid        = param_grid,
                   cv                = cv,
                   metric            = 'mean_absolute_error',
                   return_best       = True,
                   n_jobs            = 'auto',
                   suppress_warnings = True,
                   verbose           = False,
                   show_progress     = True
               )
print(results_grid.head(5))

# Backtest predictions with the best model according to grid search
# ==============================================================================
forecaster = ForecasterStats(
                 estimator=Arima(order=(0, 1, 0), seasonal_order=(1, 1, 1), m=12),
             )
cv = TimeSeriesFold(
        steps              = 12,
        initial_train_size = len(data_ts.loc[:end_val]),
        refit              = True,
)
metric_m1, predictions_m1 = backtesting_stats(
                                forecaster        = forecaster,
                                y                 = data_ts,
                                cv                = cv,
                                metric            = 'mean_absolute_error',
                                suppress_warnings = True,
                            )

# Backtest predictions with the best model according to auto arima
# ==============================================================================
forecaster = ForecasterStats(
                 estimator=Arima(order=(1, 1, 1), seasonal_order=(0, 1, 1), m=12),
             )
metric_m2, predictions_m2 = backtesting_stats(
                                forecaster        = forecaster,
                                y                 = data_ts,
                                cv                = cv,
                                metric            = 'mean_absolute_error',
                                suppress_warnings = True,
                            )


# Compare predictions
# ==============================================================================
print("Metric (mean_absolute_error) for grid search model:")
print(metric_m1)
print("Metric (mean_absolute_error) for auto arima:")
print(metric_m2)

fig, ax = plt.subplots(figsize=(6, 3))
data_ts.loc[end_val:].plot(ax=ax, label='test')
predictions_m1 = predictions_m1.rename(columns={'pred': 'grid search'})
predictions_m2 = predictions_m2.rename(columns={'pred': 'auto arima'})
predictions_m1['grid search'].plot(ax=ax)
predictions_m2['auto arima'].plot(ax=ax)
ax.set_title('Backtest predictions')
ax.legend();
#
file_full_path = os.path.join(output_folder_path, f"9_Backtest predictions.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")


# Split data Train - Last window - Test
# ==============================================================================
end_train = '1983-01-01 23:59:59'
end_last_window = '1988-01-01 23:59:59'

print(
    f"Train dates       : {data_ts.index.min()} --- {data_ts.loc[:end_train].index.max()}  "
    f"(n={len(data_ts.loc[:end_train])})"
)
print(
    f"Last window dates : {data_ts.loc[end_train:].index.min()} --- {data_ts.loc[:end_last_window].index.max()}  "
    f"(n={len(data_ts.loc[end_train:end_last_window])})"
)
print(
    f"Test dates        : {data_ts.loc[end_last_window:].index.min()} --- {data_ts.index.max()}  "
    f"(n={len(data_ts.loc[end_last_window:])})"
)
data_train       = data_ts.loc[:end_train]
data_last_window = data_ts.loc[end_train:end_last_window]
data_test        = data_ts.loc[end_last_window:]

# Plot
# ======================================================================================
fig, ax = plt.subplots(figsize=(7, 3))
data_train.plot(ax=ax, label='train')
data_last_window.plot(ax=ax, label='last window')
data_test.plot(ax=ax, label='test')
ax.legend();
#
file_full_path = os.path.join(output_folder_path, f"10_train_validation_test.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")

# Create and fit ForecasterStats 
# ==============================================================================
forecaster = ForecasterStats(
                 estimator=Sarimax(order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)),
             )
forecaster.fit(y= data_train, suppress_warnings=True)

# Predict with last window
# ==============================================================================
predictions = forecaster.predict(
                  steps       = len(data_test),
                  last_window = data_last_window,
              )
print(predictions.head(3))

# Plot predictions
# ==============================================================================
fig, ax = plt.subplots(figsize=(7, 3))
data_train.plot(ax=ax, label='train')
data_last_window.plot(ax=ax, label='last window')
data_test.plot(ax=ax, label='test')
predictions.plot(ax=ax, label='predictions')
ax.legend();
#
file_full_path = os.path.join(output_folder_path, f"11_Backtest predictions_xxxxxx.png")
plt.savefig(file_full_path, dpi=300, bbox_inches="tight")