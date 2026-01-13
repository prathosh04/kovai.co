
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

def combine_datetime(df, date_col='Date', time_col='Time'):
    # Try to parse a variety of common date/time formats
    dt = pd.to_datetime(df[date_col].astype(str) + ' ' + df[time_col].astype(str), errors='coerce', dayfirst=True)
    return dt

def create_lag_features(series, n_lags=24):
    df = pd.DataFrame({'y': series})
    for lag in range(1, n_lags+1):
        df[f'lag_{lag}'] = df['y'].shift(lag)
    df = df.dropna().reset_index(drop=True)
    return df

def evaluate_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100.0
    return {'MAE': mae, 'RMSE': rmse, 'MAPE_%': mape}

