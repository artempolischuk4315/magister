"""
SARIMA baseline для порівняння з LSTM.

Згідно з тезою, SARIMA демонструє MAPE ~20.7%.
Ми навчаємо SARIMA як "базову лінію", щоб показати,
що гібридний RF+LSTM підхід дає кращі результати.

Простими словами:
- SARIMA -- це статистична модель для часових рядів
- Вона враховує тренд та сезонність (тижневу)
- Але НЕ може використовувати зовнішні ознаки (погода, ціни, тощо)
- Тому гібридна RF+LSTM модель має бути точнішою
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings


def train_sarima_baseline(
    train_series: pd.Series,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (1, 1, 1, 7),
) -> SARIMAX:
    """
    Навчання SARIMA як baseline.

    Параметри:
        train_series: часовий ряд попиту (demand)
        order: (p, d, q) -- параметри ARIMA
        seasonal_order: (P, D, Q, s) -- сезонні параметри
            s=7 означає тижневу сезонність (7 днів)
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train_series,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=200)
    return result


def predict_sarima(model_fit, steps: int = 7) -> np.ndarray:
    """Прогноз на steps кроків вперед."""
    forecast = model_fit.forecast(steps=steps)
    return forecast.values
