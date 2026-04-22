"""
LightGBM модель для прогнозування попиту (Direct Multi-Output).

Альтернатива LSTM для малих датасетів (<1000 днів):
- Не потребує sliding windows — кожен день = окремий sample
- Explicit features замість implicit LSTM memory
- Інваріантний до масштабу (tree-based, не потрібен scaler)
- Навчання ~секунди vs хвилини

Архітектура: MultiOutputRegressor з 7 LGBMRegressor (по одній на день горизонту).
"""
import numpy as np
from dataclasses import dataclass

from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor


@dataclass
class LightGBMConfig:
    """Конфігурація LightGBM моделі."""

    n_estimators: int = 300
    max_depth: int = 7
    learning_rate: float = 0.05
    num_leaves: int = 31
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_samples: int = 10
    random_state: int = 42
    horizon: int = 7
    objective: str = "regression"  # "regression" (MSE) або "mape"


def build_lightgbm_model(config: LightGBMConfig) -> MultiOutputRegressor:
    """
    Побудова MultiOutputRegressor з LGBMRegressor.

    Direct Multi-Output: 7 окремих моделей, кожна оптимізована під свій день горизонту.
    LightGBM не підтримує native multi-output, тому sklearn MultiOutputRegressor
    тренує по одній моделі на кожен вихід.

    Параметри:
        config: LightGBMConfig з гіперпараметрами

    Повертає:
        MultiOutputRegressor(LGBMRegressor) — predict повертає shape (n_samples, horizon)
    """
    base_model = LGBMRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        min_child_samples=config.min_child_samples,
        random_state=config.random_state,
        objective=config.objective,
        verbose=-1,
    )
    return MultiOutputRegressor(base_model)


def prepare_tabular_data(
    daily,
    feature_cols: list[str],
    horizon: int = 7,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Формування табличних X, y для LightGBM з daily DataFrame.

    На відміну від LSTM sliding windows:
    - X[t] = всі ознаки daily на день t (один рядок = один sample)
    - y[t] = [demand[t+1], demand[t+2], ..., demand[t+horizon]]

    Відкидає:
    - Перші 28 рядків (NaN через demand_lag_28)
    - Останні horizon рядків (немає повного горизонту для target)

    Параметри:
        daily: DataFrame з щоденними даними (має колонку "demand")
        feature_cols: список колонок-ознак (без "demand" та "date")
        horizon: горизонт прогнозу (default: 7)

    Повертає:
        X: np.ndarray shape (n_samples, n_features)
        y: np.ndarray shape (n_samples, horizon)
        valid_start_idx: індекс першого валідного рядка (28)
    """
    valid_start_idx = 28  # demand_lag_28 потребує 28 попередніх днів
    demand = daily["demand"].values.astype(float)

    # Визначаємо діапазон валідних індексів
    # Від valid_start_idx до len - horizon (щоб мати повний горизонт target)
    valid_end_idx = len(daily) - horizon

    X = daily[feature_cols].values[valid_start_idx:valid_end_idx].astype(float)

    # Multi-output targets: y[i] = [demand[t+1], ..., demand[t+horizon]]
    y = np.column_stack([
        demand[valid_start_idx + d : valid_end_idx + d]
        for d in range(1, horizon + 1)
    ])

    return X, y, valid_start_idx
