"""
CatBoost модель для прогнозування попиту (Direct Multi-Output).

Переваги над LightGBM:
- Ordered boosting (зменшує target leakage)
- Вбудована обробка категоріальних ознак
- Symmetric trees — менший overfitting на малих датасетах
- L2-регуляризація (l2_leaf_reg)

Архітектура: MultiOutputRegressor з CatBoostRegressor (по одній на день горизонту).
"""
import numpy as np
from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor


@dataclass
class CatBoostConfig:
    """Конфігурація CatBoost моделі."""

    iterations: int = 500
    depth: int = 6
    learning_rate: float = 0.05
    l2_leaf_reg: float = 3.0
    subsample: float = 0.8
    colsample_bylevel: float = 0.8
    min_child_samples: int = 10
    random_state: int = 42
    horizon: int = 7
    loss_function: str = "RMSE"  # "RMSE", "MAE", "MAPE"


def build_catboost_model(config: CatBoostConfig) -> MultiOutputRegressor:
    """
    Побудова MultiOutputRegressor з CatBoostRegressor.

    Direct Multi-Output: 7 окремих моделей, кожна оптимізована під свій день горизонту.

    Параметри:
        config: CatBoostConfig з гіперпараметрами

    Повертає:
        MultiOutputRegressor(CatBoostRegressor) — predict повертає shape (n_samples, horizon)
    """
    base_model = CatBoostRegressor(
        iterations=config.iterations,
        depth=config.depth,
        learning_rate=config.learning_rate,
        l2_leaf_reg=config.l2_leaf_reg,
        subsample=config.subsample,
        colsample_bylevel=config.colsample_bylevel,
        min_child_samples=config.min_child_samples,
        random_seed=config.random_state,
        loss_function=config.loss_function,
        verbose=0,
        allow_writing_files=False,
    )
    return MultiOutputRegressor(base_model)
