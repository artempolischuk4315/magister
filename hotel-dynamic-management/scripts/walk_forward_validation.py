"""
Walk-Forward Validation для моделей прогнозування попиту.

Підтримувані моделі:
- LSTM (default): sliding windows, scaler, fine-tune/full_retrain
- LightGBM: tabular features, MultiOutputRegressor, без scaler
- Ensemble: LSTM + LightGBM в одному fold-loop, weighted combination

Алгоритм: Expanding Window (Rolling Origin)
- Початкове вікно тренування: 400 днів
- Крок: 7 днів (= horizon)
- Scaler фітується ТІЛЬКИ на тренувальних даних кожного фолду (без data leakage) [LSTM]
- RF feature selection виконується одноразово (вибір імен колонок, не предикція)

Запуск:
  python scripts/walk_forward_validation.py --model lstm --mode fine_tune
  python scripts/walk_forward_validation.py --model lightgbm --season-features holidays
  python scripts/walk_forward_validation.py --model ensemble --ensemble-weight 0.5 --loss huber
  python scripts/walk_forward_validation.py --model ensemble --ensemble-weight adaptive
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlflow
import mlflow.keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from tensorflow import keras

from src.config import settings
from src.data.feature_engineering import create_features
from src.data.loader import load_raw_data
from src.data.preprocessing import clean_data
from src.data.time_series import aggregate_to_daily, create_sliding_windows
from src.features.selection import select_features_rf
from src.models.evaluation import mape, mase, wape, smape
from src.models.lstm_model import LSTMConfig, build_lstm_model
from src.models.lightgbm_model import LightGBMConfig, build_lightgbm_model
from src.models.catboost_model import CatBoostConfig, build_catboost_model

# === Константи ===
INITIAL_TRAIN_SIZE = 400  # днів для початкового тренування
STEP = 7                  # крок між фолдами (= horizon)
FINE_TUNE_EPOCHS = 30     # епох для fine-tune фолдів
FINE_TUNE_LR_FACTOR = 0.5 # множник LR для fine-tune
FINE_TUNE_PATIENCE = 10   # EarlyStopping patience для fine-tune
MIN_CORRECTION_FOLDS = 5  # мін. фолдів перед увімкненням residual correction
SEASONAL_FEATURE_SETS = {
    "all": ["is_holiday", "days_to_next_holiday", "days_after_holiday", "month_sin", "month_cos"],
    "holidays": ["is_holiday", "days_to_next_holiday", "days_after_holiday"],
    "fourier": ["month_sin", "month_cos"],
}


def set_seed(seed: int = 42):
    """Фіксація seed для відтворюваності."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_season(month: int) -> str:
    """Визначення сезону за місяцем."""
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    if month in (12, 1, 2):
        return "winter"
    return "spring"


def make_scaler(scaler_type: str = "minmax"):
    """Створення scaler за типом."""
    if scaler_type == "robust":
        return RobustScaler()
    return MinMaxScaler()


def apply_residual_correction(
    pred: np.ndarray,
    test_dates: np.ndarray,
    residual_table: dict,
    alpha: float,
) -> np.ndarray:
    """
    Коригування прогнозу на медіану залишків попередніх фолдів.

    Бакети: season(4) × is_weekend(2) = 8 груп.
    Корекція = median(residuals_bucket) * alpha.
    """
    corrected = pred.copy()
    for d in range(len(pred)):
        date = pd.Timestamp(test_dates[d])
        season = get_season(date.month)
        is_weekend = date.dayofweek in (5, 6)
        bucket = (season, is_weekend)
        if len(residual_table[bucket]) >= 3:
            correction = float(np.median(residual_table[bucket])) * alpha
            corrected[d] += correction
    return np.maximum(corrected, 0)


def inverse_scale_demand(
    scaled_values: np.ndarray, scaler: MinMaxScaler, n_features: int
) -> np.ndarray:
    """Зворотне масштабування для demand (перший стовпець)."""
    dummy = np.zeros((len(scaled_values), n_features))
    dummy[:, 0] = scaled_values
    return scaler.inverse_transform(dummy)[:, 0]


def train_model_quiet(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    patience: int,
) -> keras.callbacks.History:
    """
    Навчання моделі без MLflow autolog.

    Використовується замість train_lstm() для walk-forward,
    щоб уникнути логування кожної епохи для ~56 фолдів.
    """
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=0,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )
    return history


def prepare_data(season_features="none", hotel_type=None, use_external_features=False, use_otb_features=False):
    """
    Завантаження та підготовка даних.

    Параметри:
        season_features: підмножина сезонних ознак для force-include
            "none" — без force-include (тільки RF відбір)
            "all" — всі 5 сезонних ознак
            "holidays" — тільки holiday features (3)
            "fourier" — тільки month sin/cos (2)
        hotel_type: тип готелю для фільтрації
            None — обидва типи (combined, default)
            "City Hotel" — тільки City Hotel
            "Resort Hotel" — тільки Resort Hotel
        use_external_features: чи додавати зовнішні ознаки (погода, trends, свята)
        use_otb_features: чи додавати On-the-Books features (forward-looking booking data)

    Повертає:
        daily: DataFrame з щоденними даними (~793 рядки)
        lstm_cols: список колонок для LSTM (demand + selected_features + seasonal)
        selected_features: список відібраних RF ознак
    """
    print("=" * 60)
    print("Підготовка даних...")
    if hotel_type:
        print(f"  Тип готелю: {hotel_type}")
    else:
        print("  Тип готелю: Combined (City + Resort)")

    df_raw = load_raw_data()
    df_clean = clean_data(df_raw)
    df_features = create_features(df_clean)
    daily = aggregate_to_daily(df_features, hotel_type=hotel_type)

    # Зовнішні ознаки (погода, Google Trends, свята сусідніх країн)
    if use_external_features:
        from src.data.external_features import load_external_features
        external = load_external_features(
            daily["date"].min(), daily["date"].max(), hotel_type=hotel_type,
        )
        daily = daily.merge(external, on="date", how="left")
        for col in external.columns:
            if col != "date":
                daily[col] = daily[col].ffill().bfill().fillna(0)
        print(f"  Зовнішніх ознак додано: {len(external.columns) - 1}")

    # On-the-Books features (forward-looking booking data)
    if use_otb_features:
        from src.data.otb_features import compute_otb_features
        otb = compute_otb_features(daily["date"], hotel_type=hotel_type)
        daily = daily.merge(otb, on="date", how="left")
        for col in otb.columns:
            if col != "date":
                daily[col] = daily[col].fillna(0)
        print(f"  OTB ознак додано: {len(otb.columns) - 1}")

    print(f"  Кількість днів: {len(daily)}")
    print(f"  Діапазон: {daily['date'].min()} -- {daily['date'].max()}")

    # RF Feature Selection (одноразово на повних даних — вибір імен колонок)
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
    X_rf = daily[feature_cols].fillna(0)
    y_rf = daily["demand"]

    max_feats = min(settings.RF_MAX_FEATURES, len(feature_cols))
    selected_features, _, _ = select_features_rf(
        X_rf, y_rf, max_features=max_feats
    )
    print(f"  Відібрані ознаки ({len(selected_features)}): {selected_features}")

    lstm_cols = ["demand"] + selected_features

    # Force-include сезонних ознак
    if season_features != "none":
        seasonal_list = SEASONAL_FEATURE_SETS[season_features]
        forced = []
        for feat in seasonal_list:
            if feat not in lstm_cols and feat in daily.columns:
                lstm_cols.append(feat)
                forced.append(feat)
        if forced:
            print(f"  + Force-include ({season_features}): {forced}")
        else:
            print(f"  + Сезонні ознаки ({season_features}) вже у відборі RF")
        print(f"  Всього ознак для LSTM: {len(lstm_cols) - 1}")

    return daily, lstm_cols, selected_features


def run_walk_forward_naive(daily, initial_train_size=400):
    """
    Walk-Forward Validation для Seasonal Naïve baseline.

    Прогноз: demand[t+d] = demand[t+d-7] (той самий день тижня минулого тижня).
    Потрібний як бенчмарк для MASE (Hyndman & Koehler, 2006).
    """
    total_days = len(daily)
    horizon = settings.HORIZON
    demand = daily["demand"].values.astype(float)

    fold_train_ends = list(range(initial_train_size, total_days - horizon + 1, STEP))
    n_folds = len(fold_train_ends)

    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation (Seasonal Naïve)")
    print(f"  Днів: {total_days}, Horizon: {horizon}, Фолдів: {n_folds}")
    print(f"{'=' * 60}\n")

    fold_results = []
    for fold_idx, train_end in enumerate(fold_train_ends):
        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = demand[train_end : train_end + horizon]

        if len(test_actual) < horizon:
            break

        # Seasonal Naïve: demand рівно тиждень тому (тайлимо 7-денний паттерн)
        last_week = demand[train_end - 7 : train_end]
        pred_naive = np.tile(last_week, (horizon // 7) + 1)[:horizon]
        pred_naive = np.maximum(pred_naive, 0)

        fold_mape = mape(test_actual, pred_naive)

        if fold_idx % 10 == 0 or fold_idx == n_folds - 1:
            print(f"  Fold {fold_idx:3d}/{n_folds}: MAPE={fold_mape:6.2f}%")

        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_naive,
        })

    print(f"\nWalk-Forward (Seasonal Naïve) завершено")
    return fold_results


def run_walk_forward_sarimax(daily, initial_train_size=400):
    """
    Walk-Forward Validation для SARIMAX з holiday exog змінними.

    SARIMAX(1,1,1)(1,1,1,7) з exog = [is_holiday, days_to_next_holiday, days_after_holiday]
    Рефітиться на кожному фолді (statsmodels — швидкий).
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings

    total_days = len(daily)
    horizon = settings.HORIZON
    demand = daily["demand"].values.astype(float)

    # Exogenous variables (holidays)
    exog_cols = ["is_holiday", "days_to_next_holiday", "days_after_holiday"]
    available_exog = [c for c in exog_cols if c in daily.columns]
    has_exog = len(available_exog) > 0
    if has_exog:
        exog_all = daily[available_exog].values.astype(float)

    fold_train_ends = list(range(initial_train_size, total_days - horizon + 1, STEP))
    n_folds = len(fold_train_ends)

    model_name = "SARIMAX" if has_exog else "SARIMA"
    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation ({model_name})")
    print(f"  Днів: {total_days}, Horizon: {horizon}, Фолдів: {n_folds}")
    if has_exog:
        print(f"  Exog: {available_exog}")
    print(f"  Order: (1,1,1), Seasonal: (1,1,1,7)")
    print(f"{'=' * 60}\n")

    fold_results = []
    start_time = time.time()

    for fold_idx, train_end in enumerate(fold_train_ends):
        fold_start = time.time()

        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = demand[train_end : train_end + horizon]

        if len(test_actual) < horizon:
            break

        train_demand = demand[:train_end]
        train_exog = exog_all[:train_end] if has_exog else None
        test_exog = exog_all[train_end : train_end + horizon] if has_exog else None

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    train_demand,
                    exog=train_exog,
                    order=(1, 1, 1),
                    seasonal_order=(1, 1, 1, 7),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                result = model.fit(disp=False, maxiter=200)
                pred_demand = result.forecast(steps=horizon, exog=test_exog)
                pred_demand = np.maximum(pred_demand, 0)
        except Exception as e:
            # Fallback: seasonal naïve (тайлимо 7-денний паттерн)
            last_week = demand[train_end - 7 : train_end]
            pred_demand = np.tile(last_week, (horizon // 7) + 1)[:horizon]
            pred_demand = np.maximum(pred_demand, 0)

        fold_mape = mape(test_actual, pred_demand)
        fold_time = time.time() - fold_start

        print(
            f"  Fold {fold_idx:3d}/{n_folds}: "
            f"train={train_end:4d} days, "
            f"MAPE={fold_mape:6.2f}%, "
            f"time={fold_time:.1f}s"
        )

        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_demand,
        })

    total_time = time.time() - start_time
    print(f"\nWalk-Forward ({model_name}) завершено за {total_time / 60:.1f} хв")

    return fold_results


def run_walk_forward_ets(daily, initial_train_size=400):
    """
    Walk-Forward Validation для ETS (Holt-Winters) з адитивною сезонністю.

    Модель: ExponentialSmoothing(trend='add', seasonal='add', damped_trend=True, period=7)
    Рефітиться на кожному фолді.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    import warnings

    total_days = len(daily)
    horizon = settings.HORIZON
    demand = daily["demand"].values.astype(float)

    fold_train_ends = list(range(initial_train_size, total_days - horizon + 1, STEP))
    n_folds = len(fold_train_ends)

    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation (ETS / Holt-Winters)")
    print(f"  Днів: {total_days}, Horizon: {horizon}, Фолдів: {n_folds}")
    print(f"  Trend: additive (damped), Seasonal: additive, Period: 7")
    print(f"{'=' * 60}\n")

    fold_results = []
    start_time = time.time()

    for fold_idx, train_end in enumerate(fold_train_ends):
        fold_start = time.time()

        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = demand[train_end : train_end + horizon]

        if len(test_actual) < horizon:
            break

        train_demand = demand[:train_end]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ExponentialSmoothing(
                    train_demand,
                    seasonal_periods=7,
                    trend="add",
                    seasonal="add",
                    damped_trend=True,
                    initialization_method="estimated",
                )
                result = model.fit(optimized=True)
                pred_demand = result.forecast(horizon)
                pred_demand = np.maximum(pred_demand, 0)
        except Exception as e:
            # Fallback: seasonal naïve (тайлимо 7-денний паттерн)
            last_week = demand[train_end - 7 : train_end].copy()
            pred_demand = np.tile(last_week, (horizon // 7) + 1)[:horizon]
            pred_demand = np.maximum(pred_demand, 0)

        fold_mape = mape(test_actual, pred_demand)
        fold_time = time.time() - fold_start

        print(
            f"  Fold {fold_idx:3d}/{n_folds}: "
            f"train={train_end:4d} days, "
            f"MAPE={fold_mape:6.2f}%, "
            f"time={fold_time:.1f}s"
        )

        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_demand,
        })

    total_time = time.time() - start_time
    print(f"\nWalk-Forward (ETS) завершено за {total_time:.1f}с")

    return fold_results


def run_walk_forward_stl_lgbm(daily, feature_cols, initial_train_size=400, objective="regression"):
    """
    Walk-Forward Validation для STL + LightGBM.

    Підхід:
    1. STL декомпозиція тренувальних даних (period=7, robust=True)
    2. Seasonal forecast = повторення останнього тижневого циклу
    3. LightGBM моделює десезоналізований ряд (trend + residual)
    4. Фінальний прогноз = seasonal_forecast + lgbm_forecast

    Перевага: LightGBM не витрачає capacity на вивчення тижневої сезонності.
    """
    from statsmodels.tsa.seasonal import STL
    import warnings

    total_days = len(daily)
    horizon = settings.HORIZON
    valid_start = 28  # demand_lag_28 needs 28 prior days
    demand = daily["demand"].values.astype(float)

    lgbm_config = LightGBMConfig(
        n_estimators=settings.LGBM_N_ESTIMATORS,
        max_depth=settings.LGBM_MAX_DEPTH,
        learning_rate=settings.LGBM_LEARNING_RATE,
        num_leaves=settings.LGBM_NUM_LEAVES,
        subsample=settings.LGBM_SUBSAMPLE,
        colsample_bytree=settings.LGBM_COLSAMPLE_BYTREE,
        min_child_samples=settings.LGBM_MIN_CHILD_SAMPLES,
        horizon=horizon,
        objective=objective,
    )

    fold_train_ends = list(range(initial_train_size, total_days - horizon + 1, STEP))
    n_folds = len(fold_train_ends)

    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation (STL + LightGBM)")
    print(f"  Днів: {total_days}, Horizon: {horizon}, Фолдів: {n_folds}")
    print(f"  STL: period=7, robust=True")
    print(f"  LightGBM на десезоналізованому ряді")
    print(f"  Ознак: {len(feature_cols)}")
    print(f"{'=' * 60}\n")

    feature_df = daily[feature_cols].astype(float)
    fold_results = []
    start_time = time.time()

    for fold_idx, train_end in enumerate(fold_train_ends):
        fold_start = time.time()

        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = demand[train_end : train_end + horizon]

        if len(test_actual) < horizon:
            break

        train_demand = demand[:train_end]

        # 1. STL декомпозиція
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stl = STL(train_demand, period=7, robust=True)
                stl_result = stl.fit()
                seasonal = stl_result.seasonal
                deseasonalized = train_demand - seasonal
        except Exception:
            # Fallback: no decomposition
            seasonal = np.zeros(train_end)
            deseasonalized = train_demand.copy()

        # 2. Seasonal forecast: останній тижневий цикл повторюється (тайлимо до horizon)
        seasonal_week = seasonal[-7:]
        seasonal_forecast = np.tile(seasonal_week, (horizon // 7) + 1)[:horizon]

        # 3. LightGBM на десезоналізованому ряді
        train_x_end = train_end - horizon
        if train_x_end <= valid_start:
            print(f"  [SKIP] Fold {fold_idx}: замало даних")
            continue

        X_train = feature_df.iloc[valid_start:train_x_end]
        # Targets: десезоналізовані значення на days t+1..t+7
        y_train = np.column_stack([
            deseasonalized[valid_start + d : train_x_end + d]
            for d in range(1, horizon + 1)
        ])

        lgbm_model = build_lightgbm_model(lgbm_config)
        lgbm_model.fit(X_train, y_train)

        # Predict deseasonalized
        X_test = feature_df.iloc[train_end - 1 : train_end]
        pred_deseasonalized = lgbm_model.predict(X_test).flatten()

        # 4. Combine: seasonal + deseasonalized prediction
        pred_demand = seasonal_forecast + pred_deseasonalized
        pred_demand = np.maximum(pred_demand, 0)

        fold_mape = mape(test_actual, pred_demand)
        fold_time = time.time() - fold_start

        print(
            f"  Fold {fold_idx:3d}/{n_folds}: "
            f"train={train_end:4d} days, "
            f"MAPE={fold_mape:6.2f}%, "
            f"time={fold_time:.1f}s"
        )

        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_demand,
        })

    total_time = time.time() - start_time
    print(f"\nWalk-Forward (STL + LightGBM) завершено за {total_time:.1f}с")

    return fold_results


def run_walk_forward_tft(daily, initial_train_size=400):
    """
    Walk-Forward Validation для Temporal Fusion Transformer (darts).

    TFT використовує past covariates (demand lags, rolling) та future covariates
    (day_of_week, is_weekend, holidays). Рефітиться на кожному фолді.
    """
    from darts import TimeSeries
    from darts.models import TFTModel
    from darts.dataprocessing.transformers import Scaler
    import warnings
    import logging

    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)

    total_days = len(daily)
    horizon = settings.HORIZON

    # Підготовка TimeSeries
    target_series = TimeSeries.from_dataframe(daily, time_col="date", value_cols="demand")

    # Future covariates (відомі наперед)
    future_cov_cols = [c for c in ["day_of_week", "is_weekend", "is_holiday",
                                    "days_to_next_holiday", "is_high_season"]
                       if c in daily.columns]
    future_covariates = TimeSeries.from_dataframe(daily, time_col="date", value_cols=future_cov_cols)

    # Past covariates (лише історичні)
    past_cov_cols = [c for c in ["avg_adr", "cancellation_rate", "total_bookings",
                                  "demand_rolling_7", "demand_rolling_14"]
                     if c in daily.columns]
    past_covariates = TimeSeries.from_dataframe(daily, time_col="date", value_cols=past_cov_cols) if past_cov_cols else None

    fold_train_ends = list(range(initial_train_size, total_days - horizon + 1, STEP))
    n_folds = len(fold_train_ends)

    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation (TFT)")
    print(f"  Днів: {total_days}, Horizon: {horizon}, Фолдів: {n_folds}")
    print(f"  Future covariates: {future_cov_cols}")
    print(f"  Past covariates: {past_cov_cols}")
    print(f"{'=' * 60}\n")

    fold_results = []
    start_time = time.time()

    for fold_idx, train_end in enumerate(fold_train_ends):
        fold_start = time.time()

        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = daily.iloc[train_end : train_end + horizon]["demand"].values.astype(float)

        if len(test_actual) < horizon:
            break

        # Train/val split для TFT
        train_series = target_series[:train_end]
        train_fc = future_covariates[:train_end + horizon]
        train_pc = past_covariates[:train_end] if past_covariates else None

        # Scaler
        scaler_target = Scaler()
        train_series_scaled = scaler_target.fit_transform(train_series)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                model = TFTModel(
                    input_chunk_length=14,  # window_size
                    output_chunk_length=horizon,
                    hidden_size=32,
                    lstm_layers=1,
                    num_attention_heads=4,
                    dropout=0.3,
                    batch_size=32,
                    n_epochs=50,
                    random_state=42,
                    force_reset=True,
                    log_tensorboard=False,
                    pl_trainer_kwargs={
                        "enable_progress_bar": False,
                        "enable_model_summary": False,
                        "accelerator": "cpu",
                    },
                )

                model.fit(
                    train_series_scaled,
                    future_covariates=train_fc,
                    past_covariates=train_pc,
                    verbose=False,
                )

                pred_scaled = model.predict(
                    n=horizon,
                    future_covariates=train_fc,
                    past_covariates=train_pc,
                )
                pred_series = scaler_target.inverse_transform(pred_scaled)
                pred_demand = pred_series.values().flatten()
                pred_demand = np.maximum(pred_demand, 0)

        except Exception as e:
            print(f"  [WARN] Fold {fold_idx}: TFT failed ({e}), fallback to naïve")
            naive_start = train_end - 7
            pred_demand = daily.iloc[naive_start : naive_start + horizon]["demand"].values.astype(float)
            pred_demand = np.maximum(pred_demand, 0)

        fold_mape = mape(test_actual, pred_demand)
        fold_time = time.time() - fold_start

        print(
            f"  Fold {fold_idx:3d}/{n_folds}: "
            f"train={train_end:4d} days, "
            f"MAPE={fold_mape:6.2f}%, "
            f"time={fold_time:.1f}s"
        )

        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_demand,
        })

    total_time = time.time() - start_time
    print(f"\nWalk-Forward (TFT) завершено за {total_time / 60:.1f} хв")

    return fold_results


def run_walk_forward(
    daily, lstm_cols, mode="fine_tune", initial_train_size=400,
    loss="mse", huber_delta=0.3, log_transform=False,
    scaler_type="minmax", residual_correction=False, residual_alpha=0.5,
    quantile_tau=0.5,
):
    """
    Основний цикл Walk-Forward Validation.

    Expanding Window:
        Fold 0: train=[0..initial_train_size-1], predict=[initial_train_size..+horizon]
        Fold 1: train=[0..initial_train_size+step-1], predict=[..+horizon]
        ...

    Параметри:
        daily: DataFrame з щоденними даними
        lstm_cols: колонки для LSTM
        mode: 'fine_tune' або 'full_retrain'
        initial_train_size: початковий розмір тренувального набору
        loss: функція втрат ('mse', 'huber', 'mae')
        huber_delta: delta для Huber loss
        log_transform: чи застосовувати log1p до demand перед масштабуванням
        scaler_type: тип scaler ('minmax' або 'robust')
        residual_correction: чи застосовувати Residual Correction постпроцесинг
        residual_alpha: коефіцієнт згладжування для Residual Correction
        quantile_tau: tau для quantile (pinball) loss; 0.5 = медіанна регресія

    Повертає:
        fold_results: список словників з результатами кожного фолду
    """
    total_days = len(daily)
    window_size = settings.WINDOW_SIZE
    horizon = settings.HORIZON
    n_features = len(lstm_cols)

    config = LSTMConfig(
        window_size=window_size,
        horizon=horizon,
        n_features=n_features,
        lstm_units_1=settings.LSTM_UNITS_1,
        lstm_units_2=settings.LSTM_UNITS_2,
        dense_units=settings.LSTM_DENSE_UNITS,
        dropout_rate=settings.LSTM_DROPOUT,
        learning_rate=settings.LSTM_LEARNING_RATE,
        batch_size=settings.LSTM_BATCH_SIZE,
        epochs=settings.LSTM_EPOCHS,
        patience=settings.LSTM_PATIENCE,
        bidirectional=settings.LSTM_BIDIRECTIONAL,
        loss=loss,
        huber_delta=huber_delta,
        quantile_tau=quantile_tau,
    )

    # Визначення меж фолдів
    fold_train_ends = list(
        range(initial_train_size, total_days - horizon + 1, STEP)
    )
    n_folds = len(fold_train_ends)

    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation ({mode})")
    print(f"  Днів: {total_days}, Початкове вікно: {initial_train_size}")
    print(f"  Window size: {window_size}, Horizon: {horizon}")
    loss_info = f"  Loss: {loss}"
    if loss == "huber":
        loss_info += f" (delta={huber_delta})"
    elif loss == "quantile":
        loss_info += f" (tau={quantile_tau})"
    print(loss_info)
    print(f"  Log-transform demand: {log_transform}")
    print(f"  Scaler: {scaler_type}")
    print(f"  Residual Correction: {residual_correction}" + (f" (alpha={residual_alpha})" if residual_correction else ""))
    print(f"  Ознак для LSTM: {len(lstm_cols)} ({n_features} з demand)")
    print(f"  Кількість фолдів: {n_folds}")
    print(f"{'=' * 60}\n")

    fold_results = []
    prev_model = None
    start_time = time.time()
    residual_table = defaultdict(list)  # bucket -> list of residuals

    for fold_idx, train_end in enumerate(fold_train_ends):
        fold_start = time.time()

        # 1. Дані фолду
        train_data = daily.iloc[:train_end][lstm_cols].values.astype(float)
        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = daily.iloc[train_end : train_end + horizon][
            "demand"
        ].values.astype(float)

        if len(test_actual) < horizon:
            break

        # 2. Log-transform demand (стовпець 0) перед масштабуванням
        if log_transform:
            train_data[:, 0] = np.log1p(train_data[:, 0])

        # 3. Scaler фітується ТІЛЬКИ на тренувальних даних (без data leakage)
        scaler = make_scaler(scaler_type)
        train_scaled = scaler.fit_transform(train_data)

        # 4. Sliding windows з тренувальних даних
        X_all, y_all = create_sliding_windows(train_scaled, window_size, horizon)

        if len(X_all) < 20:
            print(f"  [SKIP] Fold {fold_idx}: замало вікон ({len(X_all)})")
            continue

        # 5. Train/Val split (85% / 15% — хронологічний)
        val_size = max(1, int(len(X_all) * 0.15))
        X_train, y_train = X_all[:-val_size], y_all[:-val_size]
        X_val, y_val = X_all[-val_size:], y_all[-val_size:]

        # 6. Побудова або перевикористання моделі
        if mode == "full_retrain" or fold_idx == 0:
            set_seed(42)
            model = build_lstm_model(config)
            epochs = config.epochs
            patience = config.patience
        else:
            # Fine-tune: продовжуємо з попередніх ваг
            model = prev_model
            new_lr = settings.LSTM_LEARNING_RATE * FINE_TUNE_LR_FACTOR
            model.optimizer.learning_rate.assign(new_lr)
            epochs = FINE_TUNE_EPOCHS
            patience = FINE_TUNE_PATIENCE

        # 7. Навчання (без MLflow autolog)
        train_model_quiet(
            model, X_train, y_train, X_val, y_val,
            epochs=epochs, batch_size=config.batch_size, patience=patience,
        )

        # 8. Прогноз: вхід = останні window_size днів тренування (scaled)
        test_input = train_scaled[-window_size:].reshape(1, window_size, n_features)
        pred_scaled = model.predict(test_input, verbose=0)  # (1, horizon)

        # 9. Inverse scale + inverse log-transform + clip
        pred_demand = inverse_scale_demand(
            pred_scaled.flatten(), scaler, n_features
        )
        if log_transform:
            pred_demand = np.expm1(pred_demand)
        pred_demand = np.maximum(pred_demand, 0)

        # 9b. Residual Correction (постпроцесинг)
        pred_uncorrected = pred_demand.copy()
        if residual_correction and fold_idx >= MIN_CORRECTION_FOLDS:
            pred_demand = apply_residual_correction(
                pred_demand, test_dates, residual_table, residual_alpha,
            )

        # 10. Метрики фолду
        fold_mape = mape(test_actual, pred_demand)
        fold_time = time.time() - fold_start

        print(
            f"  Fold {fold_idx:3d}/{n_folds}: "
            f"train={train_end:4d} days, "
            f"MAPE={fold_mape:6.2f}%, "
            f"time={fold_time:.1f}s"
        )

        # 11. Накопичення залишків від НЕСКОРИГОВАНОГО прогнозу
        if residual_correction:
            for d in range(len(test_actual)):
                date = pd.Timestamp(test_dates[d])
                season = get_season(date.month)
                is_weekend = date.dayofweek in (5, 6)
                bucket = (season, is_weekend)
                residual_table[bucket].append(
                    float(test_actual[d] - pred_uncorrected[d])
                )

        # 12. Збереження результатів
        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_demand,
        })

        prev_model = model

    total_time = time.time() - start_time
    print(f"\nWalk-Forward завершено за {total_time / 60:.1f} хв")

    return fold_results


def run_walk_forward_lgbm(
    daily, feature_cols, initial_train_size=400,
    residual_correction=False, residual_alpha=0.5,
    objective="regression",
):
    """
    Walk-Forward Validation для LightGBM (Direct Multi-Output).

    Ключові відмінності від LSTM:
    - Табличні дані: X[t] = ознаки дня t, y[t] = demand[t+1..t+7]
    - Без scaler (tree-based, інваріантний до масштабу)
    - Без sliding windows
    - Навчання з нуля на кожному фолді (fast — ~секунди)

    Feature alignment:
    - X[t] використовує ознаки на день t (включно з demand_lag_1 = demand[t-1])
    - y[t] = demand[t+1:t+8]
    - Для прогнозу: беремо features на день train_end-1 (останній відомий день)

    Параметри:
        daily: DataFrame з щоденними даними
        feature_cols: список колонок-ознак (без "demand" та "date")
        initial_train_size: початковий розмір тренувального набору
        residual_correction: чи застосовувати RC
        residual_alpha: alpha для RC

    Повертає:
        fold_results: список словників з результатами кожного фолду
    """
    total_days = len(daily)
    horizon = settings.HORIZON
    valid_start = 28  # demand_lag_28 needs 28 prior days

    config = LightGBMConfig(
        n_estimators=settings.LGBM_N_ESTIMATORS,
        max_depth=settings.LGBM_MAX_DEPTH,
        learning_rate=settings.LGBM_LEARNING_RATE,
        num_leaves=settings.LGBM_NUM_LEAVES,
        subsample=settings.LGBM_SUBSAMPLE,
        colsample_bytree=settings.LGBM_COLSAMPLE_BYTREE,
        min_child_samples=settings.LGBM_MIN_CHILD_SAMPLES,
        horizon=horizon,
        objective=objective,
    )

    fold_train_ends = list(
        range(initial_train_size, total_days - horizon + 1, STEP)
    )
    n_folds = len(fold_train_ends)

    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation (LightGBM)")
    print(f"  Днів: {total_days}, Початкове вікно: {initial_train_size}")
    print(f"  Horizon: {horizon}")
    print(f"  Ознак: {len(feature_cols)}")
    print(f"  Objective: {objective}")
    print(f"  Residual Correction: {residual_correction}" +
          (f" (alpha={residual_alpha})" if residual_correction else ""))
    print(f"  Кількість фолдів: {n_folds}")
    print(f"  LightGBM: n_estimators={config.n_estimators}, max_depth={config.max_depth}, "
          f"lr={config.learning_rate}, num_leaves={config.num_leaves}")
    print(f"{'=' * 60}\n")

    demand = daily["demand"].values.astype(float)
    feature_df = daily[feature_cols].astype(float)
    fold_results = []
    start_time = time.time()
    residual_table = defaultdict(list)

    for fold_idx, train_end in enumerate(fold_train_ends):
        fold_start = time.time()

        # Test actual: demand[train_end : train_end + horizon]
        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = demand[train_end : train_end + horizon]

        if len(test_actual) < horizon:
            break

        # Train data: X = features[valid_start : train_end - horizon]
        # y[i] = [demand[i+1], ..., demand[i+horizon]]
        # Останній тренувальний sample: index = train_end - horizon - 1
        # (його targets закінчуються на demand[train_end - 1])
        train_x_end = train_end - horizon
        if train_x_end <= valid_start:
            print(f"  [SKIP] Fold {fold_idx}: замало даних")
            continue

        X_train = feature_df.iloc[valid_start:train_x_end]
        y_train = np.column_stack([
            demand[valid_start + d : train_x_end + d]
            for d in range(1, horizon + 1)
        ])

        # Fit model
        model = build_lightgbm_model(config)
        model.fit(X_train, y_train)

        # Predict: features на останній відомий день (train_end - 1)
        X_test = feature_df.iloc[train_end - 1 : train_end]
        pred_demand = model.predict(X_test).flatten()  # shape (7,)
        pred_demand = np.maximum(pred_demand, 0)

        # Residual Correction
        pred_uncorrected = pred_demand.copy()
        if residual_correction and fold_idx >= MIN_CORRECTION_FOLDS:
            pred_demand = apply_residual_correction(
                pred_demand, test_dates, residual_table, residual_alpha,
            )

        # Metrics
        fold_mape = mape(test_actual, pred_demand)
        fold_time = time.time() - fold_start

        print(
            f"  Fold {fold_idx:3d}/{n_folds}: "
            f"train={train_end:4d} days ({train_x_end - valid_start} samples), "
            f"MAPE={fold_mape:6.2f}%, "
            f"time={fold_time:.1f}s"
        )

        # Accumulate residuals from UNCORRECTED prediction
        if residual_correction:
            for d in range(len(test_actual)):
                date = pd.Timestamp(test_dates[d])
                season = get_season(date.month)
                is_weekend = date.dayofweek in (5, 6)
                bucket = (season, is_weekend)
                residual_table[bucket].append(
                    float(test_actual[d] - pred_uncorrected[d])
                )

        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_demand,
        })

    total_time = time.time() - start_time
    print(f"\nWalk-Forward (LightGBM) завершено за {total_time:.1f}с")

    return fold_results


def run_walk_forward_catboost(
    daily, feature_cols, initial_train_size=400,
    residual_correction=False, residual_alpha=0.5,
    loss_function="RMSE",
):
    """
    Walk-Forward Validation для CatBoost (Direct Multi-Output).

    Аналогічно LightGBM, але з ordered boosting та L2-регуляризацією.
    CatBoost краще працює з малими датасетами завдяки symmetric trees.

    Параметри:
        daily: DataFrame з щоденними даними
        feature_cols: список колонок-ознак (без "demand" та "date")
        initial_train_size: початковий розмір тренувального набору
        residual_correction: чи застосовувати RC
        residual_alpha: alpha для RC

    Повертає:
        fold_results: список словників з результатами кожного фолду
    """
    total_days = len(daily)
    horizon = settings.HORIZON
    valid_start = 28  # demand_lag_28 needs 28 prior days

    config = CatBoostConfig(horizon=horizon, loss_function=loss_function)

    fold_train_ends = list(
        range(initial_train_size, total_days - horizon + 1, STEP)
    )
    n_folds = len(fold_train_ends)

    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation (CatBoost)")
    print(f"  Днів: {total_days}, Початкове вікно: {initial_train_size}")
    print(f"  Horizon: {horizon}")
    print(f"  Ознак: {len(feature_cols)}")
    print(f"  Loss Function: {loss_function}")
    print(f"  Residual Correction: {residual_correction}" +
          (f" (alpha={residual_alpha})" if residual_correction else ""))
    print(f"  Кількість фолдів: {n_folds}")
    print(f"  CatBoost: iterations={config.iterations}, depth={config.depth}, "
          f"lr={config.learning_rate}, l2_leaf_reg={config.l2_leaf_reg}")
    print(f"{'=' * 60}\n")

    demand = daily["demand"].values.astype(float)
    feature_df = daily[feature_cols].astype(float)
    fold_results = []
    start_time = time.time()
    residual_table = defaultdict(list)

    for fold_idx, train_end in enumerate(fold_train_ends):
        fold_start = time.time()

        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = demand[train_end : train_end + horizon]

        if len(test_actual) < horizon:
            break

        train_x_end = train_end - horizon
        if train_x_end <= valid_start:
            print(f"  [SKIP] Fold {fold_idx}: замало даних")
            continue

        X_train = feature_df.iloc[valid_start:train_x_end]
        y_train = np.column_stack([
            demand[valid_start + d : train_x_end + d]
            for d in range(1, horizon + 1)
        ])

        model = build_catboost_model(config)
        model.fit(X_train, y_train)

        X_test = feature_df.iloc[train_end - 1 : train_end]
        pred_demand = model.predict(X_test).flatten()
        pred_demand = np.maximum(pred_demand, 0)

        pred_uncorrected = pred_demand.copy()
        if residual_correction and fold_idx >= MIN_CORRECTION_FOLDS:
            pred_demand = apply_residual_correction(
                pred_demand, test_dates, residual_table, residual_alpha,
            )

        fold_mape = mape(test_actual, pred_demand)
        fold_time = time.time() - fold_start

        print(
            f"  Fold {fold_idx:3d}/{n_folds}: "
            f"train={train_end:4d} days ({train_x_end - valid_start} samples), "
            f"MAPE={fold_mape:6.2f}%, "
            f"time={fold_time:.1f}s"
        )

        if residual_correction:
            for d in range(len(test_actual)):
                date = pd.Timestamp(test_dates[d])
                season = get_season(date.month)
                is_weekend = date.dayofweek in (5, 6)
                bucket = (season, is_weekend)
                residual_table[bucket].append(
                    float(test_actual[d] - pred_uncorrected[d])
                )

        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_demand,
        })

    total_time = time.time() - start_time
    print(f"\nWalk-Forward (CatBoost) завершено за {total_time:.1f}с")

    return fold_results


def run_walk_forward_ensemble(
    daily, lstm_cols, lgbm_feature_cols,
    lstm_weight=0.5, mode="fine_tune", initial_train_size=400,
    loss="mse", huber_delta=0.3, log_transform=False,
    scaler_type="minmax", residual_correction=False, residual_alpha=0.5,
):
    """
    Walk-Forward Validation для Ensemble (LSTM + LightGBM).

    Один fold-loop: тренуємо обидві моделі, комбінуємо прогнози, потім RC на ensemble.
    Це уникає подвійної RC корекції та дозволяє adaptive weights з fold-by-fold MAPE.

    Стратегії зважування:
    - Fixed: lstm_weight = float (e.g. 0.5)
    - Adaptive ("adaptive"): inverse-error weighting з останніх 10 фолдів,
      активується з fold >= 5

    Параметри:
        daily: DataFrame з щоденними даними
        lstm_cols: колонки для LSTM (demand + selected_features + seasonal)
        lgbm_feature_cols: колонки для LightGBM (всі ознаки без date/demand)
        lstm_weight: float або "adaptive"
        mode: 'fine_tune' або 'full_retrain' (для LSTM)
        loss, huber_delta, log_transform, scaler_type: параметри LSTM
        residual_correction, residual_alpha: параметри RC (на ensemble prediction)

    Повертає:
        fold_results: список словників з результатами кожного фолду
    """
    adaptive = isinstance(lstm_weight, str) and lstm_weight == "adaptive"
    w_fixed = 0.5 if adaptive else float(lstm_weight)

    total_days = len(daily)
    window_size = settings.WINDOW_SIZE
    horizon = settings.HORIZON
    n_features_lstm = len(lstm_cols)
    valid_start_lgbm = 28  # demand_lag_28 needs 28 prior days

    # LSTM config
    lstm_config = LSTMConfig(
        window_size=window_size, horizon=horizon, n_features=n_features_lstm,
        lstm_units_1=settings.LSTM_UNITS_1, lstm_units_2=settings.LSTM_UNITS_2,
        dense_units=settings.LSTM_DENSE_UNITS, dropout_rate=settings.LSTM_DROPOUT,
        learning_rate=settings.LSTM_LEARNING_RATE, batch_size=settings.LSTM_BATCH_SIZE,
        epochs=settings.LSTM_EPOCHS, patience=settings.LSTM_PATIENCE,
        bidirectional=settings.LSTM_BIDIRECTIONAL, loss=loss, huber_delta=huber_delta,
    )

    # LightGBM config
    lgbm_config = LightGBMConfig(
        n_estimators=settings.LGBM_N_ESTIMATORS, max_depth=settings.LGBM_MAX_DEPTH,
        learning_rate=settings.LGBM_LEARNING_RATE, num_leaves=settings.LGBM_NUM_LEAVES,
        subsample=settings.LGBM_SUBSAMPLE, colsample_bytree=settings.LGBM_COLSAMPLE_BYTREE,
        min_child_samples=settings.LGBM_MIN_CHILD_SAMPLES, horizon=horizon,
    )

    fold_train_ends = list(range(initial_train_size, total_days - horizon + 1, STEP))
    n_folds = len(fold_train_ends)

    weight_label = "adaptive" if adaptive else f"{w_fixed:.2f}"
    print(f"\n{'=' * 60}")
    print(f"Walk-Forward Validation (Ensemble LSTM+LightGBM)")
    print(f"  Днів: {total_days}, Початкове вікно: {initial_train_size}")
    print(f"  Window size: {window_size}, Horizon: {horizon}")
    print(f"  LSTM Loss: {loss}" + (f" (delta={huber_delta})" if loss == "huber" else ""))
    print(f"  Scaler: {scaler_type}, Log-transform: {log_transform}")
    print(f"  Ensemble weight (LSTM): {weight_label}")
    print(f"  Residual Correction: {residual_correction}" +
          (f" (alpha={residual_alpha})" if residual_correction else ""))
    print(f"  LSTM ознак: {n_features_lstm}, LightGBM ознак: {len(lgbm_feature_cols)}")
    print(f"  Кількість фолдів: {n_folds}")
    print(f"{'=' * 60}\n")

    demand = daily["demand"].values.astype(float)
    lgbm_feature_df = daily[lgbm_feature_cols].astype(float)

    fold_results = []
    prev_lstm_model = None
    start_time = time.time()
    residual_table = defaultdict(list)

    # Для adaptive: зберігаємо per-fold MAPE кожної моделі
    ADAPTIVE_LOOKBACK = 10
    lstm_mape_history = []
    lgbm_mape_history = []

    for fold_idx, train_end in enumerate(fold_train_ends):
        fold_start = time.time()

        # === Спільне: дані фолду ===
        test_dates = daily.iloc[train_end : train_end + horizon]["date"].values
        test_actual = daily.iloc[train_end : train_end + horizon]["demand"].values.astype(float)

        if len(test_actual) < horizon:
            break

        # === LSTM prediction ===
        train_data_lstm = daily.iloc[:train_end][lstm_cols].values.astype(float)
        if log_transform:
            train_data_lstm[:, 0] = np.log1p(train_data_lstm[:, 0])

        scaler = make_scaler(scaler_type)
        train_scaled = scaler.fit_transform(train_data_lstm)
        X_all, y_all = create_sliding_windows(train_scaled, window_size, horizon)

        if len(X_all) < 20:
            print(f"  [SKIP] Fold {fold_idx}: замало вікон ({len(X_all)})")
            continue

        val_size = max(1, int(len(X_all) * 0.15))
        X_train, y_train = X_all[:-val_size], y_all[:-val_size]
        X_val, y_val = X_all[-val_size:], y_all[-val_size:]

        if mode == "full_retrain" or fold_idx == 0:
            set_seed(42)
            lstm_model = build_lstm_model(lstm_config)
            epochs = lstm_config.epochs
            patience = lstm_config.patience
        else:
            lstm_model = prev_lstm_model
            new_lr = settings.LSTM_LEARNING_RATE * FINE_TUNE_LR_FACTOR
            lstm_model.optimizer.learning_rate.assign(new_lr)
            epochs = FINE_TUNE_EPOCHS
            patience = FINE_TUNE_PATIENCE

        train_model_quiet(
            lstm_model, X_train, y_train, X_val, y_val,
            epochs=epochs, batch_size=lstm_config.batch_size, patience=patience,
        )

        test_input = train_scaled[-window_size:].reshape(1, window_size, n_features_lstm)
        pred_scaled = lstm_model.predict(test_input, verbose=0)
        pred_lstm = inverse_scale_demand(pred_scaled.flatten(), scaler, n_features_lstm)
        if log_transform:
            pred_lstm = np.expm1(pred_lstm)
        pred_lstm = np.maximum(pred_lstm, 0)

        prev_lstm_model = lstm_model

        # === LightGBM prediction ===
        train_x_end_lgbm = train_end - horizon
        if train_x_end_lgbm <= valid_start_lgbm:
            print(f"  [SKIP] Fold {fold_idx}: замало даних для LightGBM")
            continue

        X_train_lgbm = lgbm_feature_df.iloc[valid_start_lgbm:train_x_end_lgbm]
        y_train_lgbm = np.column_stack([
            demand[valid_start_lgbm + d : train_x_end_lgbm + d]
            for d in range(1, horizon + 1)
        ])

        lgbm_model = build_lightgbm_model(lgbm_config)
        lgbm_model.fit(X_train_lgbm, y_train_lgbm)

        X_test_lgbm = lgbm_feature_df.iloc[train_end - 1 : train_end]
        pred_lgbm = lgbm_model.predict(X_test_lgbm).flatten()
        pred_lgbm = np.maximum(pred_lgbm, 0)

        # === Per-model MAPE (для аналізу та adaptive weights) ===
        mape_lstm_fold = mape(test_actual, pred_lstm)
        mape_lgbm_fold = mape(test_actual, pred_lgbm)
        lstm_mape_history.append(mape_lstm_fold)
        lgbm_mape_history.append(mape_lgbm_fold)

        # === Ensemble combination ===
        if adaptive and len(lstm_mape_history) >= MIN_CORRECTION_FOLDS:
            # Inverse-error weighting з останніх ADAPTIVE_LOOKBACK фолдів
            recent_lstm = lstm_mape_history[-ADAPTIVE_LOOKBACK:]
            recent_lgbm = lgbm_mape_history[-ADAPTIVE_LOOKBACK:]
            avg_lstm = np.mean(recent_lstm)
            avg_lgbm = np.mean(recent_lgbm)
            # w_lstm = (1/mape_lstm) / (1/mape_lstm + 1/mape_lgbm)
            inv_lstm = 1.0 / max(avg_lstm, 0.01)
            inv_lgbm = 1.0 / max(avg_lgbm, 0.01)
            w = inv_lstm / (inv_lstm + inv_lgbm)
        else:
            w = w_fixed

        pred_ensemble = w * pred_lstm + (1 - w) * pred_lgbm

        # === Residual Correction на ENSEMBLE prediction ===
        pred_uncorrected = pred_ensemble.copy()
        if residual_correction and fold_idx >= MIN_CORRECTION_FOLDS:
            pred_ensemble = apply_residual_correction(
                pred_ensemble, test_dates, residual_table, residual_alpha,
            )

        # === Метрики ===
        fold_mape = mape(test_actual, pred_ensemble)
        fold_time = time.time() - fold_start

        print(
            f"  Fold {fold_idx:3d}/{n_folds}: "
            f"train={train_end:4d} days, "
            f"MAPE={fold_mape:6.2f}% "
            f"(LSTM={mape_lstm_fold:.1f}%, LGBM={mape_lgbm_fold:.1f}%, w={w:.2f}), "
            f"time={fold_time:.1f}s"
        )

        # === Накопичення залишків від НЕСКОРИГОВАНОГО ensemble ===
        if residual_correction:
            for d in range(len(test_actual)):
                date = pd.Timestamp(test_dates[d])
                season = get_season(date.month)
                is_weekend = date.dayofweek in (5, 6)
                bucket = (season, is_weekend)
                residual_table[bucket].append(
                    float(test_actual[d] - pred_uncorrected[d])
                )

        # === Збереження ===
        fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": test_dates,
            "actual": test_actual,
            "predicted": pred_ensemble,
            # Додаткові поля для аналізу (не впливають на downstream)
            "pred_lstm": pred_lstm,
            "pred_lgbm": pred_lgbm,
            "mape_lstm": mape_lstm_fold,
            "mape_lgbm": mape_lgbm_fold,
            "w_lstm": w,
        })

    total_time = time.time() - start_time
    print(f"\nWalk-Forward (Ensemble) завершено за {total_time / 60:.1f} хв")

    return fold_results


def compute_overall_metrics(fold_results, naive_fold_results=None):
    """
    Загальні метрики Walk-Forward Validation.

    Параметри:
        fold_results: результати основної моделі
        naive_fold_results: результати Seasonal Naïve (для MASE)

    Повертає:
        dict з метриками по фолдах та pooled метриками
    """
    all_mapes = [r["fold_mape"] for r in fold_results]

    # Pooled: всі прогнози разом
    all_actual = np.concatenate([r["actual"] for r in fold_results])
    all_predicted = np.concatenate([r["predicted"] for r in fold_results])
    pooled_mape_val = mape(all_actual, all_predicted)
    pooled_mae = mean_absolute_error(all_actual, all_predicted)
    pooled_rmse = np.sqrt(mean_squared_error(all_actual, all_predicted))
    pooled_wape = wape(all_actual, all_predicted)
    pooled_smape = smape(all_actual, all_predicted)

    result = {
        "n_folds": len(fold_results),
        "mean_fold_mape": float(np.mean(all_mapes)),
        "std_fold_mape": float(np.std(all_mapes)),
        "median_fold_mape": float(np.median(all_mapes)),
        "min_fold_mape": float(np.min(all_mapes)),
        "max_fold_mape": float(np.max(all_mapes)),
        "pooled_mape": float(pooled_mape_val),
        "pooled_mae": float(pooled_mae),
        "pooled_rmse": float(pooled_rmse),
        "pooled_wape": float(pooled_wape),
        "pooled_smape": float(pooled_smape),
        "total_predictions": len(all_actual),
    }

    # MASE: порівняння з Seasonal Naïve
    if naive_fold_results is not None:
        all_naive = np.concatenate([r["predicted"] for r in naive_fold_results])
        if len(all_naive) == len(all_actual):
            result["pooled_mase"] = float(mase(all_actual, all_predicted, all_naive))
        # Per-fold MASE
        fold_mases = []
        for r, rn in zip(fold_results, naive_fold_results):
            fold_mases.append(mase(r["actual"], r["predicted"], rn["predicted"]))
        result["mean_fold_mase"] = float(np.mean(fold_mases))
        result["std_fold_mase"] = float(np.std(fold_mases))

    return result


def diebold_mariano_test(fold_results_1, fold_results_2, model_name_1="Model1", model_name_2="Model2"):
    """
    Diebold-Mariano тест для порівняння прогнозів двох моделей.

    H0: моделі мають однакову точність
    H1: моделі мають різну точність

    Використовує абсолютні помилки (MAE-based).
    Повертає DM-статистику та p-value.
    """
    from scipy import stats

    errors_1 = np.concatenate([
        np.abs(r["actual"] - r["predicted"]) for r in fold_results_1
    ])
    errors_2 = np.concatenate([
        np.abs(r["actual"] - r["predicted"]) for r in fold_results_2
    ])

    if len(errors_1) != len(errors_2):
        print(f"  [WARN] DM тест: різна кількість прогнозів ({len(errors_1)} vs {len(errors_2)})")
        return None

    # d_t = e1^2 - e2^2 (різниця квадратів помилок)
    d = errors_1 ** 2 - errors_2 ** 2
    n = len(d)

    # Автокореляція для horizon > 1 (Newey-West style)
    horizon = settings.HORIZON
    mean_d = np.mean(d)

    # Variance з HAC (Heteroskedasticity and Autocorrelation Consistent)
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0
    for h in range(1, horizon):
        gamma_h = np.sum((d[h:] - mean_d) * (d[:-h] - mean_d)) / (n - 1)
        gamma_sum += 2 * gamma_h

    var_d = (gamma_0 + gamma_sum) / n
    if var_d <= 0:
        return None

    dm_stat = mean_d / np.sqrt(var_d)
    p_value = 2 * (1 - stats.t.cdf(np.abs(dm_stat), df=n - 1))

    sig = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.10 else "ns"
    direction = model_name_2 if mean_d > 0 else model_name_1
    print(f"\n  Diebold-Mariano тест: {model_name_1} vs {model_name_2}")
    print(f"    DM-статистика: {dm_stat:.4f}")
    print(f"    p-value:       {p_value:.4f} ({sig})")
    print(f"    Краща модель:  {direction}")

    return {
        "model_1": model_name_1,
        "model_2": model_name_2,
        "dm_statistic": float(dm_stat),
        "p_value": float(p_value),
        "significance": sig,
        "better_model": direction,
    }


def segment_analysis(fold_results):
    """
    Сегментний аналіз результатів Walk-Forward Validation.

    Сегменти:
    1. Будні vs Вихідні
    2. Високий vs Низький сезон
    3. День прогнозу (1-7) — позиція у 7-денному горизонті

    Повертає:
        segments: dict з MAPE по сегментах
        predictions_df: DataFrame з усіма прогнозами
    """
    rows = []
    for r in fold_results:
        for day_idx in range(len(r["actual"])):
            date = pd.Timestamp(r["dates"][day_idx])
            rows.append({
                "fold": r["fold"],
                "date": date,
                "day_of_week": date.dayofweek,
                "month": date.month,
                "is_weekend": 1 if date.dayofweek in [5, 6] else 0,
                "is_high_season": 1 if date.month in [6, 7, 8, 12] else 0,
                "forecast_day": day_idx + 1,
                "actual": r["actual"][day_idx],
                "predicted": r["predicted"][day_idx],
            })

    df = pd.DataFrame(rows)
    df["abs_pct_error"] = np.where(
        df["actual"] != 0,
        np.abs((df["actual"] - df["predicted"]) / df["actual"]) * 100,
        np.nan,
    )

    segments = {}

    # 1. Будні vs Вихідні
    weekday_errors = df.loc[df["is_weekend"] == 0, "abs_pct_error"].dropna()
    weekend_errors = df.loc[df["is_weekend"] == 1, "abs_pct_error"].dropna()
    segments["weekday_vs_weekend"] = {
        "Будні": {"count": int((df["is_weekend"] == 0).sum()), "mape": float(weekday_errors.mean())},
        "Вихідні": {"count": int((df["is_weekend"] == 1).sum()), "mape": float(weekend_errors.mean())},
    }

    # 2. Високий vs Низький сезон
    high_errors = df.loc[df["is_high_season"] == 1, "abs_pct_error"].dropna()
    low_errors = df.loc[df["is_high_season"] == 0, "abs_pct_error"].dropna()
    segments["season"] = {
        "Високий сезон": {"count": int((df["is_high_season"] == 1).sum()), "mape": float(high_errors.mean())},
        "Низький сезон": {"count": int((df["is_high_season"] == 0).sum()), "mape": float(low_errors.mean())},
    }

    # 3. День прогнозу (1-7)
    forecast_day_segments = {}
    for day in range(1, 8):
        mask = df["forecast_day"] == day
        day_errors = df.loc[mask, "abs_pct_error"].dropna()
        forecast_day_segments[f"День {day}"] = {
            "count": int(mask.sum()),
            "mape": float(day_errors.mean()) if len(day_errors) > 0 else float("nan"),
        }
    segments["forecast_day"] = forecast_day_segments

    return segments, df


def print_results(metrics, segments):
    """Виведення результатів у консоль."""
    print(f"\n{'=' * 60}")
    print("ЗАГАЛЬНІ РЕЗУЛЬТАТИ WALK-FORWARD VALIDATION")
    print(f"{'=' * 60}")
    print(f"  Фолдів:                          {metrics['n_folds']}")
    print(f"  Середній MAPE (по фолдах):       {metrics['mean_fold_mape']:.2f}% ± {metrics['std_fold_mape']:.2f}%")
    print(f"  Медіанний MAPE:                  {metrics['median_fold_mape']:.2f}%")
    print(f"  Min / Max MAPE:                  {metrics['min_fold_mape']:.2f}% / {metrics['max_fold_mape']:.2f}%")
    print(f"  Pooled MAPE (всі разом):         {metrics['pooled_mape']:.2f}%")
    print(f"  Pooled MAE:                      {metrics['pooled_mae']:.2f}")
    print(f"  Pooled RMSE:                     {metrics['pooled_rmse']:.2f}")
    if "pooled_mase" in metrics:
        print(f"  Pooled MASE (vs Naïve):          {metrics['pooled_mase']:.4f}")
        print(f"  Mean Fold MASE:                  {metrics['mean_fold_mase']:.4f} ± {metrics['std_fold_mase']:.4f}")
    print(f"  Всього прогнозів:                {metrics['total_predictions']}")

    print(f"\n{'=' * 60}")
    print("СЕГМЕНТНИЙ АНАЛІЗ")
    print(f"{'=' * 60}")

    segment_titles = {
        "weekday_vs_weekend": "Будні vs Вихідні",
        "season": "Сезон",
        "forecast_day": "День прогнозу (1-7)",
    }

    for seg_name, seg_data in segments.items():
        title = segment_titles.get(seg_name, seg_name)
        print(f"\n  --- {title} ---")
        print(f"  {'Сегмент':<20} {'N':>6} {'MAPE':>10}")
        print(f"  {'-' * 36}")

        for label, data in seg_data.items():
            mape_val = data["mape"]
            mape_str = f"{mape_val:.2f}%" if not np.isnan(mape_val) else "N/A"
            print(f"  {label:<20} {data['count']:>6} {mape_str:>10}")


def save_results(fold_results, metrics, segments, predictions_df, mode,
                 initial_train_size=400, n_features=13,
                 loss="mse", huber_delta=0.3, log_transform=False,
                 season_features="none", scaler_type="minmax",
                 residual_correction=False, residual_alpha=0.5,
                 model_type="lstm", ensemble_weight=None,
                 hotel_type="combined"):
    """Збереження результатів у файли."""
    results_dir = settings.MODELS_DIR / "walk_forward"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Суфікс для унікальних імен файлів з різними конфігураціями
    suffix = f"{model_type}_{mode}" if model_type != "lstm" else mode
    if hotel_type != "combined":
        suffix += f"_{hotel_type}"
    if model_type == "ensemble" and ensemble_weight is not None:
        suffix += f"_w{ensemble_weight}"
    if season_features != "none":
        suffix += f"_{season_features}"
    if loss != "mse":
        suffix += f"_{loss}"
    if scaler_type != "minmax":
        suffix += f"_{scaler_type}"
    if residual_correction:
        suffix += "_rc"
    if log_transform:
        suffix += "_log"

    # 1. Fold results (CSV)
    fold_summary = [
        {
            "fold": r["fold"],
            "train_end": r["train_end"],
            "fold_mape": r["fold_mape"],
            "pred_start_date": str(r["dates"][0]),
            "pred_end_date": str(r["dates"][-1]),
        }
        for r in fold_results
    ]
    pd.DataFrame(fold_summary).to_csv(
        results_dir / f"fold_results_{suffix}.csv", index=False
    )

    # 2. All predictions (CSV)
    predictions_df.to_csv(
        results_dir / f"predictions_{suffix}.csv", index=False
    )

    # 3. Summary (JSON)
    config_dict = {
        "model_type": model_type,
        "hotel_type": hotel_type,
        "initial_train_size": initial_train_size,
        "step": STEP,
        "horizon": settings.HORIZON,
        "n_features": n_features,
        "season_features": season_features,
        "residual_correction": residual_correction,
        "residual_alpha": residual_alpha if residual_correction else None,
    }

    if model_type == "lstm":
        config_dict.update({
            "window_size": settings.WINDOW_SIZE,
            "lstm_units_1": settings.LSTM_UNITS_1,
            "lstm_units_2": settings.LSTM_UNITS_2,
            "dropout": settings.LSTM_DROPOUT,
            "learning_rate": settings.LSTM_LEARNING_RATE,
            "bidirectional": settings.LSTM_BIDIRECTIONAL,
            "loss": loss,
            "huber_delta": huber_delta if loss == "huber" else None,
            "log_transform": log_transform,
            "scaler_type": scaler_type,
        })
    elif model_type == "lightgbm":
        config_dict.update({
            "lgbm_n_estimators": settings.LGBM_N_ESTIMATORS,
            "lgbm_max_depth": settings.LGBM_MAX_DEPTH,
            "lgbm_learning_rate": settings.LGBM_LEARNING_RATE,
            "lgbm_num_leaves": settings.LGBM_NUM_LEAVES,
            "lgbm_subsample": settings.LGBM_SUBSAMPLE,
            "lgbm_colsample_bytree": settings.LGBM_COLSAMPLE_BYTREE,
            "lgbm_min_child_samples": settings.LGBM_MIN_CHILD_SAMPLES,
        })
    elif model_type == "ensemble":
        config_dict.update({
            "ensemble_weight": ensemble_weight,
            # LSTM params
            "window_size": settings.WINDOW_SIZE,
            "lstm_units_1": settings.LSTM_UNITS_1,
            "lstm_units_2": settings.LSTM_UNITS_2,
            "dropout": settings.LSTM_DROPOUT,
            "lstm_learning_rate": settings.LSTM_LEARNING_RATE,
            "loss": loss,
            "huber_delta": huber_delta if loss == "huber" else None,
            "log_transform": log_transform,
            "scaler_type": scaler_type,
            # LightGBM params
            "lgbm_n_estimators": settings.LGBM_N_ESTIMATORS,
            "lgbm_max_depth": settings.LGBM_MAX_DEPTH,
            "lgbm_learning_rate": settings.LGBM_LEARNING_RATE,
            "lgbm_num_leaves": settings.LGBM_NUM_LEAVES,
        })

    summary = {
        "mode": mode,
        "metrics": metrics,
        "segments": {},
        "config": config_dict,
    }

    for seg_name, seg_data in segments.items():
        summary["segments"][seg_name] = {}
        for label, data in seg_data.items():
            summary["segments"][seg_name][label] = {
                k: (None if isinstance(v, float) and np.isnan(v) else v)
                for k, v in data.items()
            }

    with open(results_dir / f"summary_{suffix}.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 4. Ensemble details (per-fold per-model MAPE та ваги)
    if model_type == "ensemble":
        ensemble_details = [
            {
                "fold": r["fold"],
                "train_end": r["train_end"],
                "mape_ensemble": r["fold_mape"],
                "mape_lstm": r.get("mape_lstm"),
                "mape_lgbm": r.get("mape_lgbm"),
                "w_lstm": r.get("w_lstm"),
                "pred_start_date": str(r["dates"][0]),
                "pred_end_date": str(r["dates"][-1]),
            }
            for r in fold_results
        ]
        pd.DataFrame(ensemble_details).to_csv(
            results_dir / f"ensemble_details_{suffix}.csv", index=False
        )

    print(f"\nРезультати збережено до: {results_dir}")
    return results_dir


def main():
    parser = argparse.ArgumentParser(
        description="Walk-Forward Validation для моделей прогнозування попиту"
    )
    parser.add_argument(
        "--model",
        choices=["lstm", "lightgbm", "ensemble", "naive", "sarimax", "tft"],
        default="lstm",
        help="Тип моделі: lstm, lightgbm, ensemble, naive, sarimax, tft (Temporal Fusion Transformer)",
    )
    parser.add_argument(
        "--ensemble-weight",
        type=str,
        default="0.5",
        help="Вага LSTM у ensemble: float (e.g. 0.5) або 'adaptive' (inverse-error weighting)",
    )
    parser.add_argument(
        "--mode",
        choices=["fine_tune", "full_retrain"],
        default="fine_tune",
        help="Режим навчання LSTM: fine_tune (швидкий) або full_retrain (повний)",
    )
    parser.add_argument(
        "--initial-train",
        type=int,
        default=INITIAL_TRAIN_SIZE,
        help=f"Початковий розмір тренувального набору (default: {INITIAL_TRAIN_SIZE})",
    )
    parser.add_argument(
        "--loss",
        choices=["mse", "huber", "mae"],
        default="mse",
        help="Функція втрат: mse (default), huber, mae",
    )
    parser.add_argument(
        "--huber-delta",
        type=float,
        default=0.3,
        help="Delta для Huber loss (default: 0.3)",
    )
    parser.add_argument(
        "--log-transform",
        action="store_true",
        help="Застосувати log1p до demand перед масштабуванням (зменшує гетероскедастичність)",
    )
    parser.add_argument(
        "--season-features",
        choices=["none", "all", "holidays", "fourier"],
        default="none",
        help="Підмножина сезонних ознак для force-include: none, all, holidays, fourier",
    )
    parser.add_argument(
        "--scaler",
        choices=["minmax", "robust"],
        default="minmax",
        help="Тип scaler: minmax (default) або robust (RobustScaler, стійкий до outliers)",
    )
    parser.add_argument(
        "--residual-correction",
        action="store_true",
        help="Увімкнути Residual Correction (корекція на медіану залишків по season×weekend бакетах)",
    )
    parser.add_argument(
        "--residual-alpha",
        type=float,
        default=0.5,
        help="Коефіцієнт згладжування Residual Correction (default: 0.5)",
    )
    parser.add_argument(
        "--hotel-type",
        choices=["city", "resort", "combined"],
        default="combined",
        help="Тип готелю: city (City Hotel), resort (Resort Hotel), combined (обидва, default)",
    )
    parser.add_argument(
        "--external-features",
        action="store_true",
        help="Додати зовнішні ознаки (погода, Google Trends, свята сусідніх країн)",
    )
    parser.add_argument(
        "--lgbm-objective",
        choices=["regression", "mape"],
        default="regression",
        help="Objective для LightGBM: regression (MSE, default) або mape",
    )
    args = parser.parse_args()

    initial_train = args.initial_train
    season_features = args.season_features
    model_type = args.model

    # Маппінг hotel_type CLI -> значення для aggregate_to_daily
    hotel_type_map = {"city": "City Hotel", "resort": "Resort Hotel", "combined": None}
    hotel_type = hotel_type_map[args.hotel_type]

    # MLflow: вимкнути keras autolog (занадто багато фолдів)
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
    mlflow.keras.autolog(disable=True)

    # Парсинг ensemble weight
    ensemble_weight_str = args.ensemble_weight
    if ensemble_weight_str == "adaptive":
        ensemble_weight = "adaptive"
    else:
        ensemble_weight = float(ensemble_weight_str)

    run_name = f"walk-forward-{model_type}"
    if hotel_type:
        run_name += f"-{args.hotel_type}"
    if model_type in ("lstm", "ensemble"):
        run_name += f"-{args.mode}"
    if season_features != "none":
        run_name += f"-{season_features}"
    if model_type in ("lstm", "ensemble"):
        if args.loss != "mse":
            run_name += f"-{args.loss}"
        if args.scaler != "minmax":
            run_name += f"-{args.scaler}"
    if model_type == "ensemble":
        run_name += f"-w{ensemble_weight_str}"
    if args.residual_correction:
        run_name += "-rc"
    if model_type in ("lstm", "ensemble") and args.log_transform:
        run_name += "-log"

    with mlflow.start_run(run_name=run_name):
        # === Підготовка даних ===
        daily, lstm_cols, selected_features = prepare_data(
            season_features=season_features,
            hotel_type=hotel_type,
            use_external_features=args.external_features,
        )

        mlflow.log_param("model_type", model_type)
        mlflow.log_param("hotel_type", args.hotel_type)
        mlflow.log_param("wf_mode", args.mode)
        mlflow.log_param("wf_initial_train_size", initial_train)
        mlflow.log_param("wf_step", STEP)
        mlflow.log_param("horizon", settings.HORIZON)
        mlflow.log_param("selected_features", str(selected_features))
        mlflow.log_param("season_features", season_features)
        mlflow.log_param("residual_correction", args.residual_correction)
        mlflow.log_param("residual_alpha", args.residual_alpha)

        if model_type == "lstm":
            mlflow.log_param("window_size", settings.WINDOW_SIZE)
            mlflow.log_param("lstm_cols", str(lstm_cols))
            mlflow.log_param("loss", args.loss)
            mlflow.log_param("huber_delta", args.huber_delta)
            mlflow.log_param("log_transform", args.log_transform)
            mlflow.log_param("scaler_type", args.scaler)
        elif model_type == "lightgbm":
            feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
            mlflow.log_param("n_features", len(feature_cols))
            mlflow.log_param("lgbm_n_estimators", settings.LGBM_N_ESTIMATORS)
            mlflow.log_param("lgbm_max_depth", settings.LGBM_MAX_DEPTH)
            mlflow.log_param("lgbm_learning_rate", settings.LGBM_LEARNING_RATE)
            mlflow.log_param("lgbm_num_leaves", settings.LGBM_NUM_LEAVES)
        elif model_type == "ensemble":
            feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
            mlflow.log_param("ensemble_weight", ensemble_weight_str)
            mlflow.log_param("window_size", settings.WINDOW_SIZE)
            mlflow.log_param("lstm_cols", str(lstm_cols))
            mlflow.log_param("loss", args.loss)
            mlflow.log_param("huber_delta", args.huber_delta)
            mlflow.log_param("log_transform", args.log_transform)
            mlflow.log_param("scaler_type", args.scaler)
            mlflow.log_param("n_lgbm_features", len(feature_cols))
            mlflow.log_param("lgbm_n_estimators", settings.LGBM_N_ESTIMATORS)
            mlflow.log_param("lgbm_max_depth", settings.LGBM_MAX_DEPTH)

        # === Seasonal Naïve baseline (для MASE) ===
        naive_fold_results = run_walk_forward_naive(
            daily, initial_train_size=initial_train,
        )

        # === Walk-Forward Validation ===
        if model_type == "naive":
            fold_results = naive_fold_results
        elif model_type == "sarimax":
            fold_results = run_walk_forward_sarimax(
                daily, initial_train_size=initial_train,
            )
        elif model_type == "tft":
            fold_results = run_walk_forward_tft(
                daily, initial_train_size=initial_train,
            )
        elif model_type == "lstm":
            fold_results = run_walk_forward(
                daily, lstm_cols, mode=args.mode,
                initial_train_size=initial_train,
                loss=args.loss, huber_delta=args.huber_delta,
                log_transform=args.log_transform,
                scaler_type=args.scaler,
                residual_correction=args.residual_correction,
                residual_alpha=args.residual_alpha,
            )
        elif model_type == "lightgbm":
            feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
            fold_results = run_walk_forward_lgbm(
                daily, feature_cols,
                initial_train_size=initial_train,
                residual_correction=args.residual_correction,
                residual_alpha=args.residual_alpha,
                objective=args.lgbm_objective,
            )
        elif model_type == "ensemble":
            feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
            fold_results = run_walk_forward_ensemble(
                daily, lstm_cols, lgbm_feature_cols=feature_cols,
                lstm_weight=ensemble_weight,
                mode=args.mode,
                initial_train_size=initial_train,
                loss=args.loss, huber_delta=args.huber_delta,
                log_transform=args.log_transform,
                scaler_type=args.scaler,
                residual_correction=args.residual_correction,
                residual_alpha=args.residual_alpha,
            )

        if not fold_results:
            print("Жодного фолду не виконано. Перевірте параметри.")
            return

        # === Загальні метрики (з MASE якщо naive доступний) ===
        naive_for_mase = naive_fold_results if model_type != "naive" else None
        metrics = compute_overall_metrics(fold_results, naive_fold_results=naive_for_mase)

        # === Сегментний аналіз ===
        segments, predictions_df = segment_analysis(fold_results)

        # === Вивід результатів ===
        print_results(metrics, segments)

        # === MLflow логування ===
        mlflow_metrics = {
            "wf_mean_mape": metrics["mean_fold_mape"],
            "wf_std_mape": metrics["std_fold_mape"],
            "wf_median_mape": metrics["median_fold_mape"],
            "wf_min_mape": metrics["min_fold_mape"],
            "wf_max_mape": metrics["max_fold_mape"],
            "wf_pooled_mape": metrics["pooled_mape"],
            "wf_pooled_mae": metrics["pooled_mae"],
            "wf_pooled_rmse": metrics["pooled_rmse"],
            "wf_n_folds": metrics["n_folds"],
        }
        if "pooled_mase" in metrics:
            mlflow_metrics["wf_pooled_mase"] = metrics["pooled_mase"]
            mlflow_metrics["wf_mean_mase"] = metrics["mean_fold_mase"]
        mlflow.log_metrics(mlflow_metrics)

        for seg_name, seg_data in segments.items():
            for label, data in seg_data.items():
                clean_label = label.replace(" ", "_").replace("(", "").replace(")", "")
                metric_key = f"seg_{seg_name}_{clean_label}_mape"
                if not np.isnan(data["mape"]):
                    mlflow.log_metric(metric_key, data["mape"])

        # === Збереження у файли ===
        if model_type == "lightgbm":
            n_feats = len(feature_cols)
        elif model_type == "ensemble":
            n_feats = len(lstm_cols)
        elif model_type in ("naive", "sarimax", "tft"):
            n_feats = 0
        else:
            n_feats = len(lstm_cols)

        results_dir = save_results(
            fold_results, metrics, segments, predictions_df, args.mode,
            initial_train_size=initial_train, n_features=n_feats,
            loss=args.loss, huber_delta=args.huber_delta,
            log_transform=args.log_transform,
            season_features=season_features,
            scaler_type=args.scaler,
            residual_correction=args.residual_correction,
            residual_alpha=args.residual_alpha,
            model_type=model_type,
            ensemble_weight=ensemble_weight_str if model_type == "ensemble" else None,
            hotel_type=args.hotel_type,
        )
        mlflow.log_artifact(str(results_dir))

        print(f"MLflow tracking URI: {settings.MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    main()
