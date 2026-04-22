"""
Тренування MPT6 Ensemble на повному датасеті.

Зберігає всі 6 моделей + ваги + scaler до models/ensemble/
для використання у production API.

Запуск:
    python scripts/train_ensemble.py
    python scripts/train_ensemble.py --with-otb
    python scripts/train_ensemble.py --hotel-type "City Hotel"
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.config import settings
from src.data.feature_engineering import create_features
from src.data.loader import load_raw_data
from src.data.preprocessing import clean_data
from src.data.time_series import aggregate_to_daily, create_sliding_windows
from src.features.selection import select_features_rf
from src.models.lightgbm_model import LightGBMConfig, build_lightgbm_model
from src.models.catboost_model import CatBoostConfig, build_catboost_model
from src.models.lstm_model import LSTMConfig, build_lstm_model, train_lstm

# === Константи ===
VALID_START = 28  # demand_lag_28 потребує 28 днів


def prepare_full_data(hotel_type=None, use_external=True, use_otb=False):
    """Підготовка даних (аналогічно walk_forward_validation.prepare_data)."""
    import mlflow
    mlflow.set_tracking_uri("sqlite:///./mlruns_train_ensemble.db")
    mlflow.set_experiment("train-ensemble")

    with mlflow.start_run(run_name="prepare_data"):
        print("=" * 60)
        print("Підготовка даних...")

        df_raw = load_raw_data()
        df_clean = clean_data(df_raw)
        df_features = create_features(df_clean)
        daily = aggregate_to_daily(df_features, hotel_type=hotel_type)

        if use_external:
            from src.data.external_features import load_external_features
            external = load_external_features(
                daily["date"].min(), daily["date"].max(), hotel_type=hotel_type,
            )
            daily = daily.merge(external, on="date", how="left")
            for col in external.columns:
                if col != "date":
                    daily[col] = daily[col].ffill().bfill().fillna(0)
            print(f"  Зовнішніх ознак: {len(external.columns) - 1}")

        if use_otb:
            from src.data.otb_features import compute_otb_features
            otb = compute_otb_features(daily["date"], hotel_type=hotel_type)
            daily = daily.merge(otb, on="date", how="left")
            for col in otb.columns:
                if col != "date":
                    daily[col] = daily[col].fillna(0)
            print(f"  OTB ознак: {len(otb.columns) - 1}")

        print(f"  Днів: {len(daily)}, Діапазон: {daily['date'].min()} -- {daily['date'].max()}")

        # RF Feature Selection
        feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
        X_rf = daily[feature_cols].fillna(0)
        y_rf = daily["demand"]
        max_feats = min(settings.RF_MAX_FEATURES, len(feature_cols))
        selected_features, _, _ = select_features_rf(X_rf, y_rf, max_features=max_feats)
        print(f"  RF відібрано ({len(selected_features)}): {selected_features}")

        lstm_cols = ["demand"] + selected_features

        # Force-include holiday features
        for feat in ["is_holiday", "days_to_next_holiday", "days_after_holiday"]:
            if feat not in lstm_cols and feat in daily.columns:
                lstm_cols.append(feat)

    return daily, lstm_cols, selected_features, feature_cols


def train_sarimax(daily):
    """Тренування SARIMAX на повному датасеті, зберігаємо параметри."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    print("\n[1/6] SARIMAX...")
    demand = daily["demand"].values.astype(float)
    exog_cols = ["is_holiday", "days_to_next_holiday", "days_after_holiday"]
    available_exog = [c for c in exog_cols if c in daily.columns]
    exog = daily[available_exog].values.astype(float) if available_exog else None

    order = (1, 1, 1)
    seasonal_order = (1, 1, 1, 7)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            demand,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=200)

    params = {
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "exog_cols": available_exog,
        "aic": float(result.aic),
        "n_observations": len(demand),
    }
    print(f"  AIC: {result.aic:.1f}, params: {len(result.params)}")
    return params


def train_ets(daily):
    """Тренування ETS на повному датасеті."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    print("\n[2/6] ETS (Holt-Winters)...")
    demand = daily["demand"].values.astype(float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            demand,
            seasonal_periods=7,
            trend="add",
            seasonal="add",
            damped_trend=True,
            initialization_method="estimated",
        )
        result = model.fit(optimized=True)

    params = {
        "seasonal_periods": 7,
        "trend": "add",
        "seasonal": "add",
        "damped_trend": True,
        "aic": float(result.aic),
        "n_observations": len(demand),
    }
    print(f"  AIC: {result.aic:.1f}")
    return params


def train_lightgbm(daily, feature_cols, horizon=7):
    """Тренування LightGBM MultiOutput на повному датасеті."""
    from src.models.lightgbm_model import prepare_tabular_data

    print("\n[3/6] LightGBM...")
    config = LightGBMConfig(
        n_estimators=settings.LGBM_N_ESTIMATORS,
        max_depth=settings.LGBM_MAX_DEPTH,
        learning_rate=settings.LGBM_LEARNING_RATE,
        num_leaves=settings.LGBM_NUM_LEAVES,
        subsample=settings.LGBM_SUBSAMPLE,
        colsample_bytree=settings.LGBM_COLSAMPLE_BYTREE,
        min_child_samples=settings.LGBM_MIN_CHILD_SAMPLES,
        horizon=horizon,
        objective="mape",
    )
    X, y, _ = prepare_tabular_data(daily, feature_cols, horizon)
    model = build_lightgbm_model(config)
    model.fit(X, y)
    print(f"  Samples: {len(X)}, Features: {X.shape[1]}, Outputs: {y.shape[1]}")
    return model


def train_catboost(daily, feature_cols, horizon=7):
    """Тренування CatBoost MultiOutput на повному датасеті."""
    from src.models.lightgbm_model import prepare_tabular_data

    print("\n[4/6] CatBoost...")
    config = CatBoostConfig(horizon=horizon, loss_function="RMSE")
    X, y, _ = prepare_tabular_data(daily, feature_cols, horizon)
    model = build_catboost_model(config)
    model.fit(X, y)
    print(f"  Samples: {len(X)}, Features: {X.shape[1]}, Outputs: {y.shape[1]}")
    return model


def train_lstm_model(daily, lstm_cols, horizon=7):
    """Тренування LSTM на повному датасеті."""
    print("\n[5/6] LSTM...")
    window_size = settings.WINDOW_SIZE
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
        loss="huber",
        huber_delta=settings.LSTM_HUBER_DELTA,
    )

    # Scaler
    data = daily[lstm_cols].values.astype(float)
    scaler = RobustScaler()
    data_scaled = scaler.fit_transform(data)

    # Sliding windows
    X, y = create_sliding_windows(data_scaled, window_size, horizon)
    print(f"  Windows: {len(X)}, Features: {n_features}")

    # Train/val split (85/15)
    val_size = max(1, int(len(X) * 0.15))
    X_train, y_train = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]

    import tensorflow as tf
    tf.random.set_seed(42)
    np.random.seed(42)

    model = build_lstm_model(config)

    import mlflow
    mlflow.set_tracking_uri("sqlite:///./mlruns_train_ensemble.db")
    mlflow.set_experiment("train-ensemble")

    with mlflow.start_run(run_name="lstm_training"):
        train_lstm(model, X_train, y_train, X_val, y_val, config)

    return model, scaler


def train_stl_lgbm(daily, feature_cols, horizon=7):
    """Тренування STL + LightGBM на повному датасеті."""
    from statsmodels.tsa.seasonal import STL

    print("\n[6/6] STL + LightGBM...")
    demand = daily["demand"].values.astype(float)

    # STL декомпозиція
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stl = STL(demand, period=7, robust=True)
        stl_result = stl.fit()
        seasonal = stl_result.seasonal
        deseasonalized = demand - seasonal

    seasonal_week = seasonal[-7:]  # Зберігаємо тижневий паттерн

    # LightGBM на десезоналізованому ряді
    config = LightGBMConfig(
        n_estimators=settings.LGBM_N_ESTIMATORS,
        max_depth=settings.LGBM_MAX_DEPTH,
        learning_rate=settings.LGBM_LEARNING_RATE,
        num_leaves=settings.LGBM_NUM_LEAVES,
        subsample=settings.LGBM_SUBSAMPLE,
        colsample_bytree=settings.LGBM_COLSAMPLE_BYTREE,
        min_child_samples=settings.LGBM_MIN_CHILD_SAMPLES,
        horizon=horizon,
        objective="mape",
    )

    train_end = len(daily) - horizon
    X = daily[feature_cols].iloc[VALID_START:train_end].values.astype(float)
    y = np.column_stack([
        deseasonalized[VALID_START + d : train_end + d]
        for d in range(1, horizon + 1)
    ])

    model = build_lightgbm_model(config)
    model.fit(X, y)
    print(f"  Samples: {len(X)}, Seasonal pattern: {seasonal_week.round(1).tolist()}")

    return model, seasonal_week


def load_mpt_weights():
    """Зчитує MPT ваги з результатів walk-forward validation."""
    # Tier 2 (no OTB): з advanced_comparison_report_v3.json
    v3_path = settings.MODELS_DIR / "walk_forward" / "advanced_comparison_report_v3.json"
    tier2_weights = {
        "SARIMAX": 0.105, "ETS": 0.122, "LightGBM": 0.001,
        "CatBoost": 0.302, "LSTM+RC": 0.263, "STL+LightGBM": 0.207,
    }
    if v3_path.exists():
        with open(v3_path) as f:
            v3 = json.load(f)
        if "mpt6_avg_weights" in v3:
            tier2_weights = v3["mpt6_avg_weights"]
            print(f"  Tier 2 ваги з {v3_path.name}")

    # Tier 1 (OTB): з phase_d_results.json per-horizon weights (average)
    pd_path = settings.MODELS_DIR / "walk_forward" / "phase_d_results.json"
    tier1_weights = {
        "SARIMAX": 0.0, "ETS": 0.008, "LightGBM": 0.311,
        "CatBoost": 0.675, "LSTM+RC": 0.0, "STL+LightGBM": 0.006,
    }
    if pd_path.exists():
        with open(pd_path) as f:
            pd_data = json.load(f)
        if "per_horizon_weights" in pd_data:
            ph = pd_data["per_horizon_weights"]
            model_names = list(ph["0"].keys())
            tier1_weights = {}
            for name in model_names:
                tier1_weights[name] = float(
                    np.mean([ph[str(i)][name] for i in range(7)])
                )
            print(f"  Tier 1 ваги з {pd_path.name} (avg per-horizon)")

    return tier1_weights, tier2_weights


def main():
    parser = argparse.ArgumentParser(description="Train MPT6 Ensemble")
    parser.add_argument("--with-otb", action="store_true", help="Include OTB features")
    parser.add_argument("--hotel-type", default=None, help="Hotel type filter")
    parser.add_argument("--horizon", type=int, default=7, help="Forecast horizon")
    args = parser.parse_args()

    start = time.time()
    print("=" * 70)
    print("ТРЕНУВАННЯ MPT6 ENSEMBLE")
    print(f"  OTB: {args.with_otb}, Hotel: {args.hotel_type or 'Combined'}")
    print(f"  Horizon: {args.horizon}")
    print("=" * 70)

    # 1. Підготовка даних
    daily, lstm_cols, selected_features, feature_cols = prepare_full_data(
        hotel_type=args.hotel_type,
        use_external=True,
        use_otb=args.with_otb,
    )

    # 2. Тренування всіх 6 моделей
    sarimax_params = train_sarimax(daily)
    ets_params = train_ets(daily)
    lgbm_model = train_lightgbm(daily, feature_cols, args.horizon)
    catboost_model = train_catboost(daily, feature_cols, args.horizon)
    lstm_model, scaler = train_lstm_model(daily, lstm_cols, args.horizon)
    stl_lgbm_model, stl_seasonal = train_stl_lgbm(daily, feature_cols, args.horizon)

    # 3. MPT ваги
    print("\n[Weights] Завантаження MPT ваг...")
    tier1_weights, tier2_weights = load_mpt_weights()
    print(f"  Tier 1: {tier1_weights}")
    print(f"  Tier 2: {tier2_weights}")

    # 4. Conformal prediction interval widths (for confidence intervals)
    cp_info = {}
    v3_path = settings.MODELS_DIR / "walk_forward" / "advanced_comparison_report_v3.json"
    if v3_path.exists():
        with open(v3_path) as f:
            v3 = json.load(f)
        if "conformal_prediction" in v3:
            cp_90 = v3["conformal_prediction"].get("90%", {})
            cp_info = {
                "avg_width": cp_90.get("standard", {}).get("avg_interval_width", None),
                "coverage": cp_90.get("standard", {}).get("empirical_coverage", None),
            }

    # 5. Збереження артефактів
    ensemble_dir = settings.MODELS_DIR / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)

    # Metadata
    metadata = {
        "version": "3.0.0",
        "tier1": {
            "weights": tier1_weights,
            "mape": 6.12,
            "uses_otb": True,
            "confidence_interval": cp_info,
        },
        "tier2": {
            "weights": tier2_weights,
            "mape": 19.01,
            "uses_otb": False,
            "confidence_interval": cp_info,
        },
        "lstm_cols": lstm_cols,
        "tabular_feature_cols": feature_cols,
        "selected_features": selected_features,
        "window_size": settings.WINDOW_SIZE,
        "horizon": args.horizon,
        "n_features": len(lstm_cols),
        "hotel_type": args.hotel_type,
        "otb_trained": args.with_otb,
        "model_count": 6,
        "model_names": [
            "SARIMAX", "ETS", "LightGBM", "CatBoost", "LSTM+RC", "STL+LightGBM"
        ],
    }
    with open(ensemble_dir / "ensemble_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

    # SARIMAX params
    with open(ensemble_dir / "sarimax_params.json", "w") as f:
        json.dump(sarimax_params, f, indent=2)

    # ETS params
    with open(ensemble_dir / "ets_params.json", "w") as f:
        json.dump(ets_params, f, indent=2)

    # LightGBM
    joblib.dump(lgbm_model, ensemble_dir / "lightgbm_model.joblib")

    # CatBoost
    joblib.dump(catboost_model, ensemble_dir / "catboost_model.joblib")

    # LSTM
    lstm_model.save(str(ensemble_dir / "lstm_model.keras"))

    # STL + LightGBM
    joblib.dump(stl_lgbm_model, ensemble_dir / "stl_lgbm_model.joblib")
    np.save(ensemble_dir / "stl_seasonal.npy", stl_seasonal)

    # Scaler
    joblib.dump(scaler, ensemble_dir / "scaler.joblib")

    # Зберігаємо також daily для API (щоб мати historical data)
    daily_path = settings.PROCESSED_DIR / "time_series_daily.parquet"
    daily.to_parquet(daily_path, index=False)
    print(f"\n  Daily data збережено: {daily_path}")

    total_time = time.time() - start
    print(f"\n{'=' * 70}")
    print(f"ENSEMBLE ЗБЕРЕЖЕНО: {ensemble_dir}")
    print(f"  Файли:")
    for f_path in sorted(ensemble_dir.iterdir()):
        size_kb = f_path.stat().st_size / 1024
        print(f"    {f_path.name}: {size_kb:.1f} KB")
    print(f"  Загальний час: {total_time / 60:.1f} хвилин")
    print("=" * 70)


if __name__ == "__main__":
    main()
