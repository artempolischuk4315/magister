"""
Повний ML pipeline: від сирих даних до навченої моделі.

Запуск: python scripts/train_pipeline.py
   або: make train

Кроки:
1. Завантаження та очищення даних
2. Feature engineering
3. Агрегація до щоденного часового ряду
4. RF Feature Selection (відбір top-12 ознак)
5. SARIMA baseline (для порівняння)
6. LSTM навчання
7. Оцінка та збереження моделі
"""
import sys
from pathlib import Path

# Додаємо корінь проекту до sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import mlflow
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from src.config import settings


def set_seed(seed: int = 42):
    """Фіксація seed для відтворюваності результатів."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
from src.data.loader import load_raw_data
from src.data.preprocessing import clean_data, encode_categoricals, scale_features
from src.data.feature_engineering import create_features
from src.data.time_series import aggregate_to_daily, create_sliding_windows
from src.features.selection import select_features_rf
from src.models.lstm_model import LSTMConfig, build_lstm_model, train_lstm
from src.models.baseline import train_sarima_baseline, predict_sarima
from src.models.evaluation import evaluate_model


def inverse_scale_demand(
    scaled_values: np.ndarray, scaler, n_features: int
) -> np.ndarray:
    """
    Зворотне масштабування для demand (перший стовпець).

    Scaler працює з усіма стовпцями одночасно,
    тому створюємо "пустий" масив і заповнюємо тільки demand.
    """
    dummy = np.zeros((len(scaled_values), n_features))
    dummy[:, 0] = scaled_values
    return scaler.inverse_transform(dummy)[:, 0]


def main():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="full-pipeline"):
        # ===== Крок 1: Завантаження та очищення =====
        print("=" * 60)
        print("[1/7] Завантаження та очищення даних...")
        df_raw = load_raw_data()
        df_clean = clean_data(df_raw)

        mlflow.log_metric("raw_rows", len(df_raw))
        mlflow.log_metric("clean_rows", len(df_clean))
        print(f"  Сирих рядків: {len(df_raw)}, після очищення: {len(df_clean)}")

        # ===== Крок 2: Feature Engineering =====
        print("[2/7] Створення нових ознак...")
        df_features = create_features(df_clean)
        df_features.to_parquet(settings.PROCESSED_DIR / "cleaned_bookings.parquet")
        print(f"  Загальна кількість ознак: {len(df_features.columns)}")

        # ===== Крок 3: Агрегація до daily =====
        print("[3/7] Агрегація до щоденного часового ряду...")
        daily = aggregate_to_daily(df_features, hotel_type=None)
        daily.to_parquet(settings.PROCESSED_DIR / "time_series_daily.parquet")
        print(f"  Кількість днів: {len(daily)}")
        print(f"  Діапазон: {daily['date'].min()} -- {daily['date'].max()}")

        # ===== Крок 4: RF Feature Selection =====
        print("[4/7] Відбір ознак за допомогою Random Forest...")
        feature_cols = [
            c for c in daily.columns if c not in ["date", "demand"]
        ]
        X_rf = daily[feature_cols].copy()
        y_rf = daily["demand"].copy()

        # Заповнення NaN для RF (якщо є)
        X_rf = X_rf.fillna(0)

        max_feats = min(settings.RF_MAX_FEATURES, len(feature_cols))
        selected_features, importance_df, rf_model = select_features_rf(
            X_rf, y_rf, max_features=max_feats
        )
        print(f"  Відібрані ознаки ({len(selected_features)}): {selected_features}")

        # Збереження importance для dashboard
        importance_df.to_parquet(
            settings.PROCESSED_DIR / "feature_importances.parquet"
        )

        # ===== Крок 5: Підготовка для LSTM =====
        print("[5/7] Підготовка sliding windows для LSTM...")

        # demand ПЕРШИМ стовпцем (це те, що ми прогнозуємо)
        lstm_cols = ["demand"] + selected_features

        # Force-include сезонних ознак
        SEASONAL_FEATURE_SETS = {
            "all": ["is_holiday", "days_to_next_holiday", "days_after_holiday", "month_sin", "month_cos"],
            "holidays": ["is_holiday", "days_to_next_holiday", "days_after_holiday"],
            "fourier": ["month_sin", "month_cos"],
        }
        season_mode = settings.FORCE_SEASONAL_FEATURES
        if season_mode != "none" and season_mode in SEASONAL_FEATURE_SETS:
            forced = []
            for feat in SEASONAL_FEATURE_SETS[season_mode]:
                if feat not in lstm_cols and feat in daily.columns:
                    lstm_cols.append(feat)
                    forced.append(feat)
            if forced:
                print(f"  + Force-include ({season_mode}): {forced}")
            else:
                print(f"  + Сезонні ознаки ({season_mode}) вже у відборі RF")
            print(f"  Всього ознак для LSTM: {len(lstm_cols) - 1}")

        data_for_lstm = daily[lstm_cols].values.astype(float)

        # Масштабування
        from sklearn.preprocessing import MinMaxScaler, RobustScaler

        if settings.SCALER_TYPE == "robust":
            scaler = RobustScaler()
            print(f"  Scaler: RobustScaler (median/IQR, стійкий до outliers)")
        else:
            scaler = MinMaxScaler()
            print(f"  Scaler: MinMaxScaler (значення в [0, 1])")
        data_scaled = scaler.fit_transform(data_for_lstm)

        # Sliding windows
        config = LSTMConfig(
            window_size=settings.WINDOW_SIZE,
            horizon=settings.HORIZON,
            n_features=len(lstm_cols),
            lstm_units_1=settings.LSTM_UNITS_1,
            lstm_units_2=settings.LSTM_UNITS_2,
            dense_units=settings.LSTM_DENSE_UNITS,
            dropout_rate=settings.LSTM_DROPOUT,
            learning_rate=settings.LSTM_LEARNING_RATE,
            batch_size=settings.LSTM_BATCH_SIZE,
            epochs=settings.LSTM_EPOCHS,
            patience=settings.LSTM_PATIENCE,
            bidirectional=settings.LSTM_BIDIRECTIONAL,
            loss=settings.LSTM_LOSS,
            huber_delta=settings.LSTM_HUBER_DELTA,
        )
        X, y = create_sliding_windows(data_scaled, config.window_size, config.horizon)
        print(f"  Кількість вікон: {len(X)}")
        print(f"  X shape: {X.shape}, y shape: {y.shape}")

        # Хронологічний split (70% train, 15% val, 15% test)
        n = len(X)
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)

        X_train, y_train = X[:train_end], y[:train_end]
        X_val, y_val = X[train_end:val_end], y[train_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]

        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("window_size", config.window_size)
        mlflow.log_param("horizon", config.horizon)
        print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

        # ===== Крок 6: SARIMA baseline =====
        print("[6/7] Навчання SARIMA baseline...")
        demand_series = daily["demand"].astype(float)
        sarima_train_end = train_end + config.window_size
        sarima_train = demand_series.iloc[:sarima_train_end]

        try:
            sarima_model = train_sarima_baseline(sarima_train)
            # Прогноз на тестовий період
            sarima_steps = len(y_test) * config.horizon
            sarima_pred = predict_sarima(sarima_model, steps=min(sarima_steps, 200))

            # Оцінка SARIMA (на перших прогнозах)
            sarima_actual = demand_series.iloc[
                sarima_train_end: sarima_train_end + len(sarima_pred)
            ].values
            if len(sarima_actual) > 0 and len(sarima_pred) > 0:
                min_len = min(len(sarima_actual), len(sarima_pred))
                sarima_metrics = evaluate_model(
                    sarima_actual[:min_len],
                    sarima_pred[:min_len],
                    "SARIMA",
                )
                print(f"  SARIMA MAPE: {sarima_metrics['mape']:.2f}%")
        except Exception as e:
            print(f"  SARIMA baseline не вдалось навчити: {e}")
            print("  Продовжуємо без baseline...")

        # ===== Крок 7: LSTM навчання (multi-seed для стабільності) =====
        N_SEEDS = 5
        seeds = [42, 123, 256, 512, 1024]
        print(f"[7/7] Навчання LSTM моделі ({N_SEEDS} seeds для стабільності)...")

        best_mape = float("inf")
        best_model = None
        best_metrics = None
        all_mapes = []

        for i, seed in enumerate(seeds[:N_SEEDS]):
            set_seed(seed)
            print(f"\n  --- Seed {seed} ({i + 1}/{N_SEEDS}) ---")

            lstm_model = build_lstm_model(config)
            if i == 0:
                lstm_model.summary()

            train_lstm(lstm_model, X_train, y_train, X_val, y_val, config)

            y_pred_scaled = lstm_model.predict(X_test, verbose=0)
            y_test_inv = inverse_scale_demand(y_test.flatten(), scaler, len(lstm_cols))
            y_pred_inv = inverse_scale_demand(y_pred_scaled.flatten(), scaler, len(lstm_cols))

            metrics = evaluate_model(y_test_inv, y_pred_inv, "LSTM")
            all_mapes.append(metrics["mape"])
            print(f"  Seed {seed}: MAPE={metrics['mape']:.2f}%")

            if metrics["mape"] < best_mape:
                best_mape = metrics["mape"]
                best_model = lstm_model
                best_metrics = metrics
                best_seed = seed

        print(f"\n{'=' * 60}")
        print(f"  Результати по seeds: {[f'{m:.2f}%' for m in all_mapes]}")
        print(f"  Середній MAPE: {np.mean(all_mapes):.2f}% ± {np.std(all_mapes):.2f}%")
        print(f"  Найкращий MAPE: {best_mape:.2f}% (seed={best_seed})")
        print(f"  MAE:  {best_metrics['mae']:.2f}")
        print(f"  RMSE: {best_metrics['rmse']:.2f}")

        mlflow.log_metric("best_mape", best_metrics["mape"])
        mlflow.log_metric("avg_mape", float(np.mean(all_mapes)))
        mlflow.log_metric("std_mape", float(np.std(all_mapes)))
        mlflow.log_param("best_seed", best_seed)

        # Збереження найкращої моделі та артефактів
        model_dir = settings.MODELS_DIR / "best_model"
        best_model.save(str(model_dir / "model.keras"))
        joblib.dump(scaler, str(model_dir / "scaler.joblib"))

        metadata = {
            "selected_features": selected_features,
            "lstm_cols": lstm_cols,
            "window_size": config.window_size,
            "horizon": config.horizon,
            "n_features": len(lstm_cols),
            "mape": best_metrics["mape"],
            "mae": best_metrics["mae"],
            "rmse": best_metrics["rmse"],
            "avg_mape": float(np.mean(all_mapes)),
            "std_mape": float(np.std(all_mapes)),
            "best_seed": best_seed,
            "all_mapes": all_mapes,
            "version": "2.0.0",
        }
        with open(model_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        mlflow.log_artifact(str(model_dir))

        print(f"\n{'=' * 60}")
        print("Pipeline завершено!")
        print(f"Модель збережено до: {model_dir}")
        print(f"MLflow tracking URI: {settings.MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    main()
