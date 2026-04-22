"""
Grid search гіперпараметрів LSTM моделі.

Запуск: python scripts/hyperparameter_search.py

Перебирає комбінації:
- window_size: [14, 30, 45]
- lstm_units_1: [64, 128]
- dropout: [0.2, 0.3]
- learning_rate: [0.001, 0.0005]
- bidirectional: [True, False]

Всього: 3 × 2 × 2 × 2 × 2 = 48 комбінацій.
Кожна комбінація = окремий MLflow run.
Найкраща модель зберігається в models/best_model/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import itertools
import json
import time

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import settings
from src.data.loader import load_raw_data
from src.data.preprocessing import clean_data
from src.data.feature_engineering import create_features
from src.data.time_series import aggregate_to_daily, create_sliding_windows
from src.features.selection import select_features_rf
from src.models.lstm_model import LSTMConfig, build_lstm_model, train_lstm
from src.models.evaluation import evaluate_model


# Простір пошуку
SEARCH_SPACE = {
    "window_size": [14, 30, 45],
    "lstm_units_1": [64, 128],
    "dropout_rate": [0.2, 0.3],
    "learning_rate": [0.001, 0.0005],
    "bidirectional": [True, False],
}


def inverse_scale_demand(
    scaled_values: np.ndarray, scaler: MinMaxScaler, n_features: int
) -> np.ndarray:
    """Зворотне масштабування для demand (перший стовпець)."""
    dummy = np.zeros((len(scaled_values), n_features))
    dummy[:, 0] = scaled_values
    return scaler.inverse_transform(dummy)[:, 0]


def prepare_data():
    """Підготовка даних (одноразово для всіх комбінацій)."""
    print("=" * 60)
    print("Підготовка даних...")

    df_raw = load_raw_data()
    df_clean = clean_data(df_raw)
    df_features = create_features(df_clean)
    daily = aggregate_to_daily(df_features, hotel_type=None)

    print(f"  Кількість днів: {len(daily)}")

    # RF Feature Selection
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
    X_rf = daily[feature_cols].fillna(0)
    y_rf = daily["demand"]

    max_feats = min(settings.RF_MAX_FEATURES, len(feature_cols))
    selected_features, importance_df, _ = select_features_rf(
        X_rf, y_rf, max_features=max_feats
    )
    print(f"  Відібрані ознаки ({len(selected_features)}): {selected_features}")

    # Підготовка даних для LSTM
    lstm_cols = ["demand"] + selected_features
    data_for_lstm = daily[lstm_cols].values.astype(float)

    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data_for_lstm)

    return data_scaled, scaler, lstm_cols, selected_features


def run_single_experiment(
    data_scaled: np.ndarray,
    scaler: MinMaxScaler,
    n_features: int,
    params: dict,
    run_idx: int,
    total_runs: int,
) -> dict:
    """Запуск одного експерименту з конкретними гіперпараметрами."""
    window_size = params["window_size"]
    horizon = settings.HORIZON

    # Sliding windows
    X, y = create_sliding_windows(data_scaled, window_size, horizon)

    if len(X) < 50:
        print(f"  [SKIP] Замало вікон ({len(X)}) для window_size={window_size}")
        return {"mape": float("inf"), "params": params}

    # Хронологічний split
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    config = LSTMConfig(
        window_size=window_size,
        horizon=horizon,
        n_features=n_features,
        lstm_units_1=params["lstm_units_1"],
        lstm_units_2=params["lstm_units_1"] // 2,  # Пропорційне зменшення
        dropout_rate=params["dropout_rate"],
        learning_rate=params["learning_rate"],
        bidirectional=params["bidirectional"],
        batch_size=32,
        epochs=150,
        patience=20,
    )

    run_name = (
        f"gs-w{window_size}-u{params['lstm_units_1']}"
        f"-d{params['dropout_rate']}-lr{params['learning_rate']}"
        f"-bi{int(params['bidirectional'])}"
    )

    with mlflow.start_run(run_name=run_name, nested=True):
        # Логування параметрів
        mlflow.log_params({
            "window_size": window_size,
            "lstm_units_1": params["lstm_units_1"],
            "lstm_units_2": params["lstm_units_1"] // 2,
            "dropout_rate": params["dropout_rate"],
            "learning_rate": params["learning_rate"],
            "bidirectional": params["bidirectional"],
            "train_size": len(X_train),
            "val_size": len(X_val),
            "test_size": len(X_test),
        })

        # Побудова та навчання моделі
        model = build_lstm_model(config)
        train_lstm(model, X_train, y_train, X_val, y_val, config)

        # Оцінка
        y_pred_scaled = model.predict(X_test, verbose=0)
        y_test_inv = inverse_scale_demand(y_test.flatten(), scaler, n_features)
        y_pred_inv = inverse_scale_demand(y_pred_scaled.flatten(), scaler, n_features)

        metrics = evaluate_model(y_test_inv, y_pred_inv, "LSTM")
        mlflow.log_metrics({
            "test_mape": metrics["mape"],
            "test_mae": metrics["mae"],
            "test_rmse": metrics["rmse"],
        })

    result = {"mape": metrics["mape"], "mae": metrics["mae"], "rmse": metrics["rmse"], "params": params}
    print(
        f"  [{run_idx + 1}/{total_runs}] {run_name} "
        f"-> MAPE: {metrics['mape']:.2f}%, MAE: {metrics['mae']:.2f}"
    )
    return result


def main():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    # Вимкнути autolog — ми логуємо вручну в nested runs
    mlflow.keras.autolog(disable=True)

    # Підготовка даних (одноразово)
    data_scaled, scaler, lstm_cols, selected_features = prepare_data()
    n_features = len(lstm_cols)

    # Завершити будь-який активний run (може залишитись від prepare_data/RF)
    mlflow.end_run()

    # Генерація всіх комбінацій
    keys = list(SEARCH_SPACE.keys())
    values = list(SEARCH_SPACE.values())
    combinations = list(itertools.product(*values))
    total_runs = len(combinations)

    print(f"\n{'=' * 60}")
    print(f"Grid Search: {total_runs} комбінацій")
    print(f"{'=' * 60}\n")

    results = []
    start_time = time.time()

    with mlflow.start_run(run_name="hyperparameter-grid-search"):
        mlflow.log_param("total_combinations", total_runs)
        mlflow.log_param("search_space", json.dumps(SEARCH_SPACE, default=str))

        for idx, combo in enumerate(combinations):
            params = dict(zip(keys, combo))
            result = run_single_experiment(
                data_scaled, scaler, n_features, params, idx, total_runs
            )
            results.append(result)

        # Сортування за MAPE
        results.sort(key=lambda x: x["mape"])

        elapsed = time.time() - start_time
        mlflow.log_metric("search_time_minutes", elapsed / 60)

    # Виведення результатів
    print(f"\n{'=' * 60}")
    print(f"Grid Search завершено за {elapsed / 60:.1f} хв")
    print(f"\nТоп-5 найкращих конфігурацій:")
    print(f"{'=' * 60}")

    for i, r in enumerate(results[:5]):
        p = r["params"]
        print(
            f"  #{i + 1}: MAPE={r['mape']:.2f}% | "
            f"window={p['window_size']}, units={p['lstm_units_1']}, "
            f"drop={p['dropout_rate']}, lr={p['learning_rate']}, "
            f"bidir={p['bidirectional']}"
        )

    # Збереження найкращої моделі
    best = results[0]
    best_params = best["params"]
    print(f"\n{'=' * 60}")
    print(f"Найкращий результат: MAPE = {best['mape']:.2f}%")
    print(f"Параметри: {best_params}")

    # Перенавчання найкращої моделі та збереження
    print("\nПеренавчання найкращої моделі для збереження...")
    window_size = best_params["window_size"]
    X, y = create_sliding_windows(data_scaled, window_size, settings.HORIZON)
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]

    best_config = LSTMConfig(
        window_size=window_size,
        horizon=settings.HORIZON,
        n_features=n_features,
        lstm_units_1=best_params["lstm_units_1"],
        lstm_units_2=best_params["lstm_units_1"] // 2,
        dropout_rate=best_params["dropout_rate"],
        learning_rate=best_params["learning_rate"],
        bidirectional=best_params["bidirectional"],
        batch_size=32,
        epochs=150,
        patience=20,
    )

    best_model = build_lstm_model(best_config)
    train_lstm(best_model, X_train, y_train, X_val, y_val, best_config)

    # Збереження
    model_dir = settings.MODELS_DIR / "best_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    best_model.save(str(model_dir / "model.keras"))
    joblib.dump(scaler, str(model_dir / "scaler.joblib"))

    metadata = {
        "selected_features": selected_features,
        "lstm_cols": lstm_cols,
        "window_size": window_size,
        "horizon": settings.HORIZON,
        "n_features": n_features,
        "best_params": best_params,
        "mape": best["mape"],
        "mae": best.get("mae"),
        "rmse": best.get("rmse"),
        "version": "2.0.0-grid-search",
    }
    with open(model_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

    # Збереження всіх результатів пошуку
    search_results = []
    for r in results:
        row = {**r["params"], "mape": r["mape"], "mae": r.get("mae"), "rmse": r.get("rmse")}
        search_results.append(row)
    pd.DataFrame(search_results).to_csv(
        model_dir / "grid_search_results.csv", index=False
    )

    print(f"\nМодель збережено до: {model_dir}")
    print(f"Результати пошуку: {model_dir / 'grid_search_results.csv'}")

    # Рекомендація для config.py
    print(f"\n{'=' * 60}")
    print("Рекомендовані оновлення для src/config.py:")
    print(f"  WINDOW_SIZE = {best_params['window_size']}")
    print(f"  LSTM_UNITS_1 = {best_params['lstm_units_1']}")
    print(f"  LSTM_UNITS_2 = {best_params['lstm_units_1'] // 2}")
    print(f"  LSTM_DROPOUT = {best_params['dropout_rate']}")
    print(f"  LSTM_LEARNING_RATE = {best_params['learning_rate']}")
    print(f"  LSTM_BIDIRECTIONAL = {best_params['bidirectional']}")


if __name__ == "__main__":
    main()
