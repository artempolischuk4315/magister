"""
Порівняльний аналіз моделей: запуск всіх базових моделей та DM-тест.

Моделі: Seasonal Naïve, SARIMAX, LightGBM, LSTM, Ensemble.
Метрики: MAPE, MAE, RMSE, MASE, Diebold-Mariano тест.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
from scripts.walk_forward_validation import (
    prepare_data,
    run_walk_forward_naive,
    run_walk_forward_sarimax,
    run_walk_forward_lgbm,
    run_walk_forward,
    run_walk_forward_ensemble,
    compute_overall_metrics,
    diebold_mariano_test,
    INITIAL_TRAIN_SIZE,
)
from src.config import settings


def main():
    print("=" * 70)
    print("ПОРІВНЯЛЬНИЙ АНАЛІЗ МОДЕЛЕЙ ПРОГНОЗУВАННЯ ПОПИТУ")
    print("=" * 70)

    # Підготовка даних
    daily, lstm_cols, selected_features = prepare_data(
        season_features="holidays",
    )
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
    initial_train = INITIAL_TRAIN_SIZE

    # === Запуск моделей ===
    results = {}

    # 1. Seasonal Naïve
    print("\n[1/5] Seasonal Naïve...")
    naive_results = run_walk_forward_naive(daily, initial_train)
    results["Seasonal Naïve"] = naive_results

    # 2. SARIMAX
    print("\n[2/5] SARIMAX...")
    sarimax_results = run_walk_forward_sarimax(daily, initial_train)
    results["SARIMAX"] = sarimax_results

    # 3. LightGBM
    print("\n[3/5] LightGBM...")
    lgbm_results = run_walk_forward_lgbm(daily, feature_cols, initial_train)
    results["LightGBM"] = lgbm_results

    # 4. LSTM
    print("\n[4/5] LSTM (fine-tune, Huber, holidays)...")
    lstm_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    results["LSTM+RC"] = lstm_results

    # 5. Ensemble
    print("\n[5/5] Ensemble Adaptive + RC...")
    ensemble_results = run_walk_forward_ensemble(
        daily, lstm_cols, lgbm_feature_cols=feature_cols,
        lstm_weight="adaptive", mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    results["Ensemble"] = ensemble_results

    # === Метрики ===
    print("\n" + "=" * 70)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ")
    print("=" * 70)
    print(f"{'Модель':<20} {'MAPE':>8} {'± σ':>8} {'Max':>8} {'MAE':>8} {'RMSE':>8} {'MASE':>8}")
    print("-" * 70)

    all_metrics = {}
    for name, fold_results in results.items():
        naive_for_mase = naive_results if name != "Seasonal Naïve" else None
        metrics = compute_overall_metrics(fold_results, naive_fold_results=naive_for_mase)
        all_metrics[name] = metrics

        mase_str = f"{metrics['pooled_mase']:.4f}" if "pooled_mase" in metrics else "—"
        print(
            f"{name:<20} "
            f"{metrics['mean_fold_mape']:>7.2f}% "
            f"{metrics['std_fold_mape']:>7.2f}% "
            f"{metrics['max_fold_mape']:>7.2f}% "
            f"{metrics['pooled_mae']:>7.2f} "
            f"{metrics['pooled_rmse']:>7.2f} "
            f"{mase_str:>8}"
        )

    # === Diebold-Mariano тести ===
    print("\n" + "=" * 70)
    print("DIEBOLD-MARIANO ТЕСТИ (vs Ensemble)")
    print("=" * 70)

    dm_results = []
    for name in ["Seasonal Naïve", "SARIMAX", "LightGBM", "LSTM+RC"]:
        dm = diebold_mariano_test(
            results[name], results["Ensemble"],
            model_name_1=name, model_name_2="Ensemble"
        )
        if dm:
            dm_results.append(dm)

    # Також: SARIMAX vs LSTM
    dm = diebold_mariano_test(
        results["SARIMAX"], results["LSTM+RC"],
        model_name_1="SARIMAX", model_name_2="LSTM+RC"
    )
    if dm:
        dm_results.append(dm)

    # === Збереження ===
    output = {
        "metrics": {name: m for name, m in all_metrics.items()},
        "dm_tests": dm_results,
    }
    output_path = settings.MODELS_DIR / "walk_forward" / "comparison_report.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nРезультати збережено: {output_path}")


if __name__ == "__main__":
    main()
