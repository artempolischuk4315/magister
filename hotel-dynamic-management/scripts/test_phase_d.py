"""
Фаза D: On-the-Books Features + Per-Horizon MPT.

OTB features — forward-looking інформація з booking-level даних
(вже підтверджені бронювання на майбутні дати). Кореляція OTB з actual ~0.9+.

Per-Horizon MPT — окремі ваги ансамблю для кожного горизонту d+1..d+7
(d+1 MAPE~14%, d+7~24% — різні моделі оптимальні для різних горизонтів).

7 варіантів:
1. MPT6 baseline (без OTB, global MPT)
2. MPT6+Regime (best з Phase B)
3. MPT6+OTB (OTB features для ML моделей)
4. MPT6+OTB+Regime
5. MPT6+PerHorizon
6. MPT6+OTB+PerHorizon
7. MPT6+OTB+Regime+PerHorizon
"""
import sys
import time
from collections import defaultdict, OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import mlflow
import numpy as np
import pandas as pd
from scripts.walk_forward_validation import (
    prepare_data,
    run_walk_forward_naive,
    run_walk_forward_sarimax,
    run_walk_forward_ets,
    run_walk_forward_lgbm,
    run_walk_forward_catboost,
    run_walk_forward,
    run_walk_forward_stl_lgbm,
    compute_overall_metrics,
    diebold_mariano_test,
    get_season,
    INITIAL_TRAIN_SIZE,
)
from scripts.compare_advanced import (
    build_mpt_ensemble,
    build_mpt_ensemble_regime,
    build_mpt_ensemble_per_horizon,
)
from src.models.evaluation import mape
from src.config import settings


def segment_analysis(fold_results, daily):
    """Аналіз помилок за сегментами: horizon position, demand level, season."""
    horizon_errors = defaultdict(list)
    demand_errors = {"low": [], "mid": [], "high": []}
    season_errors = defaultdict(list)

    all_actual = np.concatenate([f["actual"] for f in fold_results])
    q25 = np.percentile(all_actual, 25)
    q75 = np.percentile(all_actual, 75)

    for fold in fold_results:
        actual = fold["actual"]
        predicted = fold["predicted"]
        dates = fold["dates"]

        for d in range(len(actual)):
            if actual[d] == 0:
                continue
            ape = abs(actual[d] - predicted[d]) / actual[d] * 100
            bias = (predicted[d] - actual[d]) / actual[d] * 100

            horizon_errors[d % 7].append(ape)

            if actual[d] <= q25:
                demand_errors["low"].append((ape, bias))
            elif actual[d] >= q75:
                demand_errors["high"].append((ape, bias))
            else:
                demand_errors["mid"].append((ape, bias))

            date = pd.Timestamp(dates[d])
            season_errors[get_season(date.month)].append(ape)

    return {
        "horizon": {pos: np.mean(errs) for pos, errs in sorted(horizon_errors.items())},
        "demand": {
            level: {
                "mape": np.mean([e[0] for e in errs]) if errs else 0,
                "bias": np.mean([e[1] for e in errs]) if errs else 0,
                "n": len(errs),
            }
            for level, errs in demand_errors.items()
        },
        "season": {s: np.mean(errs) for s, errs in sorted(season_errors.items())},
    }


def print_segment_comparison(segments_dict):
    """Порівняльний друк сегментів для всіх варіантів."""
    names = list(segments_dict.keys())

    # Horizon
    print(f"\n{'=' * 90}")
    print("HORIZON POSITION ANALYSIS (MAPE%)")
    print("=" * 90)
    header = f"{'Day':>5}"
    for name in names:
        header += f" {name[:18]:>18}"
    print(header)
    print("-" * (5 + 19 * len(names)))
    for pos in range(7):
        row = f"  d+{pos+1}"
        for name in names:
            val = segments_dict[name]["horizon"].get(pos, 0)
            row += f" {val:>17.2f}%"
        print(row)

    # Demand level
    print(f"\n{'=' * 90}")
    print("DEMAND LEVEL ANALYSIS")
    print("=" * 90)
    for level in ["low", "mid", "high"]:
        print(f"\n  {level.upper()} demand:")
        row_mape = "    MAPE:"
        row_bias = "    Bias:"
        for name in names:
            seg = segments_dict[name]["demand"].get(level, {})
            row_mape += f"  {name[:15]}={seg.get('mape', 0):.2f}%"
            row_bias += f"  {name[:15]}={seg.get('bias', 0):+.2f}%"
        print(row_mape)
        print(row_bias)

    # Season
    print(f"\n{'=' * 90}")
    print("SEASON ANALYSIS (MAPE%)")
    print("=" * 90)
    header = f"{'Season':>10}"
    for name in names:
        header += f" {name[:18]:>18}"
    print(header)
    print("-" * (10 + 19 * len(names)))
    for season in ["spring", "summer", "autumn", "winter"]:
        row = f"{season:>10}"
        for name in names:
            val = segments_dict[name]["season"].get(season, 0)
            row += f" {val:>17.2f}%"
        print(row)


def print_per_horizon_weights(per_horizon_weights, label="Per-Horizon MPT"):
    """Друк ваг ансамблю для кожного горизонту."""
    if not per_horizon_weights:
        return

    model_names = list(per_horizon_weights[0].keys())
    print(f"\n{'=' * 90}")
    print(f"PER-HORIZON WEIGHTS ({label})")
    print("=" * 90)

    header = f"{'Pos':>5}"
    for name in model_names:
        header += f" {name[:14]:>14}"
    print(header)
    print("-" * (5 + 15 * len(model_names)))

    for pos in range(7):
        if pos not in per_horizon_weights:
            continue
        row = f"  d+{pos+1}"
        for name in model_names:
            w = per_horizon_weights[pos].get(name, 0)
            row += f" {w:>13.1%}"
        print(row)


def main():
    total_start = time.time()
    print("=" * 70)
    print("ФАЗА D: ON-THE-BOOKS FEATURES + PER-HORIZON MPT")
    print("=" * 70)

    initial_train = INITIAL_TRAIN_SIZE
    results = {}
    timings = {}

    def timed_step(label):
        print(f"\n{'─' * 60}")
        print(f"  {label}")
        print(f"{'─' * 60}")
        return time.time()

    # ================================================================
    # НАБІР 1: Базові моделі БЕЗ OTB (стандартний набір з Phase C)
    # ================================================================
    print("\n" + "=" * 70)
    print("НАБІР 1: БАЗОВІ МОДЕЛІ БЕЗ OTB")
    print("=" * 70)

    daily, lstm_cols, selected_features = prepare_data(
        season_features="holidays",
        use_external_features=True,
        use_otb_features=False,
    )
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]

    # Спільні моделі (без ML features — SARIMAX, ETS, Naïve)
    t = timed_step("Seasonal Naïve")
    naive_results = run_walk_forward_naive(daily, initial_train)
    timings["Naïve"] = time.time() - t

    t = timed_step("SARIMAX")
    sarimax_results = run_walk_forward_sarimax(daily, initial_train)
    timings["SARIMAX"] = time.time() - t

    t = timed_step("ETS")
    ets_results = run_walk_forward_ets(daily, initial_train)
    timings["ETS"] = time.time() - t

    # ML моделі без OTB
    t = timed_step("LightGBM (mape, no OTB)")
    lgbm_results = run_walk_forward_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    timings["LightGBM"] = time.time() - t

    t = timed_step("CatBoost (no OTB)")
    catboost_results = run_walk_forward_catboost(
        daily, feature_cols, initial_train, loss_function="RMSE",
    )
    timings["CatBoost"] = time.time() - t

    t = timed_step("STL + LightGBM (mape, no OTB)")
    stl_results = run_walk_forward_stl_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    timings["STL"] = time.time() - t

    t = timed_step("LSTM+RC (Huber, no OTB)")
    lstm_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    timings["LSTM"] = time.time() - t

    # MPT6 base dict (без OTB)
    base_mpt6 = OrderedDict([
        ("SARIMAX", sarimax_results),
        ("ETS", ets_results),
        ("LightGBM", lgbm_results),
        ("CatBoost", catboost_results),
        ("LSTM+RC", lstm_results),
        ("STL+LightGBM", stl_results),
    ])

    # ================================================================
    # НАБІР 2: ML моделі З OTB features
    # ================================================================
    # Завершити active MLflow run перед другим prepare_data()
    active_run = mlflow.active_run()
    if active_run:
        mlflow.end_run()

    print("\n" + "=" * 70)
    print("НАБІР 2: ML МОДЕЛІ З OTB FEATURES")
    print("=" * 70)

    daily_otb, lstm_cols_otb, selected_features_otb = prepare_data(
        season_features="holidays",
        use_external_features=True,
        use_otb_features=True,
    )
    feature_cols_otb = [c for c in daily_otb.columns if c not in ["date", "demand"]]

    # OTB columns selected by RF?
    otb_in_rf = [f for f in selected_features_otb if f.startswith("otb_")]
    print(f"\n  OTB features відібрані RF: {otb_in_rf}")

    t = timed_step("LightGBM (mape, +OTB)")
    lgbm_otb_results = run_walk_forward_lgbm(
        daily_otb, feature_cols_otb, initial_train, objective="mape",
    )
    timings["LightGBM+OTB"] = time.time() - t

    t = timed_step("CatBoost (+OTB)")
    catboost_otb_results = run_walk_forward_catboost(
        daily_otb, feature_cols_otb, initial_train, loss_function="RMSE",
    )
    timings["CatBoost+OTB"] = time.time() - t

    t = timed_step("STL + LightGBM (mape, +OTB)")
    stl_otb_results = run_walk_forward_stl_lgbm(
        daily_otb, feature_cols_otb, initial_train, objective="mape",
    )
    timings["STL+OTB"] = time.time() - t

    t = timed_step("LSTM+RC (Huber, +OTB)")
    lstm_otb_results = run_walk_forward(
        daily_otb, lstm_cols_otb, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    timings["LSTM+OTB"] = time.time() - t

    # MPT6 з OTB (SARIMAX та ETS спільні — вони не використовують features)
    base_mpt6_otb = OrderedDict([
        ("SARIMAX", sarimax_results),
        ("ETS", ets_results),
        ("LightGBM", lgbm_otb_results),
        ("CatBoost", catboost_otb_results),
        ("LSTM+RC", lstm_otb_results),
        ("STL+LightGBM", stl_otb_results),
    ])

    # ================================================================
    # ВАРІАНТИ АНСАМБЛЮ
    # ================================================================
    print("\n" + "=" * 70)
    print("ПОБУДОВА АНСАМБЛІВ")
    print("=" * 70)

    # 1. MPT6 baseline
    t = timed_step("Варіант 1: MPT6 baseline")
    mpt6_base, w_base = build_mpt_ensemble(base_mpt6, naive_results)
    results["MPT6 baseline"] = mpt6_base
    timings["MPT6_base"] = time.time() - t

    # 2. MPT6+Regime (best Phase B)
    t = timed_step("Варіант 2: MPT6+Regime")
    mpt6_regime, w_regime, regime_hist = build_mpt_ensemble_regime(
        base_mpt6, naive_results, daily,
    )
    results["MPT6+Regime"] = mpt6_regime
    timings["MPT6+Regime"] = time.time() - t

    # 3. MPT6+OTB
    t = timed_step("Варіант 3: MPT6+OTB")
    mpt6_otb, w_otb = build_mpt_ensemble(base_mpt6_otb, naive_results)
    results["MPT6+OTB"] = mpt6_otb
    timings["MPT6+OTB"] = time.time() - t

    # 4. MPT6+OTB+Regime
    t = timed_step("Варіант 4: MPT6+OTB+Regime")
    mpt6_otb_regime, w_otb_regime, regime_hist_otb = build_mpt_ensemble_regime(
        base_mpt6_otb, naive_results, daily_otb,
    )
    results["MPT6+OTB+Regime"] = mpt6_otb_regime
    timings["MPT6+OTB+Regime"] = time.time() - t

    # 5. MPT6+PerHorizon
    t = timed_step("Варіант 5: MPT6+PerHorizon")
    mpt6_ph, w_ph, ph_weights = build_mpt_ensemble_per_horizon(
        base_mpt6, naive_results,
    )
    results["MPT6+PerHorizon"] = mpt6_ph
    timings["MPT6+PerHorizon"] = time.time() - t

    # 6. MPT6+OTB+PerHorizon
    t = timed_step("Варіант 6: MPT6+OTB+PerHorizon")
    mpt6_otb_ph, w_otb_ph, ph_weights_otb = build_mpt_ensemble_per_horizon(
        base_mpt6_otb, naive_results,
    )
    results["MPT6+OTB+PerHor"] = mpt6_otb_ph
    timings["MPT6+OTB+PerHor"] = time.time() - t

    # 7. MPT6+OTB+Regime+PerHorizon
    t = timed_step("Варіант 7: MPT6+OTB+Regime+PerHorizon")
    mpt6_otb_reg_ph, w_otb_reg_ph, ph_weights_otb_reg = build_mpt_ensemble_per_horizon(
        base_mpt6_otb, naive_results,
        regime_adaptive=True, daily=daily_otb,
    )
    results["MPT6+OTB+Reg+PH"] = mpt6_otb_reg_ph
    timings["MPT6+OTB+Reg+PH"] = time.time() - t

    # ================================================================
    # ЗВЕДЕНА ТАБЛИЦЯ
    # ================================================================
    print("\n" + "=" * 120)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ — ФАЗА D")
    print("=" * 120)
    print(f"{'Варіант':<22} {'MAPE':>8} {'± σ':>8} {'Max':>8} {'WAPE':>8} {'SMAPE':>8} {'MAE':>8} {'RMSE':>8} {'MASE':>8}")
    print("-" * 120)

    all_metrics = {}
    for name, fold_results in results.items():
        metrics = compute_overall_metrics(fold_results, naive_fold_results=naive_results)
        all_metrics[name] = metrics

        mase_str = f"{metrics['pooled_mase']:.4f}" if "pooled_mase" in metrics else "—"
        wape_str = f"{metrics.get('pooled_wape', 0):>7.2f}%"
        smape_str = f"{metrics.get('pooled_smape', 0):>7.2f}%"
        print(
            f"{name:<22} "
            f"{metrics['mean_fold_mape']:>7.2f}% "
            f"{metrics['std_fold_mape']:>7.2f}% "
            f"{metrics['max_fold_mape']:>7.2f}% "
            f"{wape_str} "
            f"{smape_str} "
            f"{metrics['pooled_mae']:>7.2f} "
            f"{metrics['pooled_rmse']:>7.2f} "
            f"{mase_str:>8}"
        )

    # Best variant
    best_name = min(all_metrics, key=lambda n: all_metrics[n]["mean_fold_mape"])
    baseline_mape = all_metrics["MPT6 baseline"]["mean_fold_mape"]
    regime_mape = all_metrics["MPT6+Regime"]["mean_fold_mape"]
    best_mape = all_metrics[best_name]["mean_fold_mape"]
    improvement_base = baseline_mape - best_mape
    improvement_regime = regime_mape - best_mape
    print(f"\nBest: {best_name} ({best_mape:.2f}%)")
    print(f"  vs baseline: {improvement_base:+.2f} п.п.")
    print(f"  vs MPT6+Regime: {improvement_regime:+.2f} п.п.")
    print(f"  Gap to target (14.2%): {best_mape - 14.2:.2f} п.п.")

    # ================================================================
    # DIEBOLD-MARIANO ТЕСТИ
    # ================================================================
    dm_results_list = []

    print(f"\n{'=' * 90}")
    print("DIEBOLD-MARIANO ТЕСТИ (vs MPT6 baseline)")
    print("=" * 90)
    for name in results.keys():
        if name == "MPT6 baseline":
            continue
        dm = diebold_mariano_test(
            results["MPT6 baseline"], results[name],
            model_name_1="MPT6 baseline", model_name_2=name,
        )
        if dm:
            dm_results_list.append(dm)

    print(f"\n{'=' * 90}")
    print("DIEBOLD-MARIANO ТЕСТИ (vs MPT6+Regime)")
    print("=" * 90)
    for name in results.keys():
        if name in ("MPT6 baseline", "MPT6+Regime"):
            continue
        dm = diebold_mariano_test(
            results["MPT6+Regime"], results[name],
            model_name_1="MPT6+Regime", model_name_2=name,
        )
        if dm:
            dm_results_list.append(dm)

    # ================================================================
    # SEGMENT ANALYSIS
    # ================================================================
    segments = {}
    for name, fold_results in results.items():
        segments[name] = segment_analysis(fold_results, daily)
    print_segment_comparison(segments)

    # ================================================================
    # PER-HORIZON WEIGHTS
    # ================================================================
    print_per_horizon_weights(ph_weights, "MPT6+PerHorizon (no OTB)")
    print_per_horizon_weights(ph_weights_otb, "MPT6+OTB+PerHorizon")
    print_per_horizon_weights(ph_weights_otb_reg, "MPT6+OTB+Regime+PerHorizon")

    # ================================================================
    # OTB FEATURE IMPORTANCE
    # ================================================================
    print(f"\n{'=' * 60}")
    print("OTB FEATURES ANALYSIS")
    print("=" * 60)
    print(f"  RF selected features (no OTB): {selected_features}")
    print(f"  RF selected features (+OTB):   {selected_features_otb}")
    otb_selected = [f for f in selected_features_otb if f.startswith("otb_")]
    non_otb_dropped = [f for f in selected_features if f not in selected_features_otb]
    print(f"  OTB features в RF:             {otb_selected}")
    print(f"  Витіснені ознаки:              {non_otb_dropped}")

    # OTB impact: standalone model comparison
    print(f"\n  ML MODEL IMPACT (no OTB → +OTB):")
    for name_no, name_otb, res_no, res_otb in [
        ("LightGBM", "LightGBM+OTB", lgbm_results, lgbm_otb_results),
        ("CatBoost", "CatBoost+OTB", catboost_results, catboost_otb_results),
        ("LSTM+RC", "LSTM+RC+OTB", lstm_results, lstm_otb_results),
        ("STL+LGBM", "STL+LGBM+OTB", stl_results, stl_otb_results),
    ]:
        m_no = compute_overall_metrics(res_no, naive_fold_results=naive_results)
        m_otb = compute_overall_metrics(res_otb, naive_fold_results=naive_results)
        delta = m_no["mean_fold_mape"] - m_otb["mean_fold_mape"]
        print(f"    {name_no:<15} {m_no['mean_fold_mape']:>7.2f}% → {name_otb:<18} {m_otb['mean_fold_mape']:>7.2f}% ({delta:+.2f} п.п.)")

    # ================================================================
    # REGIME STATISTICS
    # ================================================================
    if regime_hist:
        vol_count = regime_hist.count("volatile")
        stab_count = regime_hist.count("stable")
        print(f"\n{'=' * 60}")
        print("REGIME STATISTICS")
        print(f"  Volatile folds: {vol_count} ({vol_count/len(regime_hist)*100:.1f}%)")
        print(f"  Stable folds:   {stab_count} ({stab_count/len(regime_hist)*100:.1f}%)")

    # ================================================================
    # TIMINGS
    # ================================================================
    total_time = time.time() - total_start
    print(f"\n{'=' * 60}")
    print("TIMINGS")
    print(f"{'─' * 40}")
    for label, t in timings.items():
        print(f"  {label:<20} {t/60:.1f} хв")
    print(f"{'─' * 40}")
    print(f"  {'TOTAL':<20} {total_time/60:.1f} хв")

    # ================================================================
    # ЗБЕРЕЖЕННЯ
    # ================================================================
    output = {
        "metrics": {name: m for name, m in all_metrics.items()},
        "dm_tests": dm_results_list,
        "best_variant": best_name,
        "best_mape": float(best_mape),
        "improvement_vs_baseline_pp": float(improvement_base),
        "improvement_vs_regime_pp": float(improvement_regime),
        "gap_to_target_pp": float(best_mape - 14.2),
        "otb_features_selected_by_rf": otb_selected,
        "features_displaced_by_otb": non_otb_dropped,
        "regime_stats": {
            "volatile": regime_hist.count("volatile") if regime_hist else 0,
            "stable": regime_hist.count("stable") if regime_hist else 0,
        },
        "per_horizon_weights": {
            str(pos): {name: float(w) for name, w in weights.items()}
            for pos, weights in ph_weights_otb_reg.items()
        },
        "segments": {
            name: {
                "horizon": {str(k): v for k, v in seg["horizon"].items()},
                "demand": seg["demand"],
                "season": seg["season"],
            }
            for name, seg in segments.items()
        },
    }
    output_path = settings.MODELS_DIR / "walk_forward" / "phase_d_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nРезультати збережено: {output_path}")


if __name__ == "__main__":
    main()
