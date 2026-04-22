"""
Тестування покращень MPT Ensemble: Horizon Debiasing, Quantile LSTM, Regime-Adaptive.

Порівнює 5 варіантів MPT6:
1. MPT6 (baseline)
2. MPT6 + Horizon Debiasing
3. MPT6 + Quantile LSTM (замість Huber)
4. MPT6 + Regime-Adaptive
5. MPT6 + ALL Combined (regime + horizon + quantile)

Виводить: порівняльну таблицю метрик, DM тести, segment analysis.
"""
import sys
import time
from collections import defaultdict, OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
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
)
from src.models.evaluation import mape
from src.config import settings


def segment_analysis(fold_results, daily):
    """Аналіз помилок за сегментами: horizon position, demand level, season."""
    horizon_errors = defaultdict(list)  # pos -> list of APE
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

            # Horizon position
            pos = d % 7
            horizon_errors[pos].append(ape)

            # Demand level
            if actual[d] <= q25:
                demand_errors["low"].append((ape, bias))
            elif actual[d] >= q75:
                demand_errors["high"].append((ape, bias))
            else:
                demand_errors["mid"].append((ape, bias))

            # Season
            date = pd.Timestamp(dates[d])
            season = get_season(date.month)
            season_errors[season].append(ape)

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
        short = name[:18]
        header += f" {short:>18}"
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


def main():
    total_start = time.time()
    print("=" * 70)
    print("ТЕСТУВАННЯ ПОКРАЩЕНЬ MPT ENSEMBLE")
    print("(Horizon Debiasing + Quantile LSTM + Regime-Adaptive)")
    print("=" * 70)

    # === Підготовка даних ===
    daily, lstm_cols, selected_features = prepare_data(
        season_features="holidays",
        use_external_features=True,
    )
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
    initial_train = INITIAL_TRAIN_SIZE

    results = {}
    timings = {}

    def timed_step(label):
        print(f"\n{'─' * 60}")
        print(f"  {label}")
        print(f"{'─' * 60}")
        return time.time()

    # === 1. Базові моделі (спільні для всіх варіантів) ===
    t = timed_step("Seasonal Naïve")
    naive_results = run_walk_forward_naive(daily, initial_train)
    timings["Naïve"] = time.time() - t

    t = timed_step("SARIMAX")
    sarimax_results = run_walk_forward_sarimax(daily, initial_train)
    timings["SARIMAX"] = time.time() - t

    t = timed_step("ETS")
    ets_results = run_walk_forward_ets(daily, initial_train)
    timings["ETS"] = time.time() - t

    t = timed_step("LightGBM (mape)")
    lgbm_results = run_walk_forward_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    timings["LightGBM"] = time.time() - t

    t = timed_step("CatBoost")
    catboost_results = run_walk_forward_catboost(
        daily, feature_cols, initial_train, loss_function="RMSE",
    )
    timings["CatBoost"] = time.time() - t

    t = timed_step("STL + LightGBM (mape)")
    stl_results = run_walk_forward_stl_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    timings["STL"] = time.time() - t

    # === 2. LSTM варіанти ===
    t = timed_step("LSTM+RC (Huber, baseline)")
    lstm_huber_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    timings["LSTM_huber"] = time.time() - t

    t = timed_step("LSTM+RC (Quantile, tau=0.5)")
    lstm_quantile_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="quantile", quantile_tau=0.5,
        residual_correction=True, residual_alpha=0.5,
    )
    timings["LSTM_quantile"] = time.time() - t

    # === 3. MPT Ensemble варіанти ===
    base_mpt6_huber = OrderedDict([
        ("SARIMAX", sarimax_results),
        ("ETS", ets_results),
        ("LightGBM", lgbm_results),
        ("CatBoost", catboost_results),
        ("LSTM+RC", lstm_huber_results),
        ("STL+LightGBM", stl_results),
    ])

    base_mpt6_quantile = OrderedDict([
        ("SARIMAX", sarimax_results),
        ("ETS", ets_results),
        ("LightGBM", lgbm_results),
        ("CatBoost", catboost_results),
        ("LSTM+RC", lstm_quantile_results),
        ("STL+LightGBM", stl_results),
    ])

    # Варіант 1: MPT6 baseline
    t = timed_step("MPT6 (baseline)")
    mpt6_base, w_base = build_mpt_ensemble(base_mpt6_huber, naive_results)
    results["MPT6 baseline"] = mpt6_base
    timings["MPT6_base"] = time.time() - t

    # Варіант 2: MPT6 + Horizon Debiasing
    t = timed_step("MPT6 + Horizon Debiasing (alpha=0.5)")
    mpt6_hd, w_hd = build_mpt_ensemble(
        base_mpt6_huber, naive_results,
        horizon_debiasing=True, debiasing_alpha=0.5,
    )
    results["MPT6+HorizDB"] = mpt6_hd
    timings["MPT6_HD"] = time.time() - t

    # Варіант 3: MPT6 + Quantile LSTM
    t = timed_step("MPT6 + Quantile LSTM")
    mpt6_qlstm, w_qlstm = build_mpt_ensemble(base_mpt6_quantile, naive_results)
    results["MPT6+QuantLSTM"] = mpt6_qlstm
    timings["MPT6_QLSTM"] = time.time() - t

    # Варіант 4: MPT6 + Regime-Adaptive
    t = timed_step("MPT6 + Regime-Adaptive")
    mpt6_regime, w_regime, regime_hist = build_mpt_ensemble_regime(
        base_mpt6_huber, naive_results, daily,
    )
    results["MPT6+Regime"] = mpt6_regime
    timings["MPT6_Regime"] = time.time() - t

    # Варіант 5: ALL Combined (regime + horizon + quantile)
    t = timed_step("MPT6 + ALL (Regime + HorizDB + Quantile)")
    mpt6_all, w_all, regime_hist_all = build_mpt_ensemble_regime(
        base_mpt6_quantile, naive_results, daily,
        horizon_debiasing=True, debiasing_alpha=0.5,
    )
    results["MPT6+ALL"] = mpt6_all
    timings["MPT6_ALL"] = time.time() - t

    # === ЗВЕДЕНА ТАБЛИЦЯ ===
    print("\n" + "=" * 110)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ")
    print("=" * 110)
    print(f"{'Варіант':<22} {'MAPE':>8} {'± σ':>8} {'Max':>8} {'WAPE':>8} {'SMAPE':>8} {'MAE':>8} {'RMSE':>8} {'MASE':>8}")
    print("-" * 110)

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

    # Знаходимо best
    best_name = min(all_metrics, key=lambda n: all_metrics[n]["mean_fold_mape"])
    baseline_mape = all_metrics["MPT6 baseline"]["mean_fold_mape"]
    best_mape = all_metrics[best_name]["mean_fold_mape"]
    improvement = baseline_mape - best_mape
    print(f"\nBest: {best_name} ({best_mape:.2f}%), покращення: {improvement:+.2f} п.п. vs baseline")

    # === Diebold-Mariano тести ===
    print(f"\n{'=' * 90}")
    print(f"DIEBOLD-MARIANO ТЕСТИ (vs MPT6 baseline)")
    print("=" * 90)

    dm_results_list = []
    for name in results.keys():
        if name == "MPT6 baseline":
            continue
        dm = diebold_mariano_test(
            results["MPT6 baseline"], results[name],
            model_name_1="MPT6 baseline", model_name_2=name,
        )
        if dm:
            dm_results_list.append(dm)

    # === Segment Analysis ===
    segments = {}
    for name, fold_results in results.items():
        segments[name] = segment_analysis(fold_results, daily)
    print_segment_comparison(segments)

    # === Regime Statistics (якщо є) ===
    if regime_hist:
        vol_count = regime_hist.count("volatile")
        stab_count = regime_hist.count("stable")
        print(f"\n{'=' * 60}")
        print("REGIME STATISTICS")
        print(f"  Volatile folds: {vol_count} ({vol_count/len(regime_hist)*100:.1f}%)")
        print(f"  Stable folds:   {stab_count} ({stab_count/len(regime_hist)*100:.1f}%)")

    # === MPT Weights (best variant) ===
    best_weights = w_all if best_name == "MPT6+ALL" else (
        w_regime if best_name == "MPT6+Regime" else (
            w_hd if best_name == "MPT6+HorizDB" else (
                w_qlstm if best_name == "MPT6+QuantLSTM" else w_base
            )
        )
    )
    if best_weights:
        model_names_mpt = list(best_weights[0].keys())
        avg_w = {}
        for mn in model_names_mpt:
            avg_w[mn] = np.mean([w[mn] for w in best_weights[5:]])
        print(f"\nСередні ваги {best_name} (після warmup):")
        for mn, wv in avg_w.items():
            print(f"  {mn}: {wv:.3f}")

    # === Timings ===
    total_time = time.time() - total_start
    print(f"\n{'=' * 60}")
    print("TIMINGS")
    print(f"{'─' * 40}")
    for label, t in timings.items():
        print(f"  {label:<20} {t/60:.1f} хв")
    print(f"{'─' * 40}")
    print(f"  {'TOTAL':<20} {total_time/60:.1f} хв")

    # === Збереження ===
    output = {
        "metrics": {name: m for name, m in all_metrics.items()},
        "dm_tests": dm_results_list,
        "best_variant": best_name,
        "improvement_pp": float(improvement),
        "regime_stats": {
            "volatile": regime_hist.count("volatile") if regime_hist else 0,
            "stable": regime_hist.count("stable") if regime_hist else 0,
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
    output_path = settings.MODELS_DIR / "walk_forward" / "improvement_test_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nРезультати збережено: {output_path}")


if __name__ == "__main__":
    main()
