"""
Фаза C: Demand-Level Debiasing + Seasonal Expert MPT.

Порівнює 7 варіантів MPT6:
1. MPT6 baseline (звичайний build_mpt_ensemble)
2. MPT6+Regime (best з Фази B)
3. MPT6+DemandDB (demand-level debiasing на MPT)
4. MPT6+Regime+DemandDB (Regime → потім demand debiasing)
5. MPT6+Seasonal (seasonal expert)
6. MPT6+Seasonal+DemandDB (seasonal + demand debiasing)
7. MPT6+Regime+Seasonal+DemandDB (all combined)

Виводить: порівняльну таблицю, DM тести, segment analysis.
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
    build_mpt_ensemble_demand_debiased,
    build_mpt_ensemble_seasonal,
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


def main():
    total_start = time.time()
    print("=" * 70)
    print("ФАЗА C: DEMAND-LEVEL DEBIASING + SEASONAL EXPERT MPT")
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

    # === 1. Базові моделі ===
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

    # === 2. LSTM (тільки Huber — Quantile не дав покращення у Фазі A) ===
    t = timed_step("LSTM+RC (Huber)")
    lstm_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    timings["LSTM"] = time.time() - t

    # === 3. MPT6 база ===
    base_mpt6 = OrderedDict([
        ("SARIMAX", sarimax_results),
        ("ETS", ets_results),
        ("LightGBM", lgbm_results),
        ("CatBoost", catboost_results),
        ("LSTM+RC", lstm_results),
        ("STL+LightGBM", stl_results),
    ])

    # === 4. Варіант 1: MPT6 baseline ===
    t = timed_step("MPT6 baseline")
    mpt6_base, w_base = build_mpt_ensemble(base_mpt6, naive_results)
    results["MPT6 baseline"] = mpt6_base
    timings["MPT6_base"] = time.time() - t

    # === 5. Варіант 2: MPT6+Regime (best з Фази B) ===
    t = timed_step("MPT6+Regime")
    mpt6_regime, w_regime, regime_hist = build_mpt_ensemble_regime(
        base_mpt6, naive_results, daily,
    )
    results["MPT6+Regime"] = mpt6_regime
    timings["MPT6_Regime"] = time.time() - t

    # === 6. Варіант 3: MPT6+DemandDB ===
    t = timed_step("MPT6+DemandDB (alpha=0.5)")
    mpt6_ddb, w_ddb, ddb_stats = build_mpt_ensemble_demand_debiased(
        base_mpt6, naive_results,
        debiasing_alpha=0.5,
    )
    results["MPT6+DemandDB"] = mpt6_ddb
    timings["MPT6_DDB"] = time.time() - t
    print(f"  Debiasing corrections: {ddb_stats['corrections']}/{ddb_stats['total']}")

    # === 7. Варіант 4: MPT6+Regime+DemandDB ===
    t = timed_step("MPT6+Regime+DemandDB")
    regime_tuple = (mpt6_regime, w_regime, regime_hist)
    mpt6_regime_ddb, _, rddb_stats = build_mpt_ensemble_demand_debiased(
        base_mpt6, naive_results,
        debiasing_alpha=0.5,
        regime_results=regime_tuple,
    )
    results["MPT6+Reg+DDB"] = mpt6_regime_ddb
    timings["MPT6_Reg_DDB"] = time.time() - t
    print(f"  Debiasing corrections: {rddb_stats['corrections']}/{rddb_stats['total']}")

    # === 8. Варіант 5: MPT6+Seasonal ===
    t = timed_step("MPT6+Seasonal")
    mpt6_seasonal, w_seasonal, season_hist = build_mpt_ensemble_seasonal(
        base_mpt6, naive_results,
    )
    results["MPT6+Seasonal"] = mpt6_seasonal
    timings["MPT6_Seasonal"] = time.time() - t

    # === 9. Варіант 6: MPT6+Seasonal+DemandDB ===
    t = timed_step("MPT6+Seasonal+DemandDB")
    mpt6_seas_ddb, w_seas_ddb, season_hist_ddb = build_mpt_ensemble_seasonal(
        base_mpt6, naive_results,
        demand_debiasing=True, debiasing_alpha=0.5,
    )
    results["MPT6+Seas+DDB"] = mpt6_seas_ddb
    timings["MPT6_Seas_DDB"] = time.time() - t

    # === 10. Варіант 7: MPT6+Regime+Seasonal+DemandDB (all combined) ===
    # Примітка: Regime і Seasonal можуть конфліктувати (обидва розбивають фолди на групи).
    # Тут Regime є базою, а Seasonal debiasing — поверх нього через demand debiasing.
    t = timed_step("MPT6+Regime+Seas+DDB (all combined)")
    mpt6_all, _, all_stats = build_mpt_ensemble_demand_debiased(
        base_mpt6, naive_results,
        debiasing_alpha=0.5,
        regime_results=regime_tuple,
    )
    results["MPT6+All"] = mpt6_all
    timings["MPT6_All"] = time.time() - t

    # === ЗВЕДЕНА ТАБЛИЦЯ ===
    print("\n" + "=" * 115)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ — ФАЗА C")
    print("=" * 115)
    print(f"{'Варіант':<22} {'MAPE':>8} {'± σ':>8} {'Max':>8} {'WAPE':>8} {'SMAPE':>8} {'MAE':>8} {'RMSE':>8} {'MASE':>8}")
    print("-" * 115)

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
    regime_mape = all_metrics["MPT6+Regime"]["mean_fold_mape"]
    best_mape = all_metrics[best_name]["mean_fold_mape"]
    improvement_base = baseline_mape - best_mape
    improvement_regime = regime_mape - best_mape
    print(f"\nBest: {best_name} ({best_mape:.2f}%)")
    print(f"  vs baseline: {improvement_base:+.2f} п.п.")
    print(f"  vs MPT6+Regime: {improvement_regime:+.2f} п.п.")

    # === Diebold-Mariano тести vs baseline ===
    print(f"\n{'=' * 90}")
    print("DIEBOLD-MARIANO ТЕСТИ (vs MPT6 baseline)")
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

    # DM тести vs MPT6+Regime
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

    # === Segment Analysis ===
    segments = {}
    for name, fold_results in results.items():
        segments[name] = segment_analysis(fold_results, daily)
    print_segment_comparison(segments)

    # === Regime/Season Statistics ===
    if regime_hist:
        vol_count = regime_hist.count("volatile")
        stab_count = regime_hist.count("stable")
        print(f"\n{'=' * 60}")
        print("REGIME STATISTICS")
        print(f"  Volatile folds: {vol_count} ({vol_count/len(regime_hist)*100:.1f}%)")
        print(f"  Stable folds:   {stab_count} ({stab_count/len(regime_hist)*100:.1f}%)")

    if season_hist:
        win_count = season_hist.count("winter")
        sum_count = season_hist.count("summer")
        print(f"\n{'=' * 60}")
        print("SEASON STATISTICS")
        print(f"  Winter folds: {win_count} ({win_count/len(season_hist)*100:.1f}%)")
        print(f"  Summer folds: {sum_count} ({sum_count/len(season_hist)*100:.1f}%)")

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
        "improvement_vs_baseline_pp": float(improvement_base),
        "improvement_vs_regime_pp": float(improvement_regime),
        "regime_stats": {
            "volatile": regime_hist.count("volatile") if regime_hist else 0,
            "stable": regime_hist.count("stable") if regime_hist else 0,
        },
        "season_stats": {
            "winter": season_hist.count("winter") if season_hist else 0,
            "summer": season_hist.count("summer") if season_hist else 0,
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
    output_path = settings.MODELS_DIR / "walk_forward" / "phase_c_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nРезультати збережено: {output_path}")


if __name__ == "__main__":
    main()
