"""
Medium-Term Forecasting: 30-day horizon walk-forward validation.

Two-Tier Architecture:
- Tier 1 (існуючий): 7-day operational forecast (з OTB: 6.11% MAPE)
- Tier 2 (цей скрипт): 30-day strategic forecast (без OTB — OTB покриває лише d+1..d+7)

Моделі:
- Seasonal Naïve (baseline)
- SARIMAX(1,1,1)(1,1,1,7) — forecast steps=30
- ETS (Holt-Winters, additive seasonality) — forecast steps=30
- LightGBM — MultiOutputRegressor з 30 outputs
- CatBoost — MultiOutputRegressor з 30 outputs
- LSTM — Dense(30) output
- STL + LightGBM — seasonal tiling + 30 outputs
- MPT6 ансамбль (global MPT, best з 7-day)

Індустрійні бенчмарки:
- 7-day daily MAPE: 10-15% (OTB-based), 18-22% (pure forecasting)
- 14-day daily MAPE: ~25% (SARIMA, Springer 2021)
- 28-day daily MAPE: 15-25% (MyLighthouse industry standard)

Запуск:
  python scripts/test_medium_term.py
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
from scripts.compare_advanced import build_mpt_ensemble
from src.models.evaluation import mape
from src.config import settings


# ============================================================
# Medium-term horizon
# ============================================================
MEDIUM_HORIZON = 30


def segment_analysis_medium(fold_results, daily, horizon=30):
    """Аналіз помилок за сегментами для medium-term горизонту."""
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

            # Per-horizon position (d+1 .. d+horizon)
            horizon_errors[d].append(ape)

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


def print_horizon_decay(segments_dict, horizon=30):
    """Друк per-horizon decay MAPE для d+1..d+30."""
    names = list(segments_dict.keys())

    print(f"\n{'=' * 120}")
    print("PER-HORIZON DECAY (MAPE% по позиціях d+1..d+30)")
    print("=" * 120)

    # Header
    header = f"{'Day':>5}"
    for name in names:
        header += f" {name[:16]:>16}"
    print(header)
    print("-" * (5 + 17 * len(names)))

    for pos in range(horizon):
        row = f"  d+{pos+1:<2}"
        for name in names:
            val = segments_dict[name]["horizon"].get(pos, 0)
            row += f" {val:>15.2f}%"
        print(row)

    # Також виведемо середні по тижнях
    print(f"\n{'─' * 80}")
    print("СЕРЕДНІ MAPE ПО ТИЖНЯХ:")
    print(f"{'─' * 80}")
    header = f"{'Week':>8}"
    for name in names:
        header += f" {name[:16]:>16}"
    print(header)
    print("-" * (8 + 17 * len(names)))

    for week_idx in range(horizon // 7 + (1 if horizon % 7 > 0 else 0)):
        start_pos = week_idx * 7
        end_pos = min(start_pos + 7, horizon)
        if start_pos >= horizon:
            break

        row = f"  W{week_idx+1} ({start_pos+1}-{end_pos})"
        for name in names:
            week_mapes = [
                segments_dict[name]["horizon"].get(pos, 0)
                for pos in range(start_pos, end_pos)
                if pos in segments_dict[name]["horizon"]
            ]
            avg = np.mean(week_mapes) if week_mapes else 0
            row += f" {avg:>15.2f}%"
        print(row)


def print_demand_analysis(segments_dict):
    """Друк аналізу за рівнем попиту та сезоном."""
    names = list(segments_dict.keys())

    # Demand level
    print(f"\n{'=' * 100}")
    print("DEMAND LEVEL ANALYSIS")
    print("=" * 100)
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
    print(f"\n{'=' * 100}")
    print("SEASON ANALYSIS (MAPE%)")
    print("=" * 100)
    header = f"{'Season':>10}"
    for name in names:
        header += f" {name[:16]:>16}"
    print(header)
    print("-" * (10 + 17 * len(names)))
    for season in ["spring", "summer", "autumn", "winter"]:
        row = f"{season:>10}"
        for name in names:
            val = segments_dict[name]["season"].get(season, 0)
            row += f" {val:>15.2f}%"
        print(row)


def main():
    total_start = time.time()

    print("=" * 80)
    print("MEDIUM-TERM FORECASTING: 30-DAY HORIZON")
    print("Two-Tier Architecture — Tier 2 (Strategic Planning)")
    print("=" * 80)

    # Встановлюємо horizon = 30
    original_horizon = settings.HORIZON
    settings.HORIZON = MEDIUM_HORIZON
    print(f"\n  Horizon: {original_horizon} → {settings.HORIZON} (temporary override)")
    print(f"  OTB features: DISABLED (OTB covers only d+1..d+7)")
    print(f"  External features: ENABLED (weather, trends, holidays)")

    initial_train = INITIAL_TRAIN_SIZE
    results = {}  # name -> fold_results
    timings = {}

    def timed_step(label):
        print(f"\n{'─' * 60}")
        print(f"  {label}")
        print(f"{'─' * 60}")
        return time.time()

    # ================================================================
    # ПІДГОТОВКА ДАНИХ
    # ================================================================
    daily, lstm_cols, selected_features = prepare_data(
        season_features="holidays",
        use_external_features=True,
        use_otb_features=False,
    )
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]

    total_days = len(daily)
    n_folds_expected = len(range(initial_train, total_days - MEDIUM_HORIZON + 1, 7))
    print(f"\n  Очікуваних фолдів: {n_folds_expected}")
    print(f"  RF selected features: {selected_features}")

    # ================================================================
    # БАЗОВІ МОДЕЛІ (30-day)
    # ================================================================
    print("\n" + "=" * 80)
    print("БАЗОВІ МОДЕЛІ (HORIZON=30)")
    print("=" * 80)

    # 1. Seasonal Naïve
    t = timed_step("Seasonal Naïve (30-day)")
    naive_results = run_walk_forward_naive(daily, initial_train)
    results["Naïve"] = naive_results
    timings["Naïve"] = time.time() - t

    # 2. SARIMAX
    t = timed_step("SARIMAX (30-day)")
    sarimax_results = run_walk_forward_sarimax(daily, initial_train)
    results["SARIMAX"] = sarimax_results
    timings["SARIMAX"] = time.time() - t

    # 3. ETS
    t = timed_step("ETS (30-day)")
    ets_results = run_walk_forward_ets(daily, initial_train)
    results["ETS"] = ets_results
    timings["ETS"] = time.time() - t

    # 4. LightGBM
    t = timed_step("LightGBM (mape, 30-day)")
    lgbm_results = run_walk_forward_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    results["LightGBM"] = lgbm_results
    timings["LightGBM"] = time.time() - t

    # 5. CatBoost
    t = timed_step("CatBoost (30-day)")
    catboost_results = run_walk_forward_catboost(
        daily, feature_cols, initial_train, loss_function="RMSE",
    )
    results["CatBoost"] = catboost_results
    timings["CatBoost"] = time.time() - t

    # 6. STL + LightGBM
    t = timed_step("STL + LightGBM (mape, 30-day)")
    stl_results = run_walk_forward_stl_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    results["STL+LGBM"] = stl_results
    timings["STL+LGBM"] = time.time() - t

    # 7. LSTM
    t = timed_step("LSTM+RC (Huber, 30-day)")
    lstm_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    results["LSTM+RC"] = lstm_results
    timings["LSTM+RC"] = time.time() - t

    # ================================================================
    # MPT6 АНСАМБЛЬ (30-day)
    # ================================================================
    print("\n" + "=" * 80)
    print("MPT6 АНСАМБЛЬ (HORIZON=30)")
    print("=" * 80)

    base_mpt6 = OrderedDict([
        ("SARIMAX", sarimax_results),
        ("ETS", ets_results),
        ("LightGBM", lgbm_results),
        ("CatBoost", catboost_results),
        ("LSTM+RC", lstm_results),
        ("STL+LGBM", stl_results),
    ])

    t = timed_step("MPT6 Global (30-day)")
    mpt6_results, mpt6_weights = build_mpt_ensemble(base_mpt6, naive_results)
    results["MPT6"] = mpt6_results
    timings["MPT6"] = time.time() - t

    # ================================================================
    # ЗВЕДЕНА ТАБЛИЦЯ
    # ================================================================
    print("\n" + "=" * 130)
    print("ЗВЕДЕНА ТАБЛИЦЯ — MEDIUM-TERM (30-DAY) WALK-FORWARD VALIDATION")
    print("=" * 130)
    print(f"{'Модель':<16} {'MAPE':>8} {'± σ':>8} {'Median':>8} {'Max':>8} {'WAPE':>8} {'SMAPE':>8} {'MAE':>8} {'RMSE':>8} {'MASE':>8} {'Folds':>6}")
    print("-" * 130)

    all_metrics = {}
    for name, fold_results in results.items():
        metrics = compute_overall_metrics(fold_results, naive_fold_results=naive_results)
        all_metrics[name] = metrics

        mase_str = f"{metrics['pooled_mase']:.4f}" if "pooled_mase" in metrics else "—"
        wape_str = f"{metrics.get('pooled_wape', 0):>7.2f}%"
        smape_str = f"{metrics.get('pooled_smape', 0):>7.2f}%"
        print(
            f"{name:<16} "
            f"{metrics['mean_fold_mape']:>7.2f}% "
            f"{metrics['std_fold_mape']:>7.2f}% "
            f"{metrics['median_fold_mape']:>7.2f}% "
            f"{metrics['max_fold_mape']:>7.2f}% "
            f"{wape_str} "
            f"{smape_str} "
            f"{metrics['pooled_mae']:>7.2f} "
            f"{metrics['pooled_rmse']:>7.2f} "
            f"{mase_str:>8} "
            f"{metrics['n_folds']:>5}"
        )

    # Best
    best_name = min(all_metrics, key=lambda n: all_metrics[n]["mean_fold_mape"])
    best_mape = all_metrics[best_name]["mean_fold_mape"]
    naive_mape = all_metrics["Naïve"]["mean_fold_mape"]
    print(f"\nBest: {best_name} ({best_mape:.2f}%)")
    print(f"  vs Naïve: {naive_mape - best_mape:+.2f} п.п.")

    # ================================================================
    # ПОРІВНЯННЯ З 7-DAY РЕЗУЛЬТАТАМИ
    # ================================================================
    print(f"\n{'=' * 90}")
    print("ПОРІВНЯННЯ З 7-DAY РЕЗУЛЬТАТАМИ")
    print("=" * 90)
    # Hardcoded 7-day results from MEMORY.md (Phase v3 without OTB)
    results_7day = {
        "Naïve":     24.03,  # seasonal naive baseline
        "SARIMAX":   21.06,
        "ETS":       21.92,
        "LightGBM":  20.07,
        "CatBoost":  20.07,
        "LSTM+RC":   22.06,
        "STL+LGBM":  23.21,
        "MPT6":      18.71,
    }
    print(f"{'Модель':<16} {'7-day MAPE':>12} {'30-day MAPE':>13} {'Δ':>8} {'Ratio':>8}")
    print("-" * 60)
    for name in results.keys():
        mape_30 = all_metrics[name]["mean_fold_mape"]
        mape_7 = results_7day.get(name, None)
        if mape_7:
            delta = mape_30 - mape_7
            ratio = mape_30 / mape_7
            print(f"{name:<16} {mape_7:>11.2f}% {mape_30:>12.2f}% {delta:>+7.2f} {ratio:>7.2f}x")
        else:
            print(f"{name:<16} {'—':>12} {mape_30:>12.2f}%")

    # ================================================================
    # ПОРІВНЯННЯ З ІНДУСТРІЙНИМИ БЕНЧМАРКАМИ
    # ================================================================
    print(f"\n{'=' * 90}")
    print("ПОРІВНЯННЯ З ІНДУСТРІЙНИМИ БЕНЧМАРКАМИ")
    print("=" * 90)
    print(f"  Наш результат (30-day): {best_name} = {best_mape:.2f}% MAPE")
    print(f"  Індустрійний бенчмарк (28-day): 15-25% MAPE (MyLighthouse)")
    print(f"  SARIMA бенчмарк (14-day):       ~25% MAPE (Springer 2021)")
    if best_mape <= 25.0:
        print(f"  ✓ Результат в межах індустрійного стандарту")
    elif best_mape <= 35.0:
        print(f"  ~ Результат трохи вище індустрійного стандарту")
    else:
        print(f"  ✗ Результат значно вище індустрійного стандарту")

    # ================================================================
    # DIEBOLD-MARIANO ТЕСТИ
    # ================================================================
    dm_results_list = []

    print(f"\n{'=' * 90}")
    print("DIEBOLD-MARIANO ТЕСТИ (vs Seasonal Naïve)")
    print("=" * 90)
    for name in results.keys():
        if name == "Naïve":
            continue
        dm = diebold_mariano_test(
            naive_results, results[name],
            model_name_1="Naïve", model_name_2=name,
        )
        if dm:
            dm_results_list.append(dm)

    print(f"\n{'=' * 90}")
    print("DIEBOLD-MARIANO ТЕСТИ (vs MPT6)")
    print("=" * 90)
    for name in results.keys():
        if name in ("Naïve", "MPT6"):
            continue
        dm = diebold_mariano_test(
            results["MPT6"], results[name],
            model_name_1="MPT6", model_name_2=name,
        )
        if dm:
            dm_results_list.append(dm)

    # ================================================================
    # PER-HORIZON DECAY ANALYSIS
    # ================================================================
    segments = {}
    for name in ["Naïve", "SARIMAX", "LightGBM", "CatBoost", "MPT6"]:
        if name in results:
            segments[name] = segment_analysis_medium(results[name], daily, MEDIUM_HORIZON)

    print_horizon_decay(segments, MEDIUM_HORIZON)
    print_demand_analysis(segments)

    # ================================================================
    # MPT6 ВАГИ
    # ================================================================
    if mpt6_weights:
        print(f"\n{'=' * 80}")
        print("MPT6 WEIGHT EVOLUTION (30-day)")
        print("=" * 80)
        model_names = list(mpt6_weights[0].keys())
        header = f"{'Fold':>5}"
        for name in model_names:
            header += f" {name[:14]:>14}"
        print(header)
        print("-" * (5 + 15 * len(model_names)))

        # Показати перших 5, останніх 5 та середні ваги
        n_w = len(mpt6_weights)
        show_folds = list(range(min(5, n_w))) + list(range(max(n_w - 5, 5), n_w))
        show_folds = sorted(set(show_folds))

        for fold_idx in show_folds:
            if fold_idx >= n_w:
                continue
            row = f"  {fold_idx:3d}"
            for name in model_names:
                w = mpt6_weights[fold_idx].get(name, 0)
                row += f" {w:>13.1%}"
            print(row)

        # Середні ваги
        print(f"\n  Середні ваги:")
        avg = {}
        for name in model_names:
            avg[name] = np.mean([w.get(name, 0) for w in mpt6_weights])
        row = "    "
        for name in model_names:
            row += f"  {name[:14]}={avg[name]:.1%}"
        print(row)

    # ================================================================
    # TWO-TIER SUMMARY
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TWO-TIER FORECASTING SUMMARY")
    print("=" * 90)
    print(f"  Tier 1 (7-day, operational, +OTB):  6.11% MAPE — операційний RM")
    print(f"  Tier 2 (30-day, strategic, no OTB):  {best_mape:.2f}% MAPE — стратегічне планування")
    print(f"")
    print(f"  Tier 1 use cases: динамічне ціноутворення, управління OTB")
    print(f"  Tier 2 use cases: HR planning, procurement, marketing campaigns")
    print(f"")
    print(f"  Per-week accuracy decay (MPT6):")

    if "MPT6" in segments:
        for week_idx in range(MEDIUM_HORIZON // 7 + (1 if MEDIUM_HORIZON % 7 > 0 else 0)):
            start_pos = week_idx * 7
            end_pos = min(start_pos + 7, MEDIUM_HORIZON)
            if start_pos >= MEDIUM_HORIZON:
                break
            week_mapes = [
                segments["MPT6"]["horizon"].get(pos, 0)
                for pos in range(start_pos, end_pos)
                if pos in segments["MPT6"]["horizon"]
            ]
            avg = np.mean(week_mapes) if week_mapes else 0
            label = f"W{week_idx+1} (d+{start_pos+1}..d+{end_pos})"
            print(f"    {label:<20} {avg:.2f}% MAPE")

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
        "horizon": MEDIUM_HORIZON,
        "metrics": {name: m for name, m in all_metrics.items()},
        "best_variant": best_name,
        "best_mape": float(best_mape),
        "naive_mape": float(naive_mape),
        "improvement_vs_naive_pp": float(naive_mape - best_mape),
        "dm_tests": dm_results_list,
        "comparison_7day": {
            name: {
                "mape_7day": results_7day.get(name),
                "mape_30day": float(all_metrics[name]["mean_fold_mape"]),
                "ratio": float(all_metrics[name]["mean_fold_mape"] / results_7day[name])
                if name in results_7day and results_7day[name]
                else None,
            }
            for name in results.keys()
        },
        "per_horizon_decay": {
            name: {
                str(pos): float(val)
                for pos, val in segments[name]["horizon"].items()
            }
            for name in segments
        },
        "segments": {
            name: {
                "demand": seg["demand"],
                "season": seg["season"],
            }
            for name, seg in segments.items()
        },
        "mpt6_avg_weights": {
            name: float(np.mean([w.get(name, 0) for w in mpt6_weights]))
            for name in (list(mpt6_weights[0].keys()) if mpt6_weights else [])
        },
        "industry_benchmarks": {
            "28day_mylighthouse": "15-25% MAPE",
            "14day_sarima_springer2021": "~25% MAPE",
        },
        "total_time_min": float(total_time / 60),
    }

    output_path = settings.MODELS_DIR / "walk_forward" / "medium_term_30day_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nРезультати збережено: {output_path}")

    # Повертаємо horizon назад
    settings.HORIZON = original_horizon
    print(f"\nHorizon відновлено: {settings.HORIZON}")


if __name__ == "__main__":
    main()
