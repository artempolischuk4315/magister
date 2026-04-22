"""
Generalization Validation: Cross-Hotel + Temporal Stability + Synthetic DGP.

3 виміри валідації:
1. Cross-Property — City vs Resort hotel (різні типи попиту)
2. Temporal Stability — early vs late folds (різні часові періоди)
3. Synthetic Data — контрольований DGP (відомий ground truth)

Конфігурації:
| # | Hotel        | OTB | Мета                    |
|---|--------------|-----|-------------------------|
| 1 | City Hotel   | Ні  | Чисте прогнозування City |
| 2 | Resort Hotel | Ні  | Чисте прогнозування Resort |
| 3 | City Hotel   | Так | OTB валідація City       |
| 4 | Resort Hotel | Так | OTB валідація Resort     |

Запуск:
  PYTHONUNBUFFERED=1 python3 scripts/test_cross_hotel.py
"""
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import pandas as pd
from scipy import stats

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
# HELPERS
# ============================================================

def timed_step(label):
    """Print section header and return start time."""
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"{'─' * 60}")
    return time.time()


def run_all_models(daily, lstm_cols, feature_cols, initial_train, label=""):
    """
    Run all 7 base models + MPT6 ensemble on a given dataset.

    Returns:
        model_results: OrderedDict {model_name: fold_results}
        naive_results: fold results for Naive (needed for MPT/MASE)
        mpt6_results: fold results for MPT6
        mpt6_weights: weight history for MPT6
        timings: dict {model_name: seconds}
    """
    timings = {}
    model_results = OrderedDict()

    # 1. Seasonal Naive
    t = timed_step(f"Seasonal Naive {label}")
    naive_results = run_walk_forward_naive(daily, initial_train)
    model_results["Naive"] = naive_results
    timings["Naive"] = time.time() - t

    # 2. SARIMAX
    t = timed_step(f"SARIMAX {label}")
    sarimax_results = run_walk_forward_sarimax(daily, initial_train)
    model_results["SARIMAX"] = sarimax_results
    timings["SARIMAX"] = time.time() - t

    # 3. ETS
    t = timed_step(f"ETS {label}")
    ets_results = run_walk_forward_ets(daily, initial_train)
    model_results["ETS"] = ets_results
    timings["ETS"] = time.time() - t

    # 4. LightGBM
    t = timed_step(f"LightGBM {label}")
    lgbm_results = run_walk_forward_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    model_results["LightGBM"] = lgbm_results
    timings["LightGBM"] = time.time() - t

    # 5. CatBoost
    t = timed_step(f"CatBoost {label}")
    catboost_results = run_walk_forward_catboost(
        daily, feature_cols, initial_train, loss_function="RMSE",
    )
    model_results["CatBoost"] = catboost_results
    timings["CatBoost"] = time.time() - t

    # 6. STL+LightGBM
    t = timed_step(f"STL+LightGBM {label}")
    stl_results = run_walk_forward_stl_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    model_results["STL+LGBM"] = stl_results
    timings["STL+LGBM"] = time.time() - t

    # 7. LSTM+RC
    t = timed_step(f"LSTM+RC {label}")
    lstm_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    model_results["LSTM+RC"] = lstm_results
    timings["LSTM+RC"] = time.time() - t

    # 8. MPT6
    t = timed_step(f"MPT6 {label}")
    base_mpt6 = OrderedDict([
        ("SARIMAX", sarimax_results),
        ("ETS", ets_results),
        ("LightGBM", lgbm_results),
        ("CatBoost", catboost_results),
        ("LSTM+RC", lstm_results),
        ("STL+LightGBM", stl_results),
    ])
    mpt6_results, mpt6_weights = build_mpt_ensemble(base_mpt6, naive_results)
    model_results["MPT6"] = mpt6_results
    timings["MPT6"] = time.time() - t

    return model_results, naive_results, mpt6_results, mpt6_weights, timings


def get_fold_mapes(fold_results):
    """Extract per-fold MAPE list from fold results."""
    return [f["fold_mape"] for f in fold_results]


def temporal_stability_analysis(model_results, naive_results, label=""):
    """
    Temporal stability: порівняння early vs late folds.

    Розбиває фолди на дві рівні половини і порівнює MAPE.
    Використовує Wilcoxon signed-rank test для статистичної значущості.
    """
    print(f"\n{'=' * 90}")
    print(f"TEMPORAL STABILITY ANALYSIS — {label}")
    print("=" * 90)

    n_folds = len(naive_results)
    mid = n_folds // 2

    # Dates of early vs late folds
    early_dates = [naive_results[i]["dates"][0] for i in range(mid)]
    late_dates = [naive_results[i]["dates"][0] for i in range(mid, n_folds)]
    print(f"  Total folds: {n_folds}")
    print(f"  Early folds (0-{mid-1}): {early_dates[0]} — {early_dates[-1]}")
    print(f"  Late folds ({mid}-{n_folds-1}): {late_dates[0]} — {late_dates[-1]}")

    print(f"\n  {'Model':<16} {'Early MAPE':>12} {'Late MAPE':>12} {'Delta':>8} {'Wilcoxon p':>12} {'Stable?':>8}")
    print("  " + "-" * 72)

    temporal_results = {}
    for name, fold_results in model_results.items():
        fold_mapes = get_fold_mapes(fold_results)
        early_mapes = fold_mapes[:mid]
        late_mapes = fold_mapes[mid:n_folds]

        early_mean = np.mean(early_mapes)
        late_mean = np.mean(late_mapes)
        delta = late_mean - early_mean

        # Wilcoxon signed-rank test (paired, non-parametric)
        try:
            stat, p_value = stats.wilcoxon(early_mapes[:min(len(early_mapes), len(late_mapes))],
                                            late_mapes[:min(len(early_mapes), len(late_mapes))])
        except ValueError:
            p_value = 1.0

        stable = abs(delta) < 3.0 and p_value > 0.05
        stable_str = "Yes" if stable else "NO"

        print(f"  {name:<16} {early_mean:>11.2f}% {late_mean:>11.2f}% {delta:>+7.2f} {p_value:>11.4f} {stable_str:>8}")

        temporal_results[name] = {
            "early_mape": float(early_mean),
            "late_mape": float(late_mean),
            "delta_pp": float(delta),
            "wilcoxon_p": float(p_value),
            "stable": stable,
        }

    return temporal_results


# ============================================================
# PART 3: SYNTHETIC HOTEL VALIDATION
# ============================================================

def generate_synthetic_hotel(n_days=793, base=100, weekly_amp=15,
                              annual_amp=20, noise_std=8, trend=0, seed=42):
    """
    Generate synthetic hotel demand with known DGP.

    DGP: demand = base + weekly_sin + annual_sin + trend*t + noise
    """
    np.random.seed(seed)
    t = np.arange(n_days)
    weekly = weekly_amp * np.sin(2 * np.pi * t / 7)
    annual = annual_amp * np.sin(2 * np.pi * (t - 180) / 365.25)  # peak in summer
    noise = np.random.normal(0, noise_std, n_days)
    demand = base + weekly + annual + trend * t + noise
    demand = np.maximum(demand, 1).astype(int)
    return demand


def create_synthetic_daily(demand, start_date="2015-07-01"):
    """
    Create a daily DataFrame from synthetic demand, matching real data schema.

    Generates basic temporal features needed for ML models.
    """
    n_days = len(demand)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")
    daily = pd.DataFrame({"date": dates, "demand": demand})

    # Temporal features (matching feature_engineering output)
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)

    # Lag features
    for lag in [1, 7, 14, 21, 28]:
        daily[f"demand_lag_{lag}"] = daily["demand"].shift(lag)

    # Rolling features
    for w in [7, 14, 28]:
        daily[f"demand_rolling_mean_{w}"] = daily["demand"].rolling(w).mean()
        daily[f"demand_rolling_std_{w}"] = daily["demand"].rolling(w).std()

    # EWMA
    daily["demand_ewma_7"] = daily["demand"].ewm(span=7).mean()

    # Fill NaN from lags/rolling
    daily = daily.bfill().ffill()
    daily = daily.fillna(0)

    return daily


def run_synthetic_validation(synth_name, demand, noise_std, base, initial_train=400):
    """Run walk-forward on synthetic data with a subset of models."""
    print(f"\n{'=' * 70}")
    print(f"SYNTHETIC HOTEL: {synth_name}")
    print(f"  base={base}, noise_std={noise_std}, noise_floor={noise_std/base*100:.1f}%")
    print("=" * 70)

    daily = create_synthetic_daily(demand)
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
    timings = {}
    model_results = OrderedDict()

    # 1. Seasonal Naive
    t = timed_step(f"Naive ({synth_name})")
    naive_results = run_walk_forward_naive(daily, initial_train)
    model_results["Naive"] = naive_results
    timings["Naive"] = time.time() - t

    # 2. LightGBM
    t = timed_step(f"LightGBM ({synth_name})")
    lgbm_results = run_walk_forward_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    model_results["LightGBM"] = lgbm_results
    timings["LightGBM"] = time.time() - t

    # 3. CatBoost
    t = timed_step(f"CatBoost ({synth_name})")
    catboost_results = run_walk_forward_catboost(
        daily, feature_cols, initial_train, loss_function="RMSE",
    )
    model_results["CatBoost"] = catboost_results
    timings["CatBoost"] = time.time() - t

    # 4. LSTM+RC
    lstm_cols = ["demand"] + feature_cols[:8]  # Use top features
    t = timed_step(f"LSTM+RC ({synth_name})")
    lstm_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    model_results["LSTM+RC"] = lstm_results
    timings["LSTM+RC"] = time.time() - t

    # 5. MPT4 ensemble
    t = timed_step(f"MPT4 ({synth_name})")
    base_mpt4 = OrderedDict([
        ("LightGBM", lgbm_results),
        ("CatBoost", catboost_results),
        ("LSTM+RC", lstm_results),
        ("Naive", naive_results),
    ])
    mpt4_results, mpt4_weights = build_mpt_ensemble(base_mpt4, naive_results)
    model_results["MPT4"] = mpt4_results
    timings["MPT4"] = time.time() - t

    # Results table
    noise_floor = noise_std / base * 100
    print(f"\n{'=' * 90}")
    print(f"RESULTS — {synth_name} (noise floor: {noise_floor:.1f}%)")
    print("=" * 90)
    print(f"  {'Model':<16} {'MAPE':>8} {'± σ':>8} {'Max':>8} {'MAE':>8} {'RMSE':>8} {'Gap to NF':>10}")
    print("  " + "-" * 68)

    metrics_all = {}
    for name, fold_results in model_results.items():
        m = compute_overall_metrics(fold_results, naive_fold_results=naive_results)
        metrics_all[name] = m
        gap = m["mean_fold_mape"] - noise_floor
        print(
            f"  {name:<16} {m['mean_fold_mape']:>7.2f}% {m['std_fold_mape']:>7.2f}% "
            f"{m['max_fold_mape']:>7.2f}% {m['pooled_mae']:>7.2f} {m['pooled_rmse']:>7.2f} "
            f"{gap:>+9.2f}pp"
        )

    best_name = min(metrics_all, key=lambda n: metrics_all[n]["mean_fold_mape"])
    best_mape = metrics_all[best_name]["mean_fold_mape"]
    print(f"\n  Best: {best_name} ({best_mape:.2f}%), noise floor: {noise_floor:.1f}%")
    print(f"  Gap to noise floor: {best_mape - noise_floor:+.2f}pp")

    # MPT4 vs best individual
    mpt4_mape = metrics_all["MPT4"]["mean_fold_mape"]
    individuals = {k: v for k, v in metrics_all.items() if k != "MPT4"}
    best_individual_name = min(individuals, key=lambda n: individuals[n]["mean_fold_mape"])
    best_individual_mape = individuals[best_individual_name]["mean_fold_mape"]
    mpt4_advantage = best_individual_mape - mpt4_mape
    print(f"  MPT4 vs best individual ({best_individual_name}): {mpt4_advantage:+.2f}pp")

    return {
        "synth_name": synth_name,
        "base": base,
        "noise_std": noise_std,
        "noise_floor_pct": noise_floor,
        "metrics": {n: {
            "mape": m["mean_fold_mape"],
            "std": m["std_fold_mape"],
            "max": m["max_fold_mape"],
        } for n, m in metrics_all.items()},
        "best_model": best_name,
        "best_mape": float(best_mape),
        "mpt4_advantage_pp": float(mpt4_advantage),
        "timings": {k: float(v) for k, v in timings.items()},
    }


# ============================================================
# MAIN
# ============================================================

def main():
    total_start = time.time()
    print("=" * 80)
    print("GENERALIZATION VALIDATION")
    print("Cross-Hotel + Temporal Stability + Synthetic DGP")
    print("=" * 80)

    initial_train = INITIAL_TRAIN_SIZE
    output = {}

    # ================================================================
    # PART 1: CROSS-HOTEL VALIDATION
    # ================================================================
    configs = [
        ("City Hotel", False),
        ("Resort Hotel", False),
        ("City Hotel", True),
        ("Resort Hotel", True),
    ]

    all_hotel_results = {}   # (hotel, otb) -> model_results
    all_hotel_metrics = {}   # (hotel, otb) -> {model: metrics}
    all_hotel_timings = {}
    all_temporal = {}

    for hotel_type, use_otb in configs:
        config_label = f"{hotel_type} {'+ OTB' if use_otb else '(no OTB)'}"
        config_start = time.time()

        print(f"\n{'#' * 80}")
        print(f"  CONFIG: {config_label}")
        print(f"{'#' * 80}")

        # Prepare data
        import mlflow
        active_run = mlflow.active_run()
        if active_run:
            mlflow.end_run()

        daily, lstm_cols, selected_features = prepare_data(
            season_features="holidays",
            hotel_type=hotel_type,
            use_external_features=True,
            use_otb_features=use_otb,
        )
        feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]

        print(f"\n  Dataset: {len(daily)} days, mean demand: {daily['demand'].mean():.1f}")
        print(f"  RF features: {selected_features}")
        if use_otb:
            otb_feats = [f for f in selected_features if f.startswith("otb_")]
            print(f"  OTB in RF: {otb_feats}")

        # Run all models
        model_results, naive_results, mpt6_results, mpt6_weights, timings = \
            run_all_models(daily, lstm_cols, feature_cols, initial_train, label=config_label)

        # Compute metrics
        config_metrics = {}
        for name, fold_results in model_results.items():
            m = compute_overall_metrics(fold_results, naive_fold_results=naive_results)
            config_metrics[name] = m

        key = (hotel_type, use_otb)
        all_hotel_results[key] = model_results
        all_hotel_metrics[key] = config_metrics
        all_hotel_timings[key] = timings

        # Temporal stability (per config)
        temporal = temporal_stability_analysis(model_results, naive_results, label=config_label)
        all_temporal[f"{hotel_type}_otb={use_otb}"] = temporal

        config_time = time.time() - config_start
        print(f"\n  Config time: {config_time/60:.1f} min")

    # ================================================================
    # CROSS-HOTEL COMPARISON TABLE
    # ================================================================
    print(f"\n{'=' * 130}")
    print("CROSS-HOTEL MAPE COMPARISON TABLE")
    print("=" * 130)

    # Reference values from MEMORY.md (Combined results v3)
    combined_ref = {
        "Naive": 24.03, "SARIMAX": 21.06, "ETS": 21.92,
        "LightGBM": 20.07, "CatBoost": 20.07, "LSTM+RC": 22.06,
        "STL+LGBM": 23.21, "MPT6": 18.71,
    }
    combined_otb_ref = {
        "LightGBM": 5.93, "CatBoost": 5.77, "LSTM+RC": 22.73,
        "STL+LGBM": 17.14, "MPT6": 6.11,
    }

    model_names = ["Naive", "SARIMAX", "ETS", "LightGBM", "CatBoost",
                    "LSTM+RC", "STL+LGBM", "MPT6"]

    # No-OTB table
    print(f"\n  --- WITHOUT OTB ---")
    print(f"  {'Model':<16} {'City':>10} {'Resort':>10} {'Combined*':>12} {'City-Resort':>12}")
    print("  " + "-" * 62)
    for name in model_names:
        city_m = all_hotel_metrics.get(("City Hotel", False), {}).get(name, {})
        resort_m = all_hotel_metrics.get(("Resort Hotel", False), {}).get(name, {})
        city_mape = city_m.get("mean_fold_mape", 0)
        resort_mape = resort_m.get("mean_fold_mape", 0)
        combined_mape = combined_ref.get(name, 0)
        delta = city_mape - resort_mape
        print(f"  {name:<16} {city_mape:>9.2f}% {resort_mape:>9.2f}% {combined_mape:>11.2f}% {delta:>+11.2f}")

    # OTB table
    print(f"\n  --- WITH OTB ---")
    print(f"  {'Model':<16} {'City+OTB':>10} {'Resort+OTB':>12} {'Combined+OTB*':>14}")
    print("  " + "-" * 52)
    for name in model_names:
        city_m = all_hotel_metrics.get(("City Hotel", True), {}).get(name, {})
        resort_m = all_hotel_metrics.get(("Resort Hotel", True), {}).get(name, {})
        city_mape = city_m.get("mean_fold_mape", 0)
        resort_mape = resort_m.get("mean_fold_mape", 0)
        combined_mape = combined_otb_ref.get(name, 0)
        print(f"  {name:<16} {city_mape:>9.2f}% {resort_mape:>11.2f}% {combined_mape:>13.2f}%")

    # ================================================================
    # OTB IMPACT PER HOTEL
    # ================================================================
    print(f"\n{'=' * 90}")
    print("OTB IMPACT PER HOTEL (no-OTB -> +OTB)")
    print("=" * 90)
    print(f"  {'Model':<16} {'City no-OTB':>12} {'City +OTB':>12} {'Delta':>8} {'Resort no-OTB':>14} {'Resort +OTB':>14} {'Delta':>8}")
    print("  " + "-" * 82)
    for name in model_names:
        city_no = all_hotel_metrics.get(("City Hotel", False), {}).get(name, {}).get("mean_fold_mape", 0)
        city_otb = all_hotel_metrics.get(("City Hotel", True), {}).get(name, {}).get("mean_fold_mape", 0)
        resort_no = all_hotel_metrics.get(("Resort Hotel", False), {}).get(name, {}).get("mean_fold_mape", 0)
        resort_otb = all_hotel_metrics.get(("Resort Hotel", True), {}).get(name, {}).get("mean_fold_mape", 0)
        delta_city = city_otb - city_no
        delta_resort = resort_otb - resort_no
        print(
            f"  {name:<16} {city_no:>11.2f}% {city_otb:>11.2f}% {delta_city:>+7.2f} "
            f"{resort_no:>13.2f}% {resort_otb:>13.2f}% {delta_resort:>+7.2f}"
        )

    # ================================================================
    # MODEL RANKING CONSISTENCY (Spearman)
    # ================================================================
    print(f"\n{'=' * 90}")
    print("MODEL RANKING CONSISTENCY (Spearman rank correlation)")
    print("=" * 90)

    # No-OTB ranking
    city_mapes = [all_hotel_metrics.get(("City Hotel", False), {}).get(n, {}).get("mean_fold_mape", 99)
                   for n in model_names]
    resort_mapes = [all_hotel_metrics.get(("Resort Hotel", False), {}).get(n, {}).get("mean_fold_mape", 99)
                     for n in model_names]
    rho, p_val = stats.spearmanr(city_mapes, resort_mapes)
    print(f"  No-OTB: Spearman rho = {rho:.4f}, p = {p_val:.4f}")
    if rho > 0.7 and p_val < 0.05:
        print(f"  -> Model ranking is CONSISTENT across hotel types (rho > 0.7, p < 0.05)")
    else:
        print(f"  -> Model ranking is NOT consistent (rho={rho:.2f})")

    # OTB ranking
    city_mapes_otb = [all_hotel_metrics.get(("City Hotel", True), {}).get(n, {}).get("mean_fold_mape", 99)
                       for n in model_names]
    resort_mapes_otb = [all_hotel_metrics.get(("Resort Hotel", True), {}).get(n, {}).get("mean_fold_mape", 99)
                         for n in model_names]
    rho_otb, p_otb = stats.spearmanr(city_mapes_otb, resort_mapes_otb)
    print(f"  +OTB:   Spearman rho = {rho_otb:.4f}, p = {p_otb:.4f}")

    ranking_results = {
        "no_otb": {"spearman_rho": float(rho), "p_value": float(p_val)},
        "with_otb": {"spearman_rho": float(rho_otb), "p_value": float(p_otb)},
    }

    # ================================================================
    # MPT6 ADVANTAGE (DM tests)
    # ================================================================
    print(f"\n{'=' * 90}")
    print("MPT6 ADVANTAGE — DM TESTS")
    print("=" * 90)

    dm_results = []
    for hotel_type, use_otb in configs:
        key = (hotel_type, use_otb)
        results = all_hotel_results.get(key, {})
        config_label = f"{hotel_type} {'+ OTB' if use_otb else ''}"

        if "MPT6" not in results or "Naive" not in results:
            continue

        # MPT6 vs Naive
        dm = diebold_mariano_test(
            results["Naive"], results["MPT6"],
            model_name_1="Naive", model_name_2="MPT6",
        )
        if dm:
            dm["config"] = config_label
            dm_results.append(dm)

        # MPT6 vs best individual
        config_metrics = all_hotel_metrics[key]
        individuals = {k: v for k, v in config_metrics.items()
                       if k not in ("MPT6", "Naive")}
        if individuals:
            best_ind_name = min(individuals, key=lambda n: individuals[n]["mean_fold_mape"])
            dm2 = diebold_mariano_test(
                results[best_ind_name], results["MPT6"],
                model_name_1=best_ind_name, model_name_2="MPT6",
            )
            if dm2:
                dm2["config"] = config_label
                dm_results.append(dm2)
                mpt6_mape = config_metrics["MPT6"]["mean_fold_mape"]
                best_ind_mape = individuals[best_ind_name]["mean_fold_mape"]
                print(f"  {config_label}: MPT6 ({mpt6_mape:.2f}%) vs {best_ind_name} ({best_ind_mape:.2f}%)")

    # ================================================================
    # TEMPORAL STABILITY SUMMARY
    # ================================================================
    print(f"\n{'=' * 90}")
    print("TEMPORAL STABILITY SUMMARY")
    print("=" * 90)
    for config_name, temporal in all_temporal.items():
        n_stable = sum(1 for v in temporal.values() if v.get("stable", False))
        n_total = len(temporal)
        print(f"  {config_name}: {n_stable}/{n_total} models temporally stable")

    # ================================================================
    # PART 3: SYNTHETIC HOTEL VALIDATION
    # ================================================================
    print(f"\n{'#' * 80}")
    print("  SYNTHETIC HOTEL VALIDATION")
    print(f"{'#' * 80}")

    synth_configs = [
        ("Synth-Stable", dict(base=100, weekly_amp=15, annual_amp=20, noise_std=8, trend=0, seed=42)),
        ("Synth-Volatile", dict(base=60, weekly_amp=25, annual_amp=15, noise_std=18, trend=0.02, seed=123)),
        ("Synth-Resort", dict(base=40, weekly_amp=10, annual_amp=30, noise_std=10, trend=0, seed=77)),
    ]

    synth_results = []
    for name, params in synth_configs:
        demand = generate_synthetic_hotel(n_days=793, **params)
        result = run_synthetic_validation(name, demand, params["noise_std"], params["base"])
        synth_results.append(result)

    # Synthetic summary
    print(f"\n{'=' * 90}")
    print("SYNTHETIC VALIDATION SUMMARY")
    print("=" * 90)
    print(f"  {'Hotel':<18} {'Noise Floor':>12} {'Best MAPE':>10} {'Best Model':>12} {'MPT4 adv':>10}")
    print("  " + "-" * 64)
    for r in synth_results:
        print(
            f"  {r['synth_name']:<18} {r['noise_floor_pct']:>11.1f}% "
            f"{r['best_mape']:>9.2f}% {r['best_model']:>12} "
            f"{r['mpt4_advantage_pp']:>+9.2f}pp"
        )

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    total_time = time.time() - total_start

    print(f"\n{'=' * 90}")
    print("GENERALIZATION VALIDATION — FINAL SUMMARY")
    print("=" * 90)

    # Cross-hotel
    for use_otb_flag in [False, True]:
        otb_label = "+OTB" if use_otb_flag else "no OTB"
        city_mpt6 = all_hotel_metrics.get(("City Hotel", use_otb_flag), {}).get("MPT6", {}).get("mean_fold_mape", 0)
        resort_mpt6 = all_hotel_metrics.get(("Resort Hotel", use_otb_flag), {}).get("MPT6", {}).get("mean_fold_mape", 0)
        combined_mpt6 = combined_ref.get("MPT6", 0) if not use_otb_flag else combined_otb_ref.get("MPT6", 0)
        print(f"\n  MPT6 MAPE ({otb_label}):")
        print(f"    City Hotel:    {city_mpt6:.2f}%")
        print(f"    Resort Hotel:  {resort_mpt6:.2f}%")
        print(f"    Combined*:     {combined_mpt6:.2f}%")

    print(f"\n  Total compute time: {total_time/60:.1f} min")

    # ================================================================
    # SAVE RESULTS
    # ================================================================
    output = {
        "cross_hotel_metrics": {
            f"{h}_otb={o}": {
                name: {
                    "mape": m.get("mean_fold_mape", 0),
                    "std": m.get("std_fold_mape", 0),
                    "max": m.get("max_fold_mape", 0),
                    "wape": m.get("pooled_wape", 0),
                    "mase": m.get("pooled_mase", 0),
                }
                for name, m in metrics.items()
            }
            for (h, o), metrics in all_hotel_metrics.items()
        },
        "combined_reference": {"no_otb": combined_ref, "with_otb": combined_otb_ref},
        "ranking_consistency": ranking_results,
        "temporal_stability": all_temporal,
        "dm_tests": dm_results,
        "synthetic_validation": synth_results,
        "total_time_min": float(total_time / 60),
    }

    output_path = settings.MODELS_DIR / "walk_forward" / "cross_hotel_validation_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nResults saved: {output_path}")


if __name__ == "__main__":
    main()
