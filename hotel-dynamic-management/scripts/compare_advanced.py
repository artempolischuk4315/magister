"""
Порівняльний аналіз розширених підходів до ансамблювання v3.

Нові підходи:
1. MPT-ансамбль (Modern Portfolio Theory) — мінімізація дисперсії помилок
2. MPT + Residual Correction — RC постпроцесинг на MPT ансамблі
3. Stacking з мета-моделлю (LightGBM / Ridge) — контекстно-залежне комбінування
4. STL + LightGBM — декомпозиція + моделювання залишку
5. CatBoost — альтернатива LightGBM з ordered boosting
6. Prediction clipping — обмеження екстремальних прогнозів

v3 зміни:
- Зовнішні ознаки (погода, Google Trends, свята сусідніх країн)
- Оптимізовані loss functions (LightGBM objective='mape')
- WAPE/SMAPE метрики у зведеній таблиці

Базові моделі: SARIMAX, ETS, LightGBM, CatBoost, LSTM+RC, STL+LightGBM
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from scripts.walk_forward_validation import (
    prepare_data,
    run_walk_forward_naive,
    run_walk_forward_sarimax,
    run_walk_forward_ets,
    run_walk_forward_lgbm,
    run_walk_forward_catboost,
    run_walk_forward,
    run_walk_forward_stl_lgbm,
    run_walk_forward_ensemble,
    compute_overall_metrics,
    diebold_mariano_test,
    apply_residual_correction,
    get_season,
    INITIAL_TRAIN_SIZE,
    MIN_CORRECTION_FOLDS,
)
from src.models.evaluation import mape, conformal_prediction_intervals, adaptive_conformal_intervals
from src.config import settings


# ============================================================
# MPT Ensemble (Modern Portfolio Theory)
# ============================================================

def mpt_optimize_weights(error_matrix):
    """
    Оптимізація ваг ансамблю за Modern Portfolio Theory (Markowitz).

    Мінімізує дисперсію зваженого портфеля помилок:
        min w^T * Sigma * w
        s.t. sum(w) = 1, w >= 0

    Параметри:
        error_matrix: np.ndarray shape (n_samples, n_models) — помилки прогнозів

    Повертає:
        weights: np.ndarray shape (n_models,)
    """
    n_models = error_matrix.shape[1]

    # Коваріаційна матриця помилок
    cov = np.cov(error_matrix, rowvar=False)

    # Регуляризація: додаємо малий діагональний елемент для стабільності
    cov += np.eye(n_models) * 1e-6

    def portfolio_variance(w):
        return w @ cov @ w

    # Constraints
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n_models
    w0 = np.ones(n_models) / n_models

    result = minimize(
        portfolio_variance,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if result.success:
        return result.x
    else:
        return w0  # fallback: equal weights


def build_mpt_ensemble(
    base_results_dict, naive_results,
    residual_correction=False, residual_alpha=0.5,
    clip_quantiles=None,
    horizon_debiasing=False, debiasing_alpha=0.5,
):
    """
    Walk-forward MPT ансамбль: на кожному фолді ваги обчислюються
    ТІЛЬКИ з попередніх фолдів (без data leakage).

    Параметри:
        base_results_dict: OrderedDict {"model_name": fold_results_list}
        naive_results: результати Seasonal Naïve (для MASE)
        residual_correction: чи застосовувати RC постпроцесинг на MPT ансамблі
        residual_alpha: коефіцієнт згладжування для RC
        clip_quantiles: tuple (low, high) для clipping прогнозів, e.g. (0.05, 0.95)
            Обмежує прогнози діапазоном [Q_low, Q_high] actual попередніх фолдів
        horizon_debiasing: чи коригувати систематичний bias per horizon position (d=0..6)
        debiasing_alpha: коефіцієнт згладжування для debiasing (0..1); менше = обережніше

    Повертає:
        mpt_fold_results: список з результатами MPT-ансамблю
        weight_history: список ваг для кожного фолду
    """
    model_names = list(base_results_dict.keys())
    n_models = len(model_names)
    all_fold_results = list(base_results_dict.values())

    n_folds = min(len(fr) for fr in all_fold_results)
    MIN_WARMUP = 5  # фолдів перед MPT (потрібна коваріаційна матриця)

    mpt_fold_results = []
    weight_history = []

    # Історія помилок per-day для коваріації
    error_history = {name: [] for name in model_names}

    # RC: таблиця залишків (season, is_weekend) -> list of residuals
    residual_table = defaultdict(list)

    # Clipping: історія actual для обчислення квантилів
    actual_history = []

    # Horizon debiasing: per-position bias history (position 0..horizon-1)
    MIN_DEBIASING_SAMPLES = 35  # ~5 фолдів * 7 днів
    horizon_bias_history = defaultdict(list)

    for fold_idx in range(n_folds):
        actual = all_fold_results[0][fold_idx]["actual"]
        dates = all_fold_results[0][fold_idx]["dates"]

        preds = {}
        for i, name in enumerate(model_names):
            preds[name] = all_fold_results[i][fold_idx]["predicted"]

        if fold_idx < MIN_WARMUP:
            # Equal weights до накопичення достатньої історії
            weights = np.ones(n_models) / n_models
        else:
            # MPT: побудова матриці помилок з попередніх фолдів
            error_matrix = np.column_stack([
                np.array(error_history[name]) for name in model_names
            ])
            weights = mpt_optimize_weights(error_matrix)

        # Зважений прогноз
        pred_ensemble = np.zeros_like(actual, dtype=float)
        for i, name in enumerate(model_names):
            pred_ensemble += weights[i] * preds[name]
        pred_ensemble = np.maximum(pred_ensemble, 0)

        # Зберігаємо нескоригований прогноз для bias accumulation
        pred_before_debiasing = pred_ensemble.copy()

        # Horizon debiasing: коригуємо bias per horizon position
        if horizon_debiasing:
            for d in range(len(pred_ensemble)):
                pos = d % 7  # horizon position 0..6
                if len(horizon_bias_history[pos]) >= MIN_DEBIASING_SAMPLES:
                    median_bias = np.median(horizon_bias_history[pos])
                    pred_ensemble[d] += median_bias * debiasing_alpha
            pred_ensemble = np.maximum(pred_ensemble, 0)

        # Prediction clipping (обмеження екстремальних прогнозів)
        if clip_quantiles is not None and len(actual_history) > 0:
            all_hist = np.concatenate(actual_history)
            q_low = np.quantile(all_hist, clip_quantiles[0])
            q_high = np.quantile(all_hist, clip_quantiles[1])
            pred_ensemble = np.clip(pred_ensemble, q_low, q_high)

        # Residual Correction на MPT ансамблі
        pred_uncorrected = pred_ensemble.copy()
        if residual_correction and fold_idx >= MIN_CORRECTION_FOLDS:
            pred_ensemble = apply_residual_correction(
                pred_ensemble, dates, residual_table, residual_alpha,
            )

        fold_mape = mape(actual, pred_ensemble)

        mpt_fold_results.append({
            "fold": fold_idx,
            "train_end": all_fold_results[0][fold_idx]["train_end"],
            "fold_mape": fold_mape,
            "dates": dates,
            "actual": actual,
            "predicted": pred_ensemble,
        })
        weight_history.append(dict(zip(model_names, weights)))

        # Накопичення per-day помилок для наступного фолду
        for name in model_names:
            errors = actual - preds[name]  # signed errors
            error_history[name].extend(errors.tolist())

        # Накопичення bias для horizon debiasing (з нескоригованого прогнозу)
        if horizon_debiasing:
            for d in range(len(actual)):
                pos = d % 7
                horizon_bias_history[pos].append(
                    float(actual[d] - pred_before_debiasing[d])
                )

        # Накопичення залишків від нескоригованого прогнозу для RC
        if residual_correction:
            for d in range(len(actual)):
                date = pd.Timestamp(dates[d])
                season = get_season(date.month)
                is_weekend = date.dayofweek in (5, 6)
                bucket = (season, is_weekend)
                residual_table[bucket].append(
                    float(actual[d] - pred_uncorrected[d])
                )

        # Накопичення actual для clipping
        actual_history.append(actual)

    return mpt_fold_results, weight_history


# ============================================================
# Regime-Adaptive MPT Ensemble
# ============================================================

def build_mpt_ensemble_regime(
    base_results_dict, naive_results, daily,
    residual_correction=False, residual_alpha=0.5,
    horizon_debiasing=False, debiasing_alpha=0.5,
):
    """
    Regime-Adaptive MPT: окремі ваги для volatile та stable режимів.

    Режим визначається за demand_std_7 з останнього тренувального дня
    (не тестових дат — запобігання data leakage).

    Volatile: demand_std_7 > rolling median → більша невизначеність
    Stable: demand_std_7 <= rolling median → стабільніший попит

    Ідея: різні моделі краще працюють у різних режимах волатильності.
    Наприклад, статистичні моделі (SARIMAX, ETS) стабільніші при low vol,
    а ML моделі (LSTM, CatBoost) краще адаптуються при high vol.

    Параметри:
        base_results_dict: OrderedDict {"model_name": fold_results_list}
        naive_results: результати Seasonal Naïve (для MASE)
        daily: DataFrame з demand_std_7
        residual_correction: чи застосовувати RC
        residual_alpha: коефіцієнт RC
        horizon_debiasing: чи коригувати horizon bias
        debiasing_alpha: коефіцієнт debiasing

    Повертає:
        (mpt_fold_results, weight_history, regime_history)
    """
    model_names = list(base_results_dict.keys())
    n_models = len(model_names)
    all_fold_results = list(base_results_dict.values())

    n_folds = min(len(fr) for fr in all_fold_results)
    MIN_WARMUP = 5
    MIN_REGIME_SAMPLES = 35  # мін. per-day samples для режиму
    MIN_DEBIASING_SAMPLES = 35

    mpt_fold_results = []
    weight_history = []
    regime_history = []

    # Per-regime error histories
    regime_error_history = {
        "volatile": {name: [] for name in model_names},
        "stable": {name: [] for name in model_names},
    }
    # Global fallback
    global_error_history = {name: [] for name in model_names}

    # RC tables per regime
    residual_table = defaultdict(list)

    # Horizon debiasing
    horizon_bias_history = defaultdict(list)

    # Volatility series для median threshold
    vol_history = []

    # Перевірка наявності demand_std_7
    has_vol = "demand_std_7" in daily.columns

    for fold_idx in range(n_folds):
        actual = all_fold_results[0][fold_idx]["actual"]
        dates = all_fold_results[0][fold_idx]["dates"]
        train_end = all_fold_results[0][fold_idx]["train_end"]

        preds = {}
        for i, name in enumerate(model_names):
            preds[name] = all_fold_results[i][fold_idx]["predicted"]

        # Визначення режиму з останнього тренувального дня
        if has_vol and train_end > 0:
            last_train_idx = train_end - 1
            vol = daily.iloc[last_train_idx].get("demand_std_7", np.nan)
        else:
            vol = np.nan

        if np.isnan(vol) or len(vol_history) < MIN_WARMUP:
            regime = "stable"  # default
        else:
            vol_median = np.median(vol_history)
            regime = "volatile" if vol > vol_median else "stable"

        vol_history.append(vol if not np.isnan(vol) else 0.0)
        regime_history.append(regime)

        # Вибір error history для MPT
        regime_errors = regime_error_history[regime]
        regime_n_samples = min(
            len(regime_errors[name]) for name in model_names
        ) if model_names else 0

        if fold_idx < MIN_WARMUP:
            weights = np.ones(n_models) / n_models
        elif regime_n_samples >= MIN_REGIME_SAMPLES:
            # Regime-specific MPT
            error_matrix = np.column_stack([
                np.array(regime_errors[name]) for name in model_names
            ])
            weights = mpt_optimize_weights(error_matrix)
        else:
            # Fallback: global MPT
            global_n = min(
                len(global_error_history[name]) for name in model_names
            )
            if global_n >= MIN_WARMUP * 7:
                error_matrix = np.column_stack([
                    np.array(global_error_history[name]) for name in model_names
                ])
                weights = mpt_optimize_weights(error_matrix)
            else:
                weights = np.ones(n_models) / n_models

        # Зважений прогноз
        pred_ensemble = np.zeros_like(actual, dtype=float)
        for i, name in enumerate(model_names):
            pred_ensemble += weights[i] * preds[name]
        pred_ensemble = np.maximum(pred_ensemble, 0)

        pred_before_debiasing = pred_ensemble.copy()

        # Horizon debiasing
        if horizon_debiasing:
            for d in range(len(pred_ensemble)):
                pos = d % 7
                if len(horizon_bias_history[pos]) >= MIN_DEBIASING_SAMPLES:
                    median_bias = np.median(horizon_bias_history[pos])
                    pred_ensemble[d] += median_bias * debiasing_alpha
            pred_ensemble = np.maximum(pred_ensemble, 0)

        # Residual Correction
        pred_uncorrected = pred_ensemble.copy()
        if residual_correction and fold_idx >= MIN_WARMUP:
            pred_ensemble = apply_residual_correction(
                pred_ensemble, dates, residual_table, residual_alpha,
            )

        fold_mape = mape(actual, pred_ensemble)

        mpt_fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": dates,
            "actual": actual,
            "predicted": pred_ensemble,
        })
        weight_history.append(dict(zip(model_names, weights)))

        # Накопичення помилок в обидва словники
        for name in model_names:
            errors = actual - preds[name]
            global_error_history[name].extend(errors.tolist())
            regime_error_history[regime][name].extend(errors.tolist())

        # Horizon bias (з нескоригованого прогнозу)
        if horizon_debiasing:
            for d in range(len(actual)):
                pos = d % 7
                horizon_bias_history[pos].append(
                    float(actual[d] - pred_before_debiasing[d])
                )

        # RC residuals
        if residual_correction:
            for d in range(len(actual)):
                date = pd.Timestamp(dates[d])
                season = get_season(date.month)
                is_weekend = date.dayofweek in (5, 6)
                bucket = (season, is_weekend)
                residual_table[bucket].append(
                    float(actual[d] - pred_uncorrected[d])
                )

    return mpt_fold_results, weight_history, regime_history


# ============================================================
# Demand-Level Debiasing
# ============================================================

def build_mpt_ensemble_demand_debiased(
    base_results_dict, naive_results,
    debiasing_alpha=0.5,
    regime_results=None,
    daily=None,
):
    """
    Demand-Level Debiasing: корекція систематичного bias за рівнем попиту.

    Ідея: модель систематично переоцінює low demand і недооцінює high demand.
    Розбиваємо прогнози на tercilі (Low/Mid/High) за percentiles Q33/Q67
    accumulated historical actuals і коригуємо медіанним bias.

    Параметри:
        base_results_dict: OrderedDict {"model_name": fold_results_list}
        naive_results: результати Seasonal Naïve (для MASE)
        debiasing_alpha: коефіцієнт згладжування (0..1)
        regime_results: якщо передано (fold_results, weight_history, regime_history),
                        debiasing поверх regime-adaptive MPT
        daily: DataFrame (потрібен якщо regime_results передано)

    Повертає:
        (mpt_fold_results, weight_history, debiasing_stats)
    """
    # Якщо є regime_results — використовуємо їх як базу
    if regime_results is not None:
        base_fold_results, base_weight_history, _ = regime_results
    else:
        base_fold_results, base_weight_history = build_mpt_ensemble(
            base_results_dict, naive_results,
        )

    n_folds = len(base_fold_results)
    MIN_DEBIASING_SAMPLES = 21  # мін. samples per tercile

    mpt_fold_results = []
    weight_history = list(base_weight_history)

    # Bias tracking per demand level (з нескоригованих прогнозів)
    demand_level_bias = {"low": [], "mid": [], "high": []}
    # Accumulated actual для percentile thresholds
    actual_history_flat = []
    # Статистика корекцій
    debiasing_stats = {"corrections": 0, "total": 0}

    for fold_idx in range(n_folds):
        base_fold = base_fold_results[fold_idx]
        actual = base_fold["actual"]
        pred_ensemble = base_fold["predicted"].copy()

        # Зберігаємо нескоригований для bias accumulation
        pred_before_db = pred_ensemble.copy()

        # Debiasing: корекція per-day
        if len(actual_history_flat) > 0:
            all_hist = np.array(actual_history_flat)
            q33 = np.percentile(all_hist, 33.3)
            q67 = np.percentile(all_hist, 66.7)

            for d in range(len(pred_ensemble)):
                # Визначаємо tercile за predicted value (бо actual ще невідомий)
                if pred_ensemble[d] <= q33:
                    tercile = "low"
                elif pred_ensemble[d] >= q67:
                    tercile = "high"
                else:
                    tercile = "mid"

                debiasing_stats["total"] += 1
                if len(demand_level_bias[tercile]) >= MIN_DEBIASING_SAMPLES:
                    median_bias = np.median(demand_level_bias[tercile])
                    pred_ensemble[d] += median_bias * debiasing_alpha
                    debiasing_stats["corrections"] += 1

            pred_ensemble = np.maximum(pred_ensemble, 0)

        fold_mape = mape(actual, pred_ensemble)

        mpt_fold_results.append({
            "fold": fold_idx,
            "train_end": base_fold["train_end"],
            "fold_mape": fold_mape,
            "dates": base_fold["dates"],
            "actual": actual,
            "predicted": pred_ensemble,
        })

        # Накопичення bias з НЕСКОРИГОВАНОГО прогнозу (запобігає self-chasing)
        if len(actual_history_flat) > 0:
            all_hist = np.array(actual_history_flat)
            q33 = np.percentile(all_hist, 33.3)
            q67 = np.percentile(all_hist, 66.7)
        else:
            q33, q67 = 0, 0

        for d in range(len(actual)):
            # Tercile за actual (для точного bias tracking)
            if len(actual_history_flat) > 0:
                if actual[d] <= q33:
                    tercile = "low"
                elif actual[d] >= q67:
                    tercile = "high"
                else:
                    tercile = "mid"
                demand_level_bias[tercile].append(
                    float(actual[d] - pred_before_db[d])
                )

        # Розширюємо actual history
        actual_history_flat.extend(actual.tolist())

    return mpt_fold_results, weight_history, debiasing_stats


# ============================================================
# Seasonal Expert MPT
# ============================================================

def build_mpt_ensemble_seasonal(
    base_results_dict, naive_results,
    demand_debiasing=False, debiasing_alpha=0.5,
):
    """
    Seasonal Expert MPT: окремі ваги для Winter (Oct-Mar) та Summer (Apr-Sep).

    Ідея: зима має інший характер попиту (нижчий, волатильніший) ніж літо,
    тому різні моделі можуть мати різну точність у різних сезонах.

    Winter: Oct-Mar (місяці 10, 11, 12, 1, 2, 3)
    Summer: Apr-Sep (місяці 4, 5, 6, 7, 8, 9)

    Параметри:
        base_results_dict: OrderedDict {"model_name": fold_results_list}
        naive_results: результати Seasonal Naïve (для MASE)
        demand_debiasing: чи застосовувати demand-level debiasing поверх
        debiasing_alpha: коефіцієнт debiasing (0..1)

    Повертає:
        (mpt_fold_results, weight_history, season_history)
    """
    model_names = list(base_results_dict.keys())
    n_models = len(model_names)
    all_fold_results = list(base_results_dict.values())

    n_folds = min(len(fr) for fr in all_fold_results)
    MIN_WARMUP = 5
    MIN_SEASON_SAMPLES = 35  # мін. per-day samples для seasonal weights

    mpt_fold_results = []
    weight_history = []
    season_history = []

    # Per-season error histories
    season_error_history = {
        "winter": {name: [] for name in model_names},
        "summer": {name: [] for name in model_names},
    }
    # Global fallback
    global_error_history = {name: [] for name in model_names}

    # Demand-level debiasing (optional)
    demand_level_bias = {"low": [], "mid": [], "high": []}
    actual_history_flat = []
    MIN_DEBIASING_SAMPLES = 21

    for fold_idx in range(n_folds):
        actual = all_fold_results[0][fold_idx]["actual"]
        dates = all_fold_results[0][fold_idx]["dates"]
        train_end = all_fold_results[0][fold_idx]["train_end"]

        preds = {}
        for i, name in enumerate(model_names):
            preds[name] = all_fold_results[i][fold_idx]["predicted"]

        # Визначення сезону за першою тестовою датою
        first_test_date = pd.Timestamp(dates[0])
        month = first_test_date.month
        season = "winter" if month in (10, 11, 12, 1, 2, 3) else "summer"
        season_history.append(season)

        # Вибір error history
        season_errors = season_error_history[season]
        season_n_samples = min(
            len(season_errors[name]) for name in model_names
        ) if model_names else 0

        if fold_idx < MIN_WARMUP:
            weights = np.ones(n_models) / n_models
        elif season_n_samples >= MIN_SEASON_SAMPLES:
            # Season-specific MPT
            error_matrix = np.column_stack([
                np.array(season_errors[name]) for name in model_names
            ])
            weights = mpt_optimize_weights(error_matrix)
        else:
            # Fallback: global MPT
            global_n = min(
                len(global_error_history[name]) for name in model_names
            )
            if global_n >= MIN_WARMUP * 7:
                error_matrix = np.column_stack([
                    np.array(global_error_history[name]) for name in model_names
                ])
                weights = mpt_optimize_weights(error_matrix)
            else:
                weights = np.ones(n_models) / n_models

        # Зважений прогноз
        pred_ensemble = np.zeros_like(actual, dtype=float)
        for i, name in enumerate(model_names):
            pred_ensemble += weights[i] * preds[name]
        pred_ensemble = np.maximum(pred_ensemble, 0)

        # Зберігаємо для bias tracking
        pred_before_db = pred_ensemble.copy()

        # Demand-level debiasing (optional)
        if demand_debiasing and len(actual_history_flat) > 0:
            all_hist = np.array(actual_history_flat)
            q33 = np.percentile(all_hist, 33.3)
            q67 = np.percentile(all_hist, 66.7)

            for d in range(len(pred_ensemble)):
                if pred_ensemble[d] <= q33:
                    tercile = "low"
                elif pred_ensemble[d] >= q67:
                    tercile = "high"
                else:
                    tercile = "mid"

                if len(demand_level_bias[tercile]) >= MIN_DEBIASING_SAMPLES:
                    median_bias = np.median(demand_level_bias[tercile])
                    pred_ensemble[d] += median_bias * debiasing_alpha

            pred_ensemble = np.maximum(pred_ensemble, 0)

        fold_mape = mape(actual, pred_ensemble)

        mpt_fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": dates,
            "actual": actual,
            "predicted": pred_ensemble,
        })
        weight_history.append(dict(zip(model_names, weights)))

        # Накопичення помилок в обидва словники
        for name in model_names:
            errors = actual - preds[name]
            global_error_history[name].extend(errors.tolist())
            season_error_history[season][name].extend(errors.tolist())

        # Накопичення bias для demand debiasing (з нескоригованого прогнозу)
        if demand_debiasing:
            if len(actual_history_flat) > 0:
                all_hist = np.array(actual_history_flat)
                q33 = np.percentile(all_hist, 33.3)
                q67 = np.percentile(all_hist, 66.7)
                for d in range(len(actual)):
                    if actual[d] <= q33:
                        tercile = "low"
                    elif actual[d] >= q67:
                        tercile = "high"
                    else:
                        tercile = "mid"
                    demand_level_bias[tercile].append(
                        float(actual[d] - pred_before_db[d])
                    )
            actual_history_flat.extend(actual.tolist())

    return mpt_fold_results, weight_history, season_history


# ============================================================
# Per-Horizon MPT Ensemble
# ============================================================

def build_mpt_ensemble_per_horizon(
    base_results_dict, naive_results,
    regime_adaptive=False, daily=None,
):
    """
    Per-Horizon MPT: окремі ваги ансамблю для кожної позиції горизонту d=0..6.

    Мотивація: d+1 MAPE ~14%, d+7 ~24% — різні моделі оптимальні для різних
    горизонтів. Global MPT усереднює, Per-Horizon дозволяє спеціалізацію.

    Алгоритм:
    1. Для кожного fold і кожної позиції d=0..6 накопичуються per-position errors
    2. Коли samples >= MIN_WARMUP_PH, обчислюються per-position MPT ваги
    3. Fallback на global MPT якщо недостатньо per-position samples

    Параметри:
        base_results_dict: OrderedDict {"model_name": fold_results_list}
        naive_results: результати Seasonal Naïve (для MASE)
        regime_adaptive: якщо True, поєднується з regime-adaptive (потребує daily)
        daily: DataFrame з demand_std_7 (потрібен якщо regime_adaptive=True)

    Повертає:
        (mpt_fold_results, weight_history, per_horizon_weights)
        per_horizon_weights: dict {pos: last_weights} для аналізу
    """
    model_names = list(base_results_dict.keys())
    n_models = len(model_names)
    all_fold_results = list(base_results_dict.values())

    n_folds = min(len(fr) for fr in all_fold_results)
    MIN_WARMUP = 5
    MIN_WARMUP_PH = 10  # мін. фолдів per position (1 sample per fold)

    mpt_fold_results = []
    weight_history = []

    # Per-position error histories: pos -> model_name -> list of errors
    pos_error_history = {pos: {name: [] for name in model_names} for pos in range(7)}
    # Global fallback
    global_error_history = {name: [] for name in model_names}

    # Regime support (optional)
    regime_error_history = {
        "volatile": {name: [] for name in model_names},
        "stable": {name: [] for name in model_names},
    }
    vol_history = []
    has_vol = regime_adaptive and daily is not None and "demand_std_7" in daily.columns
    MIN_REGIME_SAMPLES = 35

    # Per-horizon weights tracking (останні ваги для аналізу)
    last_per_horizon_weights = {}

    for fold_idx in range(n_folds):
        actual = all_fold_results[0][fold_idx]["actual"]
        dates = all_fold_results[0][fold_idx]["dates"]
        train_end = all_fold_results[0][fold_idx]["train_end"]
        horizon = len(actual)

        preds = {}
        for i, name in enumerate(model_names):
            preds[name] = all_fold_results[i][fold_idx]["predicted"]

        # Regime detection (optional)
        if has_vol:
            last_train_idx = train_end - 1
            vol = daily.iloc[last_train_idx].get("demand_std_7", np.nan)
            if np.isnan(vol) or len(vol_history) < MIN_WARMUP:
                regime = "stable"
            else:
                vol_median = np.median(vol_history)
                regime = "volatile" if vol > vol_median else "stable"
            vol_history.append(vol if not np.isnan(vol) else 0.0)
        else:
            regime = None

        # Per-position weighted predictions
        pred_ensemble = np.zeros_like(actual, dtype=float)

        for pos in range(min(horizon, 7)):
            pos_n_samples = min(
                len(pos_error_history[pos][name]) for name in model_names
            )

            if fold_idx < MIN_WARMUP:
                pos_weights = np.ones(n_models) / n_models
            elif pos_n_samples >= MIN_WARMUP_PH:
                # Per-position MPT
                error_matrix = np.column_stack([
                    np.array(pos_error_history[pos][name]) for name in model_names
                ])
                pos_weights = mpt_optimize_weights(error_matrix)
            else:
                # Fallback: global MPT (або regime якщо доступний)
                if regime and has_vol:
                    regime_n = min(
                        len(regime_error_history[regime][name]) for name in model_names
                    )
                    if regime_n >= MIN_REGIME_SAMPLES:
                        error_matrix = np.column_stack([
                            np.array(regime_error_history[regime][name])
                            for name in model_names
                        ])
                        pos_weights = mpt_optimize_weights(error_matrix)
                    else:
                        global_n = min(
                            len(global_error_history[name]) for name in model_names
                        )
                        if global_n >= MIN_WARMUP * 7:
                            error_matrix = np.column_stack([
                                np.array(global_error_history[name])
                                for name in model_names
                            ])
                            pos_weights = mpt_optimize_weights(error_matrix)
                        else:
                            pos_weights = np.ones(n_models) / n_models
                else:
                    global_n = min(
                        len(global_error_history[name]) for name in model_names
                    )
                    if global_n >= MIN_WARMUP * 7:
                        error_matrix = np.column_stack([
                            np.array(global_error_history[name])
                            for name in model_names
                        ])
                        pos_weights = mpt_optimize_weights(error_matrix)
                    else:
                        pos_weights = np.ones(n_models) / n_models

            # Зважений прогноз для позиції pos
            for i, name in enumerate(model_names):
                pred_ensemble[pos] += pos_weights[i] * preds[name][pos]

            last_per_horizon_weights[pos] = dict(zip(model_names, pos_weights))

        pred_ensemble = np.maximum(pred_ensemble, 0)

        fold_mape = mape(actual, pred_ensemble)

        mpt_fold_results.append({
            "fold": fold_idx,
            "train_end": train_end,
            "fold_mape": fold_mape,
            "dates": dates,
            "actual": actual,
            "predicted": pred_ensemble,
        })
        # Зберігаємо середні ваги по позиціях для weight_history
        avg_weights = np.zeros(n_models)
        for pos in range(min(horizon, 7)):
            w = last_per_horizon_weights.get(pos, {})
            for i, name in enumerate(model_names):
                avg_weights[i] += w.get(name, 1.0 / n_models) / min(horizon, 7)
        weight_history.append(dict(zip(model_names, avg_weights)))

        # Накопичення per-position errors
        for pos in range(min(horizon, 7)):
            for name in model_names:
                error = float(actual[pos] - preds[name][pos])
                pos_error_history[pos][name].append(error)

        # Накопичення global + regime errors
        for name in model_names:
            errors = actual - preds[name]
            global_error_history[name].extend(errors.tolist())
            if regime and has_vol:
                regime_error_history[regime][name].extend(errors.tolist())

    return mpt_fold_results, weight_history, last_per_horizon_weights


# ============================================================
# Stacking (Meta-model)
# ============================================================

def build_stacking_ensemble(base_results_dict, daily, meta_model_type="ridge"):
    """
    Walk-forward стекінг з мета-моделлю.

    Level 1: Прогнози базових моделей
    Level 2: Мета-модель навчається комбінувати прогнози з
             контекстними ознаками (day_of_week, month, is_weekend, season)

    На кожному фолді мета-модель тренується ТІЛЬКИ на попередніх фолдах.

    Параметри:
        base_results_dict: OrderedDict {"model_name": fold_results_list}
        daily: DataFrame з даними (для контекстних ознак)
        meta_model_type: "ridge" (лінійна) або "lgbm" (LightGBM — нелінійна)

    Повертає:
        stacking_fold_results: список з результатами стекінгу
    """
    model_names = list(base_results_dict.keys())
    all_fold_results = list(base_results_dict.values())

    n_folds = min(len(fr) for fr in all_fold_results)
    MIN_WARMUP = 5  # фолдів перед стекінгом

    stacking_fold_results = []

    # Історія OOF для навчання мета-моделі
    X_meta_history = []
    y_meta_history = []

    for fold_idx in range(n_folds):
        actual = all_fold_results[0][fold_idx]["actual"]
        dates = all_fold_results[0][fold_idx]["dates"]

        # Збираємо прогнози базових моделей
        preds = {}
        for i, name in enumerate(model_names):
            preds[name] = all_fold_results[i][fold_idx]["predicted"]

        # Контекстні ознаки для кожного дня прогнозу
        context_features = []
        for d in range(len(actual)):
            date = pd.Timestamp(dates[d])
            season_map = {"spring": 0, "summer": 1, "autumn": 2, "winter": 3}
            context_features.append([
                date.dayofweek / 6.0,  # normalized
                date.month / 12.0,     # normalized
                1.0 if date.dayofweek in (5, 6) else 0.0,
                season_map.get(get_season(date.month), 0) / 3.0,
                d / 6.0,  # forecast horizon position (normalized)
            ])
        context = np.array(context_features)

        # Мета-ознаки: прогнози базових моделей + контекст
        pred_matrix = np.column_stack([preds[name] for name in model_names])
        X_meta_fold = np.hstack([pred_matrix, context])

        if fold_idx < MIN_WARMUP:
            # До warmup: просте усереднення
            pred_ensemble = np.mean(pred_matrix, axis=1)
        else:
            # Навчити мета-модель на попередніх фолдах
            X_train_meta = np.vstack(X_meta_history)
            y_train_meta = np.concatenate(y_meta_history)

            if meta_model_type == "lgbm":
                meta_model = LGBMRegressor(
                    n_estimators=50,
                    max_depth=3,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    verbose=-1,
                )
            else:
                meta_model = Ridge(alpha=1.0)

            meta_model.fit(X_train_meta, y_train_meta)
            pred_ensemble = meta_model.predict(X_meta_fold)

        pred_ensemble = np.maximum(pred_ensemble, 0)
        fold_mape_val = mape(actual, pred_ensemble)

        stacking_fold_results.append({
            "fold": fold_idx,
            "train_end": all_fold_results[0][fold_idx]["train_end"],
            "fold_mape": fold_mape_val,
            "dates": dates,
            "actual": actual,
            "predicted": pred_ensemble,
        })

        # Зберігаємо OOF для навчання мета-моделі наступних фолдів
        X_meta_history.append(X_meta_fold)
        y_meta_history.append(actual)

    return stacking_fold_results


# ============================================================
# Main
# ============================================================

def main():
    total_start = time.time()
    print("=" * 70)
    print("РОЗШИРЕНИЙ ПОРІВНЯЛЬНИЙ АНАЛІЗ v3")
    print("(Зовнішні ознаки + Оптимізовані loss + MPT + RC + CatBoost + Stacking)")
    print("=" * 70)

    # Підготовка даних (з зовнішніми ознаками)
    daily, lstm_cols, selected_features = prepare_data(
        season_features="holidays",
        use_external_features=True,
    )
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
    initial_train = INITIAL_TRAIN_SIZE

    results = {}
    step_num = [0]

    def log_step(label):
        step_num[0] += 1
        print(f"\n[{step_num[0]}] {label}")

    # === Базові моделі ===
    log_step("Seasonal Naïve...")
    naive_results = run_walk_forward_naive(daily, initial_train)
    results["Seasonal Naïve"] = naive_results

    log_step("SARIMAX...")
    sarimax_results = run_walk_forward_sarimax(daily, initial_train)
    results["SARIMAX"] = sarimax_results

    log_step("ETS (Holt-Winters)...")
    ets_results = run_walk_forward_ets(daily, initial_train)
    results["ETS"] = ets_results

    log_step("LightGBM (objective=mape)...")
    lgbm_results = run_walk_forward_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    results["LightGBM"] = lgbm_results

    log_step("CatBoost (RMSE)...")
    catboost_results = run_walk_forward_catboost(
        daily, feature_cols, initial_train, loss_function="RMSE",
    )
    results["CatBoost"] = catboost_results

    log_step("LSTM+RC...")
    lstm_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    results["LSTM+RC"] = lstm_results

    log_step("STL + LightGBM (objective=mape)...")
    stl_results = run_walk_forward_stl_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )
    results["STL+LightGBM"] = stl_results

    # === Ensemble: старий Adaptive+RC (baseline) ===
    log_step("Ensemble Adaptive+RC (baseline для порівняння)...")
    ensemble_old_results = run_walk_forward_ensemble(
        daily, lstm_cols, lgbm_feature_cols=feature_cols,
        lstm_weight="adaptive", mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )
    results["Ensemble(old)"] = ensemble_old_results

    # === MPT Ensemble (4 моделі) — без RC (baseline) ===
    log_step("MPT Ensemble 4 (SARIMAX + ETS + LightGBM + LSTM)...")
    base_for_mpt4 = {
        "SARIMAX": sarimax_results,
        "ETS": ets_results,
        "LightGBM": lgbm_results,
        "LSTM+RC": lstm_results,
    }
    mpt4_results, mpt4_weights = build_mpt_ensemble(base_for_mpt4, naive_results)
    results["MPT Ensemble 4"] = mpt4_results

    avg_weights4 = {}
    for name in base_for_mpt4.keys():
        avg_weights4[name] = np.mean([w[name] for w in mpt4_weights[5:]])
    print(f"  Середні ваги MPT-4 (після warmup):")
    for name, w in avg_weights4.items():
        print(f"    {name}: {w:.3f}")

    # === MPT Ensemble 5 (+ STL) — без RC (для порівняння) ===
    log_step("MPT Ensemble 5 (+ STL+LightGBM)...")
    base_for_mpt5 = {
        "SARIMAX": sarimax_results,
        "ETS": ets_results,
        "LightGBM": lgbm_results,
        "LSTM+RC": lstm_results,
        "STL+LightGBM": stl_results,
    }
    mpt5_results, mpt5_weights = build_mpt_ensemble(base_for_mpt5, naive_results)
    results["MPT Ensemble 5"] = mpt5_results

    avg_weights5 = {}
    for name in base_for_mpt5.keys():
        avg_weights5[name] = np.mean([w[name] for w in mpt5_weights[5:]])
    print(f"  Середні ваги MPT-5 (після warmup):")
    for name, w in avg_weights5.items():
        print(f"    {name}: {w:.3f}")

    # === MPT 6 (+ CatBoost) ===
    log_step("MPT Ensemble 6 (+ CatBoost)...")
    base_for_mpt6 = {
        "SARIMAX": sarimax_results,
        "ETS": ets_results,
        "LightGBM": lgbm_results,
        "CatBoost": catboost_results,
        "LSTM+RC": lstm_results,
        "STL+LightGBM": stl_results,
    }
    mpt6_results, mpt6_weights = build_mpt_ensemble(base_for_mpt6, naive_results)
    results["MPT Ensemble 6"] = mpt6_results

    avg_weights6 = {}
    for name in base_for_mpt6.keys():
        avg_weights6[name] = np.mean([w[name] for w in mpt6_weights[5:]])
    print(f"  Середні ваги MPT-6 (після warmup):")
    for name, w in avg_weights6.items():
        print(f"    {name}: {w:.3f}")

    # === MPT 5 + RC (Residual Correction на MPT ансамблі) ===
    log_step("MPT Ensemble 5 + RC...")
    mpt5_rc_results, _ = build_mpt_ensemble(
        base_for_mpt5, naive_results,
        residual_correction=True, residual_alpha=0.5,
    )
    results["MPT5+RC"] = mpt5_rc_results

    # === MPT 6 + RC ===
    log_step("MPT Ensemble 6 + RC...")
    mpt6_rc_results, _ = build_mpt_ensemble(
        base_for_mpt6, naive_results,
        residual_correction=True, residual_alpha=0.5,
    )
    results["MPT6+RC"] = mpt6_rc_results

    # === MPT 5 + RC + Clipping ===
    log_step("MPT Ensemble 5 + RC + Clipping [Q5, Q95]...")
    mpt5_rc_clip_results, _ = build_mpt_ensemble(
        base_for_mpt5, naive_results,
        residual_correction=True, residual_alpha=0.5,
        clip_quantiles=(0.05, 0.95),
    )
    results["MPT5+RC+Clip"] = mpt5_rc_clip_results

    # === MPT 6 + RC + Clipping ===
    log_step("MPT Ensemble 6 + RC + Clipping [Q5, Q95]...")
    mpt6_rc_clip_results, _ = build_mpt_ensemble(
        base_for_mpt6, naive_results,
        residual_correction=True, residual_alpha=0.5,
        clip_quantiles=(0.05, 0.95),
    )
    results["MPT6+RC+Clip"] = mpt6_rc_clip_results

    # === Stacking Ridge (базовий) ===
    log_step("Stacking Ridge (5 моделей)...")
    stacking_ridge_results = build_stacking_ensemble(base_for_mpt5, daily, meta_model_type="ridge")
    results["Stacking-Ridge"] = stacking_ridge_results

    # === Stacking GBM (покращений) ===
    log_step("Stacking GBM (5 моделей, LightGBM meta)...")
    stacking_gbm5_results = build_stacking_ensemble(base_for_mpt5, daily, meta_model_type="lgbm")
    results["Stacking-GBM"] = stacking_gbm5_results

    # === Stacking GBM (6 моделей з CatBoost) ===
    log_step("Stacking GBM 6 (+ CatBoost, LightGBM meta)...")
    stacking_gbm6_results = build_stacking_ensemble(base_for_mpt6, daily, meta_model_type="lgbm")
    results["Stacking-GBM 6"] = stacking_gbm6_results

    # === Conformal Prediction Intervals ===
    log_step("Conformal Prediction для MPT Ensemble 6...")
    cp_results = conformal_prediction_intervals(results["MPT Ensemble 6"])
    acp_results = adaptive_conformal_intervals(results["MPT Ensemble 6"])

    print(f"\n{'=' * 90}")
    print("CONFORMAL PREDICTION ІНТЕРВАЛИ (MPT Ensemble 6)")
    print("=" * 90)
    print(f"{'Level':>8} {'Nominal':>10} {'Empirical':>12} {'Avg Width':>12} {'Method':<20}")
    print("-" * 70)
    for level in cp_results:
        cp = cp_results[level]
        acp = acp_results[level]
        print(
            f"{level:>8.0%} "
            f"{cp['nominal_coverage']:>9.0%} "
            f"{cp['empirical_coverage']:>11.1%} "
            f"{cp['avg_interval_width']:>11.1f} "
            f"{'Standard CP':<20}"
        )
        print(
            f"{level:>8.0%} "
            f"{acp['nominal_coverage']:>9.0%} "
            f"{acp['empirical_coverage']:>11.1%} "
            f"{acp['avg_interval_width']:>11.1f} "
            f"{'Adaptive CP':<20}"
        )
    print("-" * 70)

    # Зберігаємо CP результати для JSON
    cp_output = {}
    for level in cp_results:
        key = f"{int(level*100)}%"
        cp_output[key] = {
            "standard": {
                "nominal_coverage": cp_results[level]["nominal_coverage"],
                "empirical_coverage": cp_results[level]["empirical_coverage"],
                "avg_interval_width": cp_results[level]["avg_interval_width"],
                "n_evaluated_folds": cp_results[level]["n_evaluated_folds"],
            },
            "adaptive": {
                "nominal_coverage": acp_results[level]["nominal_coverage"],
                "empirical_coverage": acp_results[level]["empirical_coverage"],
                "avg_interval_width": acp_results[level]["avg_interval_width"],
                "n_evaluated_folds": acp_results[level]["n_evaluated_folds"],
            },
        }

    # === ЗВЕДЕНА ТАБЛИЦЯ ===
    print("\n" + "=" * 110)
    print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ")
    print("=" * 110)
    print(f"{'Модель':<22} {'MAPE':>8} {'± σ':>8} {'Max':>8} {'WAPE':>8} {'SMAPE':>8} {'MAE':>8} {'RMSE':>8} {'MASE':>8}")
    print("-" * 110)

    all_metrics = {}
    for name, fold_results in results.items():
        naive_for_mase = naive_results if name != "Seasonal Naïve" else None
        metrics = compute_overall_metrics(fold_results, naive_fold_results=naive_for_mase)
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

    # === Diebold-Mariano тести ===
    best_name = min(
        [n for n in all_metrics if n != "Seasonal Naïve"],
        key=lambda n: all_metrics[n]["mean_fold_mape"]
    )
    print(f"\n{'=' * 90}")
    print(f"DIEBOLD-MARIANO ТЕСТИ (vs {best_name})")
    print("=" * 90)

    dm_results_list = []
    for name in results.keys():
        if name == best_name or name == "Seasonal Naïve":
            continue
        dm = diebold_mariano_test(
            results[name], results[best_name],
            model_name_1=name, model_name_2=best_name
        )
        if dm:
            dm_results_list.append(dm)

    # Додаткові DM тести: попередній best vs нові кандидати
    key_comparisons = [
        ("MPT Ensemble 5", "MPT5+RC"),
        ("MPT Ensemble 5", "MPT6+RC+Clip"),
        ("Ensemble(old)", "MPT Ensemble 6"),
    ]
    for name1, name2 in key_comparisons:
        if name1 in results and name2 in results:
            dm = diebold_mariano_test(
                results[name1], results[name2],
                model_name_1=name1, model_name_2=name2,
            )
            if dm:
                dm_results_list.append(dm)

    # === MPT Weight Evolution (6 моделей) ===
    print(f"\n{'=' * 90}")
    print("ЕВОЛЮЦІЯ ВАГ MPT-6")
    print("=" * 90)
    header = f"{'Fold':>5}"
    for name in base_for_mpt6.keys():
        short = name[:10]
        header += f" {short:>10}"
    print(header)
    print("-" * (5 + 11 * len(base_for_mpt6)))
    for i, w in enumerate(mpt6_weights):
        if i % 10 == 0 or i == len(mpt6_weights) - 1:
            row = f"{i:5d}"
            for name in base_for_mpt6.keys():
                row += f" {w[name]:10.3f}"
            print(row)

    # === Збереження ===
    output = {
        "metrics": {name: m for name, m in all_metrics.items()},
        "dm_tests": dm_results_list,
        "mpt4_avg_weights": avg_weights4,
        "mpt5_avg_weights": avg_weights5,
        "mpt6_avg_weights": avg_weights6,
        "conformal_prediction": cp_output,
    }
    output_path = settings.MODELS_DIR / "walk_forward" / "advanced_comparison_report_v3.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    total_time = time.time() - total_start
    print(f"\n{'=' * 90}")
    print(f"Загальний час: {total_time / 60:.1f} хвилин")
    print(f"Результати збережено: {output_path}")


if __name__ == "__main__":
    main()
