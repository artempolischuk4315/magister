"""
Метрики оцінки якості моделі.

Основна метрика: MAPE (Mean Absolute Percentage Error)
- Базова лінія (SARIMA): ~21%
- Цільове значення (RF+LSTM): ~14.2%

MAPE показує середню відносну помилку прогнозу у відсотках.
Наприклад, MAPE=14% означає, що прогноз в середньому
відхиляється від реального значення на 14%.
"""
import numpy as np
import mlflow
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Percentage Error (%).

    Ігнорує рядки, де y_true == 0, щоб уникнути ділення на нуль.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Weighted Absolute Percentage Error (%).

    WAPE = sum(|y_true - y_pred|) / sum(|y_true|) * 100

    На відміну від MAPE, не дає надмірної ваги дням з малим demand.
    Більш стабільна метрика для гетерогенних часових рядів.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    total = np.sum(np.abs(y_true))
    if total == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / total * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Symmetric Mean Absolute Percentage Error (%).

    sMAPE = mean(2 * |y_true - y_pred| / (|y_true| + |y_pred|)) * 100

    Симетрична альтернатива MAPE: однаково штрафує over- та under-prediction.
    Діапазон: [0%, 200%].
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_naive: np.ndarray) -> float:
    """
    Mean Absolute Scaled Error (Hyndman & Koehler, 2006).

    MASE = MAE_model / MAE_naive
    MASE < 1 означає, що модель краща за наївний бенчмарк.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_naive = np.asarray(y_naive, dtype=float)
    mae_model = np.mean(np.abs(y_true - y_pred))
    mae_naive = np.mean(np.abs(y_true - y_naive))
    if mae_naive == 0:
        return 0.0
    return float(mae_model / mae_naive)


def conformal_prediction_intervals(
    fold_results: list,
    coverage_levels: tuple = (0.80, 0.90, 0.95),
    min_calibration: int = 5,
) -> dict:
    """
    Walk-forward Conformal Prediction інтервали (Vovk et al., 2005).

    Для кожного фолду калібрація виконується по залишках ВСІХ попередніх фолдів
    (без data leakage). Квантиль: q = quantile(scores, (1-α)*(1+1/n_cal)).

    Параметри:
        fold_results: список fold-результатів із ключами 'actual', 'predicted'
        coverage_levels: рівні покриття (наприклад, 0.80, 0.90, 0.95)
        min_calibration: мінімальна кількість калібрувальних фолдів

    Повертає:
        dict per coverage level: empirical_coverage, avg_interval_width,
        per_fold_coverage, intervals (lower, upper per fold)
    """
    n_folds = len(fold_results)
    results = {}

    for alpha_level in coverage_levels:
        all_covered = []
        all_widths = []
        per_fold_coverage = []
        intervals = []

        # Збираємо залишки від попередніх фолдів
        calibration_scores = []

        for fold_idx in range(n_folds):
            actual = np.asarray(fold_results[fold_idx]["actual"], dtype=float)
            predicted = np.asarray(fold_results[fold_idx]["predicted"], dtype=float)

            if fold_idx < min_calibration:
                # Недостатньо калібрувальних даних — пропускаємо
                residuals = np.abs(actual - predicted)
                calibration_scores.extend(residuals.tolist())
                intervals.append(None)
                per_fold_coverage.append(None)
                continue

            # Квантиль із finite-sample correction (Vovk et al., 2005)
            scores = np.array(calibration_scores)
            n_cal = len(scores)
            adjusted_level = alpha_level * (1 + 1 / n_cal)
            adjusted_level = min(adjusted_level, 1.0)
            q_hat = np.quantile(scores, adjusted_level)

            # Інтервали: [max(ŷ - q, 0), ŷ + q]
            lower = np.maximum(predicted - q_hat, 0)
            upper = predicted + q_hat

            # Покриття
            covered = (actual >= lower) & (actual <= upper)
            fold_cov = float(np.mean(covered))
            per_fold_coverage.append(fold_cov)
            all_covered.extend(covered.tolist())
            all_widths.extend((upper - lower).tolist())

            intervals.append({
                "lower": lower.tolist(),
                "upper": upper.tolist(),
                "q_hat": float(q_hat),
            })

            # Накопичуємо залишки поточного фолду для наступних
            residuals = np.abs(actual - predicted)
            calibration_scores.extend(residuals.tolist())

        empirical_cov = float(np.mean(all_covered)) if all_covered else 0.0
        avg_width = float(np.mean(all_widths)) if all_widths else 0.0

        results[alpha_level] = {
            "nominal_coverage": alpha_level,
            "empirical_coverage": empirical_cov,
            "avg_interval_width": avg_width,
            "per_fold_coverage": per_fold_coverage,
            "intervals": intervals,
            "n_evaluated_folds": sum(1 for x in per_fold_coverage if x is not None),
        }

    return results


def adaptive_conformal_intervals(
    fold_results: list,
    coverage_levels: tuple = (0.80, 0.90, 0.95),
    min_calibration: int = 5,
    mad_window: int = 28,
) -> dict:
    """
    Adaptive Conformal Prediction з нормалізованими scores (Gibbs & Candès, 2021).

    Нормалізує scores за MAD (Median Absolute Deviation) останніх mad_window залишків:
        score = |y - ŷ| / σ̂, де σ̂ = MAD(останніх mad_window залишків)
    Інтервал: [max(ŷ - q * σ̂_current, 0), ŷ + q * σ̂_current]

    Дає вужчі інтервали для стабільних періодів, ширші — для волатильних.

    Параметри:
        fold_results: список fold-результатів
        coverage_levels: рівні покриття
        min_calibration: мінімальна кількість калібрувальних фолдів
        mad_window: вікно для MAD-оцінки волатильності

    Повертає:
        dict per coverage level (аналогічно conformal_prediction_intervals)
    """
    n_folds = len(fold_results)
    results = {}

    for alpha_level in coverage_levels:
        all_covered = []
        all_widths = []
        per_fold_coverage = []
        intervals = []

        # Історія залишків та нормалізованих scores
        raw_residuals = []
        normalized_scores = []

        for fold_idx in range(n_folds):
            actual = np.asarray(fold_results[fold_idx]["actual"], dtype=float)
            predicted = np.asarray(fold_results[fold_idx]["predicted"], dtype=float)
            residuals = np.abs(actual - predicted)

            if fold_idx < min_calibration:
                raw_residuals.extend(residuals.tolist())
                # Нормалізуємо scores з поточним MAD (або 1.0 якщо мало даних)
                if len(raw_residuals) >= mad_window:
                    recent = np.array(raw_residuals[-mad_window:])
                    sigma = np.median(np.abs(recent - np.median(recent))) * 1.4826
                    sigma = max(sigma, 1e-6)
                else:
                    sigma = max(np.std(raw_residuals), 1e-6) if raw_residuals else 1.0
                normalized_scores.extend((residuals / sigma).tolist())
                intervals.append(None)
                per_fold_coverage.append(None)
                continue

            # Поточна оцінка волатильності (MAD останніх mad_window залишків)
            recent_residuals = np.array(raw_residuals[-mad_window:])
            sigma_current = np.median(
                np.abs(recent_residuals - np.median(recent_residuals))
            ) * 1.4826  # MAD -> σ conversion
            sigma_current = max(sigma_current, 1e-6)

            # Квантиль нормалізованих scores
            scores = np.array(normalized_scores)
            n_cal = len(scores)
            adjusted_level = alpha_level * (1 + 1 / n_cal)
            adjusted_level = min(adjusted_level, 1.0)
            q_hat = np.quantile(scores, adjusted_level)

            # Адаптивні інтервали
            width = q_hat * sigma_current
            lower = np.maximum(predicted - width, 0)
            upper = predicted + width

            # Покриття
            covered = (actual >= lower) & (actual <= upper)
            fold_cov = float(np.mean(covered))
            per_fold_coverage.append(fold_cov)
            all_covered.extend(covered.tolist())
            all_widths.extend((upper - lower).tolist())

            intervals.append({
                "lower": lower.tolist(),
                "upper": upper.tolist(),
                "q_hat": float(q_hat),
                "sigma_current": float(sigma_current),
            })

            # Накопичуємо залишки та нормалізовані scores
            raw_residuals.extend(residuals.tolist())
            normalized_scores.extend((residuals / sigma_current).tolist())

        empirical_cov = float(np.mean(all_covered)) if all_covered else 0.0
        avg_width = float(np.mean(all_widths)) if all_widths else 0.0

        results[alpha_level] = {
            "nominal_coverage": alpha_level,
            "empirical_coverage": empirical_cov,
            "avg_interval_width": avg_width,
            "per_fold_coverage": per_fold_coverage,
            "intervals": intervals,
            "n_evaluated_folds": sum(1 for x in per_fold_coverage if x is not None),
        }

    return results


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "LSTM",
    log_to_mlflow: bool = True,
) -> dict:
    """
    Повна оцінка моделі.

    Метрики:
    - MAPE: головна метрика (менше -- краще)
    - MAE: середня абсолютна помилка
    - RMSE: корінь середньоквадратичної помилки

    Параметри:
        y_true: реальні значення попиту
        y_pred: прогнозовані значення
        model_name: ім'я моделі для MLflow
        log_to_mlflow: чи логувати в MLflow
    """
    metrics = {
        "mape": mape(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
    }

    if log_to_mlflow:
        for name, value in metrics.items():
            mlflow.log_metric(f"{model_name}_{name}", value)

    return metrics
