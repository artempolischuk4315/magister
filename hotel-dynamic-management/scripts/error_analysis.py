"""
Error Analysis для MPT Ensemble 6.

Глибокий аналіз помилок за 9 вимірами:
1. По місяцях (1-12) — сезонні патерни
2. По днях тижня (Пн-Нд) — будні vs вихідні детальніше
3. По позиції в горизонті (day+1..+7) — деградація з горизонтом
4. По рівню попиту (Low/Med/High тертилі)
5. Свята (holiday / near / regular)
6. Напрям помилки (over/under-prediction) — системний bias
7. Top-10 найгірших фолдів + контекст
8. Per-model breakdown на worst folds — яка модель тягне вниз
9. Волатильність попиту vs помилка (demand_std_7 квартилі)

Результат: 9 таблиць з actionable висновками.
"""
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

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
    segment_analysis,
    INITIAL_TRAIN_SIZE,
)
from scripts.compare_advanced import build_mpt_ensemble
from src.models.evaluation import mape


# ============================================================
# Build Error DataFrame
# ============================================================

def build_error_df(mpt6_results, daily):
    """
    Побудова розширеного DataFrame помилок.

    Об'єднує fold-level дані з daily для збагачення контекстом:
    is_holiday, demand_std_7, avg_adr тощо.

    Повертає:
        df: DataFrame (~392 рядки = 56 фолдів × 7 днів)
    """
    _, pred_df = segment_analysis(mpt6_results)

    # Signed error та pct error
    pred_df["signed_error"] = pred_df["predicted"] - pred_df["actual"]
    pred_df["signed_pct_error"] = np.where(
        pred_df["actual"] != 0,
        (pred_df["predicted"] - pred_df["actual"]) / pred_df["actual"] * 100,
        np.nan,
    )

    # Merge з daily для додаткових колонок
    daily_ctx = daily[["date", "demand"]].copy()
    # Додаємо is_holiday якщо є
    for col in ["is_holiday", "days_to_next_holiday", "days_after_holiday",
                "demand_std_7", "demand_std_14", "avg_adr"]:
        if col in daily.columns:
            daily_ctx[col] = daily[col].values

    daily_ctx["date"] = pd.to_datetime(daily_ctx["date"])
    pred_df["date"] = pd.to_datetime(pred_df["date"])

    df = pred_df.merge(daily_ctx.drop(columns=["demand"]), on="date", how="left")

    # Demand tertiles (Low / Medium / High)
    df["demand_tertile"] = pd.qcut(
        df["actual"], q=3, labels=["Low", "Medium", "High"],
    )

    # Holiday category: holiday / near_holiday (±2 дні) / regular
    if "is_holiday" in df.columns and "days_to_next_holiday" in df.columns:
        df["holiday_cat"] = "regular"
        df.loc[df["is_holiday"] == 1, "holiday_cat"] = "holiday"
        near_mask = (
            (df["is_holiday"] == 0)
            & (
                (df["days_to_next_holiday"] <= 2)
                | (df["days_after_holiday"] <= 2)
            )
        )
        df.loc[near_mask, "holiday_cat"] = "near_holiday"
    else:
        df["holiday_cat"] = "regular"

    # Volatility quartiles
    if "demand_std_7" in df.columns:
        df["volatility_q"] = pd.qcut(
            df["demand_std_7"].fillna(df["demand_std_7"].median()),
            q=4, labels=["Q1_low", "Q2", "Q3", "Q4_high"],
            duplicates="drop",
        )
    else:
        df["volatility_q"] = "N/A"

    # Direction of error
    df["error_dir"] = np.where(df["signed_error"] > 0, "over", "under")

    # Day name
    day_names_ua = {0: "Пн", 1: "Вт", 2: "Ср", 3: "Чт", 4: "Пт", 5: "Сб", 6: "Нд"}
    df["day_name"] = df["day_of_week"].map(day_names_ua)

    return df


# ============================================================
# Analysis dimensions
# ============================================================

def _print_section(title, num):
    print(f"\n{'=' * 70}")
    print(f"  {num}. {title}")
    print(f"{'=' * 70}")


def _mape_table(df, group_col, label, sort_by_mape=False):
    """Универсальна таблиця MAPE за групами."""
    agg = df.groupby(group_col, observed=True).agg(
        count=("abs_pct_error", "count"),
        mape=("abs_pct_error", "mean"),
        mae=("signed_error", lambda x: np.abs(x).mean()),
        bias=("signed_pct_error", "mean"),
    ).reset_index()

    if sort_by_mape:
        agg = agg.sort_values("mape", ascending=False)

    print(f"\n{label:>20} | {'N':>5} | {'MAPE':>8} | {'MAE':>8} | {'Bias%':>8}")
    print("-" * 60)
    for _, row in agg.iterrows():
        print(
            f"{str(row[group_col]):>20} | {int(row['count']):>5} | "
            f"{row['mape']:>7.2f}% | {row['mae']:>7.1f} | "
            f"{row['bias']:>+7.2f}%"
        )
    return agg


def analyze_by_month(df):
    """1. Аналіз по місяцях."""
    _print_section("АНАЛІЗ ПО МІСЯЦЯХ", 1)
    month_names = {
        1: "Січ", 2: "Лют", 3: "Бер", 4: "Кві", 5: "Тра", 6: "Чер",
        7: "Лип", 8: "Сер", 9: "Вер", 10: "Жов", 11: "Лис", 12: "Гру",
    }
    df["month_name"] = df["month"].map(month_names)
    agg = _mape_table(df, "month_name", "Місяць", sort_by_mape=True)

    worst = agg.iloc[0]
    best = agg.iloc[-1]
    print(f"\n  → Найгірший місяць: {worst['month_name']} (MAPE={worst['mape']:.2f}%)")
    print(f"  → Найкращий місяць: {best['month_name']} (MAPE={best['mape']:.2f}%)")
    print(f"  → Розрив: {worst['mape'] - best['mape']:.2f} п.п.")
    return agg


def analyze_by_weekday(df):
    """2. Аналіз по днях тижня."""
    _print_section("АНАЛІЗ ПО ДНЯХ ТИЖНЯ", 2)
    day_order = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]
    df["day_name"] = pd.Categorical(df["day_name"], categories=day_order, ordered=True)
    agg = _mape_table(df, "day_name", "День")

    weekday_mape = df.loc[df["is_weekend"] == 0, "abs_pct_error"].mean()
    weekend_mape = df.loc[df["is_weekend"] == 1, "abs_pct_error"].mean()
    print(f"\n  → Будні: {weekday_mape:.2f}%  |  Вихідні: {weekend_mape:.2f}%  |  Δ = {weekend_mape - weekday_mape:+.2f} п.п.")
    return agg


def analyze_by_horizon(df):
    """3. Аналіз по позиції в горизонті прогнозу."""
    _print_section("ДЕГРАДАЦІЯ ПО ГОРИЗОНТУ ПРОГНОЗУ (day+1..+7)", 3)
    agg = _mape_table(df, "forecast_day", "День горизонту")

    d1 = agg.loc[agg["forecast_day"] == 1, "mape"].values[0]
    d7 = agg.loc[agg["forecast_day"] == 7, "mape"].values[0]
    print(f"\n  → Day+1: {d1:.2f}%  →  Day+7: {d7:.2f}%  |  Деградація: {d7 - d1:+.2f} п.п.")
    return agg


def analyze_by_demand_level(df):
    """4. Аналіз по рівню попиту (тертилі)."""
    _print_section("АНАЛІЗ ПО РІВНЮ ПОПИТУ (тертилі)", 4)

    # Показати діапазони тертилів
    for t in ["Low", "Medium", "High"]:
        subset = df.loc[df["demand_tertile"] == t, "actual"]
        print(f"  {t}: [{subset.min():.0f} – {subset.max():.0f}], median={subset.median():.0f}")

    agg = _mape_table(df, "demand_tertile", "Рівень попиту")
    return agg


def analyze_by_holiday(df):
    """5. Аналіз по святах."""
    _print_section("ВПЛИВ СВЯТ (holiday / near / regular)", 5)
    agg = _mape_table(df, "holiday_cat", "Категорія", sort_by_mape=True)

    holiday_mape = agg.loc[agg["holiday_cat"] == "holiday", "mape"]
    regular_mape = agg.loc[agg["holiday_cat"] == "regular", "mape"]
    if len(holiday_mape) > 0 and len(regular_mape) > 0:
        delta = holiday_mape.values[0] - regular_mape.values[0]
        print(f"\n  → Holiday vs Regular: {delta:+.2f} п.п.")
    return agg


def analyze_bias(df):
    """6. Аналіз напряму помилки (over/under-prediction)."""
    _print_section("НАПРЯМ ПОМИЛКИ (системний bias)", 6)

    over = df[df["error_dir"] == "over"]
    under = df[df["error_dir"] == "under"]

    print(f"\n{'Напрям':>20} | {'N':>5} | {'%':>6} | {'Avg |error|':>12} | {'Avg bias%':>10}")
    print("-" * 65)
    for label, subset in [("Over-prediction", over), ("Under-prediction", under)]:
        n = len(subset)
        pct = n / len(df) * 100
        avg_abs = subset["signed_error"].abs().mean()
        avg_bias = subset["signed_pct_error"].mean()
        print(f"{label:>20} | {n:>5} | {pct:>5.1f}% | {avg_abs:>11.1f} | {avg_bias:>+9.2f}%")

    overall_bias = df["signed_pct_error"].mean()
    print(f"\n  → Загальний bias: {overall_bias:+.2f}%")
    if overall_bias > 2:
        print("  → Модель систематично ЗАВИЩУЄ прогноз")
    elif overall_bias < -2:
        print("  → Модель систематично ЗАНИЖУЄ прогноз")
    else:
        print("  → Bias незначний (у межах ±2%)")

    # Bias по місяцях
    print("\n  Bias по місяцях:")
    month_bias = df.groupby("month")["signed_pct_error"].mean().sort_values()
    for m, b in month_bias.items():
        bar = "▓" * int(abs(b)) if abs(b) < 30 else "▓" * 30
        print(f"    Місяць {m:>2}: {b:>+7.2f}% {bar}")


def analyze_worst_folds(df, mpt6_results):
    """7. Top-10 найгірших фолдів."""
    _print_section("TOP-10 НАЙГІРШИХ ФОЛДІВ", 7)

    fold_stats = df.groupby("fold").agg(
        mape=("abs_pct_error", "mean"),
        mae=("signed_error", lambda x: np.abs(x).mean()),
        bias=("signed_pct_error", "mean"),
        date_min=("date", "min"),
        date_max=("date", "max"),
        avg_actual=("actual", "mean"),
    ).sort_values("mape", ascending=False)

    top10 = fold_stats.head(10)

    print(f"\n{'Fold':>5} | {'Дати':>25} | {'Місяць':>7} | {'MAPE':>8} | {'MAE':>8} | {'Bias%':>8} | {'Avg demand':>11}")
    print("-" * 90)
    for fold_idx, row in top10.iterrows():
        d_min = row["date_min"].strftime("%Y-%m-%d")
        d_max = row["date_max"].strftime("%Y-%m-%d")
        month = row["date_min"].month
        print(
            f"{fold_idx:>5} | {d_min} – {d_max} | {month:>7} | "
            f"{row['mape']:>7.2f}% | {row['mae']:>7.1f} | "
            f"{row['bias']:>+7.2f}% | {row['avg_actual']:>10.1f}"
        )

    # Спільні паттерни
    months = top10["date_min"].dt.month.value_counts()
    print(f"\n  → Місяці worst фолдів: {dict(months)}")

    avg_demand_worst = top10["avg_actual"].mean()
    avg_demand_all = df["actual"].mean()
    print(f"  → Avg demand (worst): {avg_demand_worst:.1f} vs overall: {avg_demand_all:.1f}")

    return top10


def analyze_per_model_worst(df, base_results, mpt6_results, top_n=10):
    """8. Per-model breakdown на worst фолдах."""
    _print_section("PER-MODEL BREAKDOWN НА WORST ФОЛДАХ", 8)

    # Get worst fold indices
    fold_mapes = df.groupby("fold")["abs_pct_error"].mean().sort_values(ascending=False)
    worst_folds = fold_mapes.head(top_n).index.tolist()

    model_names = list(base_results.keys())

    # Header
    header = f"{'Fold':>5} | {'MPT6':>8}"
    for name in model_names:
        short = name[:8]
        header += f" | {short:>8}"
    header += " | Найгірша модель"
    print(f"\n{header}")
    print("-" * (len(header) + 5))

    worst_model_counts = {name: 0 for name in model_names}

    for fold_idx in worst_folds:
        # MPT6 MAPE
        mpt_fold = [r for r in mpt6_results if r["fold"] == fold_idx][0]
        mpt_mape = mape(mpt_fold["actual"], mpt_fold["predicted"])

        row = f"{fold_idx:>5} | {mpt_mape:>7.1f}%"

        model_mapes = {}
        for name in model_names:
            base_fold = [r for r in base_results[name] if r["fold"] == fold_idx][0]
            m = mape(base_fold["actual"], base_fold["predicted"])
            model_mapes[name] = m
            row += f" | {m:>7.1f}%"

        worst_name = max(model_mapes, key=model_mapes.get)
        worst_model_counts[worst_name] += 1
        row += f" | {worst_name}"
        print(row)

    print(f"\n  → Найчастіше найгірша модель на worst фолдах:")
    for name, cnt in sorted(worst_model_counts.items(), key=lambda x: -x[1]):
        if cnt > 0:
            print(f"    {name}: {cnt}/{top_n} разів")

    # Також: яка модель найбільше відхиляється від ансамблю на worst фолдах
    print(f"\n  → Avg MAPE на worst фолдах:")
    for name in model_names:
        avg = np.mean([
            mape(
                [r for r in base_results[name] if r["fold"] == fi][0]["actual"],
                [r for r in base_results[name] if r["fold"] == fi][0]["predicted"],
            )
            for fi in worst_folds
        ])
        print(f"    {name}: {avg:.2f}%")


def analyze_volatility(df):
    """9. Волатильність попиту vs помилка."""
    _print_section("ВОЛАТИЛЬНІСТЬ ПОПИТУ vs ПОМИЛКА", 9)

    if df["volatility_q"].iloc[0] == "N/A":
        print("  ⚠ demand_std_7 відсутній у daily. Пропуск.")
        return None

    agg = _mape_table(df, "volatility_q", "Volatility Q", sort_by_mape=True)

    q1_mape = agg.loc[agg["volatility_q"] == "Q1_low", "mape"]
    q4_mape = agg.loc[agg["volatility_q"] == "Q4_high", "mape"]
    if len(q1_mape) > 0 and len(q4_mape) > 0:
        delta = q4_mape.values[0] - q1_mape.values[0]
        print(f"\n  → Q4_high vs Q1_low: {delta:+.2f} п.п.")
        if delta > 5:
            print("  → Висока волатильність суттєво погіршує прогноз")

    return agg


# ============================================================
# Summary & Recommendations
# ============================================================

def print_summary(df, results_dict):
    """Зведення та actionable рекомендації."""
    _print_section("ЗВЕДЕННЯ ТА РЕКОМЕНДАЦІЇ", "★")

    overall_mape = df["abs_pct_error"].mean()
    target = 14.2
    gap = overall_mape - target
    print(f"\n  Поточний MAPE: {overall_mape:.2f}%")
    print(f"  Ціль:          <{target}%")
    print(f"  Розрив:        {gap:.2f} п.п.")

    # Find top problem areas
    print("\n  Основні джерела помилок:")

    # Worst months
    month_agg = df.groupby("month")["abs_pct_error"].mean().sort_values(ascending=False)
    worst_months = month_agg.head(3)
    for m, v in worst_months.items():
        print(f"    • Місяць {m}: MAPE={v:.2f}% (на {v - overall_mape:+.1f} п.п. від середнього)")

    # Demand level
    demand_agg = df.groupby("demand_tertile", observed=True)["abs_pct_error"].mean()
    worst_demand = demand_agg.idxmax()
    print(f"    • Рівень попиту '{worst_demand}': MAPE={demand_agg[worst_demand]:.2f}%")

    # Volatility
    if df["volatility_q"].iloc[0] != "N/A":
        vol_agg = df.groupby("volatility_q", observed=True)["abs_pct_error"].mean()
        worst_vol = vol_agg.idxmax()
        print(f"    • Волатильність '{worst_vol}': MAPE={vol_agg[worst_vol]:.2f}%")

    # Bias
    bias = df["signed_pct_error"].mean()
    if abs(bias) > 2:
        direction = "завищує" if bias > 0 else "занижує"
        print(f"    • Системний bias: модель {direction} на {abs(bias):.1f}%")

    print("\n  Рекомендації:")
    print("    1. Зосередитись на worst місяцях — додати сезонно-специфічні features")
    print("    2. Якщо Low demand = гірший → модель погано апроксимує мінімуми")
    print("    3. Якщо High volatility = гірший → потрібні адаптивні моделі для турбулентних періодів")
    print("    4. Якщо bias значний → калібрувати постпроцесинг (RC з сезонними коефіцієнтами)")
    print("    5. Per-model analysis → видалити/замінити модель яка тягне вниз на worst фолдах")


# ============================================================
# Main
# ============================================================

def main():
    total_start = time.time()
    print("=" * 70)
    print("ERROR ANALYSIS: MPT Ensemble 6")
    print("Глибокий аналіз помилок за 9 вимірами")
    print("=" * 70)

    # 1. Підготовка даних (з зовнішніми ознаками як у compare_advanced v3)
    daily, lstm_cols, selected_features = prepare_data(
        season_features="none",
        use_external_features=True,
    )
    feature_cols = [c for c in daily.columns if c not in ["date", "demand"]]
    initial_train = INITIAL_TRAIN_SIZE

    # 2. Запуск базових моделей
    print("\n" + "=" * 70)
    print("Запуск Walk-Forward для 6 базових моделей...")
    print("=" * 70)

    step = [0]
    def log_step(label):
        step[0] += 1
        print(f"\n  [{step[0]}/7] {label}")

    log_step("Seasonal Naïve...")
    naive_results = run_walk_forward_naive(daily, initial_train)

    log_step("SARIMAX...")
    sarimax_results = run_walk_forward_sarimax(daily, initial_train)

    log_step("ETS...")
    ets_results = run_walk_forward_ets(daily, initial_train)

    log_step("LightGBM (mape)...")
    lgbm_results = run_walk_forward_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )

    log_step("CatBoost...")
    catboost_results = run_walk_forward_catboost(
        daily, feature_cols, initial_train, loss_function="RMSE",
    )

    log_step("LSTM+RC...")
    lstm_results = run_walk_forward(
        daily, lstm_cols, mode="fine_tune",
        initial_train_size=initial_train,
        loss="huber", huber_delta=0.3,
        residual_correction=True, residual_alpha=0.5,
    )

    log_step("STL+LightGBM...")
    stl_results = run_walk_forward_stl_lgbm(
        daily, feature_cols, initial_train, objective="mape",
    )

    # 3. MPT Ensemble 6
    print(f"\n  [*] MPT Ensemble 6...")
    base_results = OrderedDict({
        "SARIMAX": sarimax_results,
        "ETS": ets_results,
        "LightGBM": lgbm_results,
        "CatBoost": catboost_results,
        "LSTM+RC": lstm_results,
        "STL+LightGBM": stl_results,
    })
    mpt6_results, mpt6_weights = build_mpt_ensemble(base_results, naive_results)

    # Overall MAPE
    all_actual = np.concatenate([r["actual"] for r in mpt6_results])
    all_pred = np.concatenate([r["predicted"] for r in mpt6_results])
    overall = mape(all_actual, all_pred)
    print(f"\n  MPT Ensemble 6 MAPE: {overall:.2f}%")

    elapsed_models = time.time() - total_start
    print(f"  Моделі: {elapsed_models / 60:.1f} хв")

    # 4. Build error DataFrame
    print("\n" + "=" * 70)
    print("АНАЛІЗ ПОМИЛОК")
    print("=" * 70)

    df = build_error_df(mpt6_results, daily)
    print(f"  Рядків у error DataFrame: {len(df)}")
    print(f"  Фолдів: {df['fold'].nunique()}")
    print(f"  Діапазон дат: {df['date'].min().date()} – {df['date'].max().date()}")

    # 5. 9 аналітичних вимірів
    analyze_by_month(df)
    analyze_by_weekday(df)
    analyze_by_horizon(df)
    analyze_by_demand_level(df)
    analyze_by_holiday(df)
    analyze_bias(df)
    analyze_worst_folds(df, mpt6_results)
    analyze_per_model_worst(df, base_results, mpt6_results, top_n=10)
    analyze_volatility(df)

    # 6. Summary
    print_summary(df, base_results)

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 70}")
    print(f"Загальний час: {total_elapsed / 60:.1f} хв")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
