"""
Pre-compute симуляційних даних для дашборду Revenue Manager.

Запуск:
    python scripts/run_simulation.py

Виконує:
1. Завантажує daily + bookings + OTB дані
2. Для кожної з 49 дат (крок 7 днів):
   - KPI поточного дня
   - 7-денний прогноз (EnsemblePredictor або fallback)
   - Оптимізовані ціни по типах номерів
   - OTB snapshot
   - 30-денна історія
3. Зберігає все у data/simulation/simulation_data.json (~2 MB)

Час виконання: ~3-5 хв (SARIMAX/ETS fit на кожну дату).
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Додаємо src до шляху
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from optimization.pricing import RoomTypeConfig, optimize_pricing

# --- Конфігурація готелю ---
ROOM_TYPES = {
    "A": {"name": "Standard", "capacity": 120, "price_min": 50, "price_max": 160, "elasticity": -1.5},
    "D": {"name": "Deluxe", "capacity": 30, "price_min": 70, "price_max": 200, "elasticity": -1.3},
    "E": {"name": "Superior", "capacity": 15, "price_min": 75, "price_max": 210, "elasticity": -1.3},
    "F": {"name": "Family", "capacity": 8, "price_min": 100, "price_max": 280, "elasticity": -1.1},
    "G": {"name": "Suite", "capacity": 5, "price_min": 110, "price_max": 300, "elasticity": -1.0},
    "H": {"name": "Presidential", "capacity": 3, "price_min": 120, "price_max": 350, "elasticity": -0.8},
}
TOTAL_ROOMS = 181

# Діапазон симуляції: від 420 до 762 з кроком 7 (49 дат)
SIM_START_IDX = 420
SIM_END_IDX = 762
SIM_STEP = 7
HORIZON = 7
HISTORY_DAYS = 30

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
SIM_DIR = DATA_DIR / "simulation"
ENSEMBLE_DIR = ROOT / "models" / "ensemble"
OUTPUT_PATH = SIM_DIR / "simulation_data.json"


def get_season(month: int) -> str:
    """Визначає сезон за місяцем."""
    if month in (12, 1, 2):
        return "winter"
    elif month in (3, 4, 5):
        return "spring"
    elif month in (6, 7, 8):
        return "summer"
    else:
        return "autumn"


def compute_kpis(daily: pd.DataFrame, date_idx: int) -> dict:
    """
    KPI на "сьогоднішню" дату.

    Повертає occupancy, ADR, RevPAR, revenue_mtd, demand stats,
    cancellation rate та дельти vs попередній тиждень.
    """
    row = daily.iloc[date_idx]
    demand_today = float(row["demand"])
    adr_today = float(row["avg_adr"])
    occupancy = (demand_today / TOTAL_ROOMS) * 100

    # 7-денне середнє попиту
    start_7d = max(0, date_idx - 6)
    demand_7d = daily["demand"].iloc[start_7d : date_idx + 1].mean()

    # Revenue MTD
    current_date = pd.Timestamp(row["date"])
    month_start_mask = (daily["date"].dt.year == current_date.year) & (
        daily["date"].dt.month == current_date.month
    ) & (daily.index <= date_idx)
    revenue_mtd = float(daily.loc[month_start_mask, "total_revenue"].sum())

    # Cancellation rate за 7 днів
    cancel_7d = daily["cancellation_rate"].iloc[start_7d : date_idx + 1].mean()

    # RevPAR
    revpar = adr_today * (occupancy / 100)

    # Дельти vs минулий тиждень
    kpis = {
        "occupancy_rate": round(occupancy, 1),
        "adr": round(adr_today, 1),
        "revpar": round(revpar, 1),
        "demand_today": int(demand_today),
        "demand_7d_avg": round(float(demand_7d), 1),
        "revenue_mtd": round(revenue_mtd, 0),
        "cancel_rate_7d": round(float(cancel_7d), 2),
    }

    # Дельти vs тиждень тому
    if date_idx >= 7:
        prev = daily.iloc[date_idx - 7]
        prev_occ = (float(prev["demand"]) / TOTAL_ROOMS) * 100
        prev_adr = float(prev["avg_adr"])
        prev_revpar = prev_adr * (prev_occ / 100)
        kpis["occupancy_delta"] = round(occupancy - prev_occ, 1)
        kpis["adr_delta"] = round(adr_today - prev_adr, 1)
        kpis["revpar_delta"] = round(revpar - prev_revpar, 1)
    else:
        kpis["occupancy_delta"] = 0.0
        kpis["adr_delta"] = 0.0
        kpis["revpar_delta"] = 0.0

    return kpis


def compute_room_breakdown(
    bookings: pd.DataFrame, forecast_start: pd.Timestamp, horizon: int
) -> dict:
    """
    Розбивка фактичного попиту по типах номерів за horizon днів.

    Повертає: пропорцію попиту по типах + середній ADR по типах.
    """
    dates = pd.date_range(forecast_start, periods=horizon, freq="D")
    co = bookings[
        (bookings["reservation_status"] == "Check-Out")
        & (bookings["arrival_date"].isin(dates))
    ]

    breakdown = {}
    total_demand = len(co)

    for rt, info in ROOM_TYPES.items():
        rt_data = co[co["reserved_room_type"] == rt]
        count = len(rt_data)
        avg_adr = float(rt_data["adr"].mean()) if count > 0 else 0.0
        proportion = count / total_demand if total_demand > 0 else 0.0

        # Per-day demand
        daily_demand = []
        daily_adr = []
        for d in dates:
            day_data = rt_data[rt_data["arrival_date"] == d]
            daily_demand.append(int(len(day_data)))
            daily_adr.append(round(float(day_data["adr"].mean()), 1) if len(day_data) > 0 else avg_adr)

        breakdown[info["name"]] = {
            "room_code": rt,
            "proportion": round(proportion, 3),
            "avg_adr": round(avg_adr, 1),
            "daily_demand": daily_demand,
            "daily_adr": daily_adr,
        }

    return breakdown


def compute_forecast_fallback(daily: pd.DataFrame, date_idx: int, horizon: int) -> dict:
    """
    Fallback прогноз: rolling_7 + trend (без моделей).

    Використовується якщо ensemble не натреновано.
    """
    demand = daily["demand"].values.astype(float)
    end = date_idx + 1
    actual_start = end
    actual_end = min(end + horizon, len(demand))

    # Rolling 7-day mean
    rolling_7 = float(np.mean(demand[max(0, end - 7) : end]))

    # Trend: різниця rolling 7-day vs 14-day
    rolling_14 = float(np.mean(demand[max(0, end - 14) : end]))
    trend = rolling_7 - rolling_14

    # Seasonal pattern: останній тиждень нормалізований
    last_week = demand[max(0, end - 7) : end]
    if len(last_week) == 7:
        week_pattern = last_week / last_week.mean() if last_week.mean() > 0 else np.ones(7)
    else:
        week_pattern = np.ones(horizon)

    predicted = []
    for i in range(horizon):
        val = (rolling_7 + trend * (i + 1) / 7) * week_pattern[i % len(week_pattern)]
        predicted.append(max(0, round(float(val), 1)))

    # Actual values
    actual = demand[actual_start:actual_end].tolist()
    if len(actual) < horizon:
        actual.extend([None] * (horizon - len(actual)))

    # MAPE
    valid = [(p, a) for p, a in zip(predicted, actual) if a is not None and a > 0]
    fold_mape = (
        np.mean([abs(p - a) / a * 100 for p, a in valid]) if valid else None
    )

    return {
        "predicted": predicted,
        "actual": [int(a) if a is not None else None for a in actual],
        "fold_mape": round(fold_mape, 1) if fold_mape is not None else None,
        "per_model": {"Fallback (Rolling+Trend)": predicted},
        "method": "fallback",
    }


def compute_forecast_ensemble(
    ensemble, daily: pd.DataFrame, date_idx: int, horizon: int
) -> dict:
    """
    Прогноз через EnsemblePredictor.
    """
    demand = daily["demand"].values.astype(float)
    train_data = daily.iloc[: date_idx + 1].copy()

    # Перевіряємо наявність OTB features
    otb_available = "otb_d1" in train_data.columns

    try:
        result = ensemble.predict(train_data, horizon=horizon, otb_available=otb_available)
        predicted = [round(float(v), 1) for v in result["predicted_demand"]]
    except Exception as e:
        print(f"    Ensemble predict failed: {e}, using fallback")
        return compute_forecast_fallback(daily, date_idx, horizon)

    # Actual values
    actual_start = date_idx + 1
    actual_end = min(actual_start + horizon, len(demand))
    actual = demand[actual_start:actual_end].tolist()
    if len(actual) < horizon:
        actual.extend([None] * (horizon - len(actual)))

    # MAPE
    valid = [(p, a) for p, a in zip(predicted, actual) if a is not None and a > 0]
    fold_mape = (
        np.mean([abs(p - a) / a * 100 for p, a in valid]) if valid else None
    )

    # Per-model predictions
    per_model = {}
    for name, preds in result.get("per_model_predictions", {}).items():
        if preds is not None:
            per_model[name] = [round(float(v), 1) for v in preds[:horizon]]

    return {
        "predicted": predicted,
        "actual": [int(a) if a is not None else None for a in actual],
        "fold_mape": round(fold_mape, 1) if fold_mape is not None else None,
        "per_model": per_model,
        "method": "ensemble",
        "tier": result.get("tier_used", 2),
        "weights": result.get("model_weights", {}),
    }


def compute_pricing(
    predicted: list[float],
    room_breakdown: dict,
    base_adr: float,
) -> dict:
    """
    Оптимізація цін через SLSQP для кожного типу номера.
    """
    n_days = len(predicted)

    # Room configs та forecast demands
    room_configs = []
    forecast_demands = {}
    base_prices = {}

    for rt_code, rt_info in ROOM_TYPES.items():
        rt_name = rt_info["name"]
        bd = room_breakdown.get(rt_name, {})
        proportion = bd.get("proportion", 0.0)
        avg_adr = bd.get("avg_adr", base_adr)

        if proportion < 0.005:
            # Пропускаємо типи з мізерним попитом
            continue

        config = RoomTypeConfig(
            name=rt_name,
            capacity=rt_info["capacity"],
            price_min=rt_info["price_min"],
            price_max=rt_info["price_max"],
            base_demand=np.mean(predicted) * proportion,
            elasticity=rt_info["elasticity"],
        )
        room_configs.append(config)

        # Попит по дням = total predicted * proportion
        demands = [max(1.0, p * proportion) for p in predicted]
        forecast_demands[rt_name] = np.array(demands)
        base_prices[rt_name] = avg_adr if avg_adr > 0 else base_adr

    if not room_configs:
        return {"rooms": {}, "total_optimized_revenue": 0, "total_baseline_revenue": 0,
                "total_actual_revenue": 0, "lift_pct": 0}

    # Оптимізація
    try:
        result = optimize_pricing(
            room_configs=room_configs,
            forecast_demands=forecast_demands,
            base_prices=base_prices,
            n_days=n_days,
        )
    except Exception as e:
        print(f"    Pricing optimization failed: {e}")
        return {"rooms": {}, "total_optimized_revenue": 0, "total_baseline_revenue": 0,
                "total_actual_revenue": 0, "lift_pct": 0}

    rooms_output = {}
    for config in room_configs:
        name = config.name
        rooms_output[name] = {
            "base_price": round(base_prices[name], 1),
            "optimal": [round(p, 1) for p in result["optimal_prices"].get(name, [])],
            "exp_demand": [round(d, 1) for d in result["expected_demand"].get(name, [])],
        }

    return {
        "rooms": rooms_output,
        "total_optimized_revenue": round(result["expected_revenue"], 0),
        "total_baseline_revenue": round(result["baseline_revenue"], 0),
        "lift_pct": round(result["revenue_improvement_pct"], 2),
    }


def compute_actual_revenue(
    bookings: pd.DataFrame, forecast_start: pd.Timestamp, horizon: int
) -> float:
    """Фактичний дохід за horizon днів."""
    dates = pd.date_range(forecast_start, periods=horizon, freq="D")
    co = bookings[
        (bookings["reservation_status"] == "Check-Out")
        & (bookings["arrival_date"].isin(dates))
    ]
    return float(co["adr"].sum()) if len(co) > 0 else 0.0


def build_simulation_entry(
    daily: pd.DataFrame,
    bookings: pd.DataFrame,
    otb: pd.DataFrame,
    date_idx: int,
    ensemble=None,
) -> dict:
    """Збирає всі дані для однієї дати."""
    row = daily.iloc[date_idx]
    current_date = pd.Timestamp(row["date"])
    forecast_start = current_date + pd.Timedelta(days=1)
    forecast_dates = pd.date_range(forecast_start, periods=HORIZON, freq="D")

    # 1. KPI
    kpis = compute_kpis(daily, date_idx)

    # 2. Forecast
    if ensemble is not None and ensemble.loaded:
        forecast = compute_forecast_ensemble(ensemble, daily, date_idx, HORIZON)
    else:
        forecast = compute_forecast_fallback(daily, date_idx, HORIZON)

    # 3. Room breakdown (actual)
    room_breakdown = compute_room_breakdown(bookings, forecast_start, HORIZON)

    # 4. Pricing
    base_adr = float(row["avg_adr"]) if row["avg_adr"] > 0 else 100.0
    pricing = compute_pricing(forecast["predicted"], room_breakdown, base_adr)

    # Actual revenue
    actual_revenue = compute_actual_revenue(bookings, forecast_start, HORIZON)
    pricing["total_actual_revenue"] = round(actual_revenue, 0)

    # 5. OTB snapshot
    otb_row = otb[otb["date"] == current_date]
    if len(otb_row) > 0:
        otb_data = {
            "d1": int(otb_row["otb_d1"].iloc[0]),
            "d2": int(otb_row["otb_d2"].iloc[0]),
            "d3": int(otb_row["otb_d3"].iloc[0]),
            "d4": int(otb_row["otb_d4"].iloc[0]),
            "d5": int(otb_row["otb_d5"].iloc[0]),
            "d6": int(otb_row["otb_d6"].iloc[0]),
            "d7": int(otb_row["otb_d7"].iloc[0]),
            "sum_7d": int(otb_row["otb_7d_sum"].iloc[0]),
            "pickup": int(otb_row["otb_pickup_7d"].iloc[0]),
        }
    else:
        otb_data = None

    # 6. 30-day history
    hist_start = max(0, date_idx - HISTORY_DAYS + 1)
    hist = daily.iloc[hist_start : date_idx + 1]
    history_30d = {
        "dates": [d.strftime("%Y-%m-%d") for d in hist["date"]],
        "demand": [int(d) for d in hist["demand"]],
        "adr": [round(float(a), 1) for a in hist["avg_adr"]],
    }

    return {
        "current_date": current_date.strftime("%Y-%m-%d"),
        "forecast_dates": [d.strftime("%Y-%m-%d") for d in forecast_dates],
        "season": get_season(current_date.month),
        "day_of_week": int(current_date.dayofweek),
        "kpis": kpis,
        "forecast": forecast,
        "otb": otb_data,
        "history_30d": history_30d,
        "pricing": pricing,
        "room_breakdown": room_breakdown,
    }


def compute_cumulative(entries: list[dict]) -> dict:
    """Кумулятивні метрики по всіх датах."""
    total_actual = sum(e["pricing"]["total_actual_revenue"] for e in entries)
    total_optimized = sum(e["pricing"]["total_optimized_revenue"] for e in entries)

    mapes = [e["forecast"]["fold_mape"] for e in entries if e["forecast"]["fold_mape"] is not None]
    avg_mape = np.mean(mapes) if mapes else 0

    # MAPE by season
    season_mapes: dict[str, list] = {}
    for e in entries:
        m = e["forecast"]["fold_mape"]
        if m is not None:
            season_mapes.setdefault(e["season"], []).append(m)

    mape_by_season = {s: round(np.mean(v), 1) for s, v in season_mapes.items()}

    overall_lift = (
        (total_optimized - total_actual) / total_actual * 100
        if total_actual > 0
        else 0
    )

    return {
        "total_actual_revenue": round(total_actual, 0),
        "total_optimized_revenue": round(total_optimized, 0),
        "overall_lift_pct": round(overall_lift, 1),
        "avg_mape": round(avg_mape, 1),
        "mape_by_season": mape_by_season,
    }


def load_ensemble():
    """Завантажує EnsemblePredictor якщо моделі натреновані."""
    meta_path = ENSEMBLE_DIR / "ensemble_metadata.json"
    if not meta_path.exists():
        print("Ensemble metadata не знайдено — використовується fallback прогноз")
        return None

    try:
        from models.ensemble import EnsemblePredictor
        ensemble = EnsemblePredictor.load(ENSEMBLE_DIR)
        return ensemble
    except Exception as e:
        print(f"Помилка завантаження ensemble: {e} — використовується fallback")
        return None


def main():
    print("=" * 60)
    print("Simulation Pre-Compute")
    print("=" * 60)

    t0 = time.time()

    # 1. Завантаження даних
    print("\n[1/4] Завантаження даних...")
    daily = pd.read_parquet(PROCESSED_DIR / "time_series_daily.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    print(f"  Daily: {len(daily)} днів ({daily['date'].min().date()} — {daily['date'].max().date()})")

    bookings = pd.read_parquet(PROCESSED_DIR / "cleaned_bookings.parquet")
    bookings["arrival_date"] = pd.to_datetime(bookings["arrival_date"])
    print(f"  Bookings: {len(bookings)} записів")

    otb = pd.read_csv(EXTERNAL_DIR / "otb_features.csv", parse_dates=["date"])
    print(f"  OTB: {len(otb)} днів")

    # Додаємо OTB features до daily (для ensemble)
    daily = daily.merge(otb, on="date", how="left")
    for col in otb.columns:
        if col != "date" and col in daily.columns:
            daily[col] = daily[col].fillna(0)

    # Додаємо external features якщо є
    ext_features = [
        "demand_ewma_7", "demand_ewma_14", "demand_momentum_7",
        "demand_std_7", "demand_std_14", "is_holiday",
        "days_to_next_holiday", "days_after_holiday",
    ]
    missing = [f for f in ext_features if f not in daily.columns]
    if missing:
        print(f"  Відсутні features (буде 0): {missing}")
        for f in missing:
            daily[f] = 0

    # Room type stats (для metadata)
    co = bookings[bookings["reservation_status"] == "Check-Out"]
    room_stats = {}
    for rt_code, rt_info in ROOM_TYPES.items():
        rt_co = co[co["reserved_room_type"] == rt_code]
        room_stats[rt_code] = {
            "name": rt_info["name"],
            "capacity": rt_info["capacity"],
            "avg_adr": round(float(rt_co["adr"].mean()), 1) if len(rt_co) > 0 else 0,
        }

    # 2. Завантаження ensemble
    print("\n[2/4] Завантаження моделей...")
    ensemble = load_ensemble()

    # 3. Генерація entries
    print(f"\n[3/4] Генерація simulation entries...")
    sim_indices = list(range(SIM_START_IDX, min(SIM_END_IDX + 1, len(daily) - HORIZON), SIM_STEP))
    n_dates = len(sim_indices)
    print(f"  {n_dates} дат: idx {sim_indices[0]}..{sim_indices[-1]}")
    print(f"  Dates: {daily.iloc[sim_indices[0]]['date'].date()} — {daily.iloc[sim_indices[-1]]['date'].date()}")

    entries = []
    for i, idx in enumerate(sim_indices):
        date_str = daily.iloc[idx]["date"].strftime("%Y-%m-%d")
        print(f"  [{i+1}/{n_dates}] {date_str}...", end=" ", flush=True)

        entry = build_simulation_entry(daily, bookings, otb, idx, ensemble)
        entries.append(entry)

        mape = entry["forecast"]["fold_mape"]
        mape_str = f"MAPE={mape:.1f}%" if mape is not None else "MAPE=N/A"
        rev_opt = entry["pricing"]["total_optimized_revenue"]
        print(f"{mape_str}, Revenue opt=${rev_opt:,.0f}")

    # 4. Збірка та збереження
    print(f"\n[4/4] Збереження...")
    cumulative = compute_cumulative(entries)

    method = entries[0]["forecast"]["method"] if entries else "unknown"
    model_info = {
        "name": "MPT6 Ensemble" if method == "ensemble" else "Fallback (Rolling+Trend)",
        "tier1_mape": 6.12 if method == "ensemble" else None,
        "tier2_mape": 19.01 if method == "ensemble" else None,
    }

    simulation_data = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "n_dates": n_dates,
            "total_rooms": TOTAL_ROOMS,
            "room_types": room_stats,
            "model_info": model_info,
            "horizon": HORIZON,
            "sim_range": f"{daily.iloc[sim_indices[0]]['date'].date()} — {daily.iloc[sim_indices[-1]]['date'].date()}",
        },
        "entries": entries,
        "cumulative": cumulative,
    }

    SIM_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(simulation_data, f, ensure_ascii=False, indent=2)

    file_size = OUTPUT_PATH.stat().st_size / 1024
    elapsed = time.time() - t0

    print(f"\n{'=' * 60}")
    print(f"Готово! {OUTPUT_PATH} ({file_size:.0f} KB)")
    print(f"Дат: {n_dates}, Avg MAPE: {cumulative['avg_mape']:.1f}%")
    print(f"Revenue lift: {cumulative['overall_lift_pct']:.1f}%")
    print(f"Час: {elapsed:.1f}с")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
