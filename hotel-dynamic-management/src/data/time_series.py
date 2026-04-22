"""
Агрегація бронювань у часовий ряд та створення sliding windows для LSTM.

Ключові перетворення:
1. Бронювання (119K рядків) -> Щоденний попит (~793 дні)
2. Щоденний попит -> Sliding windows для LSTM (X: вхід, y: ціль)
"""
import pandas as pd
import numpy as np
import holidays
from typing import Literal


def aggregate_to_daily(
    df: pd.DataFrame,
    hotel_type: Literal["City Hotel", "Resort Hotel"] | None = None,
    room_type: str | None = None,
) -> pd.DataFrame:
    """
    Агрегує дані бронювань до щоденного рівня.

    Параметри:
        df: DataFrame з очищеними бронюваннями (після preprocessing + feature engineering)
        hotel_type: фільтр по типу готелю (None = обидва)
        room_type: фільтр по типу номера (None = всі)

    Повертає DataFrame з колонками:
        date, demand, total_bookings, cancellation_rate,
        avg_adr, avg_lead_time, total_revenue, avg_guests,
        day_of_week, month, is_weekend
    """
    df_filtered = df.copy()
    if hotel_type:
        df_filtered = df_filtered[df_filtered["hotel"] == hotel_type]
    if room_type:
        df_filtered = df_filtered[df_filtered["reserved_room_type"] == room_type]

    # Агрегація: demand = кількість фактичних заїздів (Check-Out) за день
    # No-Show (is_canceled=0, але не приїхав) виключаються — це ~1.6% бронювань
    agg_dict = {
        "demand": ("reservation_status", lambda x: (x == "Check-Out").sum()),
        "total_bookings": ("is_canceled", "count"),
        "cancellation_rate": ("is_canceled", "mean"),
        "avg_adr": ("adr", "mean"),
        "std_adr": ("adr", "std"),
        "avg_lead_time": ("lead_time", "mean"),
        "total_revenue": ("revenue", "sum"),
        "avg_guests": ("total_guests", "mean"),
        "avg_nights": ("total_nights", "mean"),
        "weekend_stays_ratio": ("is_weekend_stay", "mean"),
        "repeated_guest_ratio": ("is_repeated_guest", "mean"),
    }

    # Додаткові агрегації, якщо колонки існують
    optional_aggs = {
        "avg_booking_changes": ("booking_changes", "mean"),
        "avg_special_requests": ("total_of_special_requests", "mean"),
        "avg_parking": ("required_car_parking_spaces", "mean"),
    }
    for key, (col, func) in optional_aggs.items():
        if col in df_filtered.columns:
            agg_dict[key] = (col, func)

    daily = df_filtered.groupby("arrival_date").agg(**agg_dict).reset_index()

    daily.rename(columns={"arrival_date": "date"}, inplace=True)
    daily = daily.sort_values("date").reset_index(drop=True)

    # Заповнення пропущених дат нулями
    full_range = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = daily.set_index("date").reindex(full_range, fill_value=0).reset_index()
    daily.rename(columns={"index": "date"}, inplace=True)

    # std_adr може мати NaN (один запис за день) -- заповнюємо 0
    daily["std_adr"] = daily["std_adr"].fillna(0)

    # Часові ознаки на рівні часового ряду
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["is_weekend"] = daily["day_of_week"].isin([5, 6]).astype(int)
    daily["is_summer"] = daily["month"].isin([6, 7, 8]).astype(int)
    daily["is_high_season"] = daily["month"].isin([6, 7, 8, 12]).astype(int)

    # Святкові дні Португалії (дані з португальських готелів)
    pt_holidays = holidays.Portugal(
        years=range(
            daily["date"].dt.year.min(),
            daily["date"].dt.year.max() + 1,
        )
    )
    daily["is_holiday"] = daily["date"].apply(
        lambda d: 1 if d in pt_holidays else 0
    ).astype(int)

    # Відстань до найближчого свята (0-30, capped)
    holiday_dates_ts = pd.DatetimeIndex(sorted(pt_holidays.keys()))

    def _days_to_next_holiday(date):
        future = holiday_dates_ts[holiday_dates_ts >= date]
        return min(int((future[0] - date).days), 30) if len(future) > 0 else 30

    def _days_after_last_holiday(date):
        past = holiday_dates_ts[holiday_dates_ts <= date]
        return min(int((date - past[-1]).days), 7) if len(past) > 0 else 7

    daily["days_to_next_holiday"] = daily["date"].apply(_days_to_next_holiday)
    daily["days_after_holiday"] = daily["date"].apply(_days_after_last_holiday)

    # Лагові ознаки (попит за попередні дні)
    daily["demand_lag_1"] = daily["demand"].shift(1).fillna(0)
    daily["demand_lag_7"] = daily["demand"].shift(7).fillna(0)
    daily["demand_lag_14"] = daily["demand"].shift(14).fillna(0)
    daily["demand_lag_21"] = daily["demand"].shift(21).fillna(0)
    daily["demand_lag_28"] = daily["demand"].shift(28).fillna(0)
    daily["demand_rolling_7"] = daily["demand"].rolling(7, min_periods=1).mean()
    daily["demand_rolling_14"] = daily["demand"].rolling(14, min_periods=1).mean()
    daily["demand_rolling_28"] = daily["demand"].rolling(28, min_periods=1).mean()
    daily["adr_rolling_7"] = daily["avg_adr"].rolling(7, min_periods=1).mean()

    # EWMA (Exponentially Weighted Moving Average) — більша вага нещодавнім спостереженням
    daily["demand_ewma_7"] = daily["demand"].ewm(span=7, min_periods=1).mean()
    daily["demand_ewma_14"] = daily["demand"].ewm(span=14, min_periods=1).mean()

    # Momentum — різниця з лагом (тренд)
    daily["demand_momentum_7"] = daily["demand"] - daily["demand_lag_7"]

    # Rolling volatility (стандартне відхилення)
    daily["demand_std_7"] = daily["demand"].rolling(7, min_periods=1).std().fillna(0)
    daily["demand_std_14"] = daily["demand"].rolling(14, min_periods=1).std().fillna(0)

    # Тренд скасувань
    daily["cancel_rate_rolling_7"] = daily["cancellation_rate"].rolling(7, min_periods=1).mean()

    # Зміна ціни за тиждень (ADR momentum)
    adr_lag_7 = daily["avg_adr"].shift(7).fillna(daily["avg_adr"])
    daily["adr_momentum_7"] = daily["avg_adr"] - adr_lag_7

    # Циклічне Fourier-кодування (неперервний сигнал сезонності замість дискретних чисел)
    daily["dow_sin"] = np.sin(2 * np.pi * daily["day_of_week"] / 7)
    daily["dow_cos"] = np.cos(2 * np.pi * daily["day_of_week"] / 7)
    daily["month_sin"] = np.sin(2 * np.pi * daily["month"] / 12)
    daily["month_cos"] = np.cos(2 * np.pi * daily["month"] / 12)

    return daily


def create_sliding_windows(
    data: np.ndarray,
    window_size: int = 30,
    horizon: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Створює sliding windows для LSTM.

    Простими словами:
    - Беремо 30 днів даних (window_size) як ВХІД
    - Наступні 7 днів (horizon) попиту як ЦІЛЬ (що хочемо передбачити)
    - Зсуваємо вікно на 1 день і повторюємо

    Параметри:
        data: 2D масив (num_days, num_features) -- вже масштабований
        window_size: кількість днів на вхід (lookback period)
        horizon: кількість днів прогнозу

    Повертає:
        X: (num_windows, window_size, num_features) -- вхід LSTM
        y: (num_windows, horizon) -- ціль (тільки demand, перший стовпець)

    Припущення: demand -- це перший стовпець у data (col 0).
    """
    X, y = [], []
    for i in range(len(data) - window_size - horizon + 1):
        X.append(data[i: i + window_size])
        y.append(data[i + window_size: i + window_size + horizon, 0])
    return np.array(X), np.array(y)
