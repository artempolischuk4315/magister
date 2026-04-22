"""
On-the-Books (OTB) features для прогнозування попиту.

OTB — це forward-looking ознаки, побудовані з booking-level даних:
для кожного дня T підраховуються вже підтверджені бронювання на T+1..T+7.

Обґрунтування (Weatherford & Kimes 2003, Talluri & van Ryzin 2004):
- OTB дає пряму інформацію про майбутній попит (кореляція з actual ~0.9+)
- Особливо корисна для коротких горизонтів (d+1..d+3)
- Доповнює temporal features (лаги, rolling) forward-looking сигналом

9 OTB ознак:
- otb_d1..otb_d7: кількість активних бронювань на T+1..T+7
- otb_7d_sum: сума otb_d1..otb_d7
- otb_pickup_7d: різниця otb_7d_sum між T і T-7 (темп набору бронювань)
"""
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "external"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CACHE_FILE = CACHE_DIR / "otb_features.csv"


def load_bookings_for_otb(hotel_type: str | None = None) -> pd.DataFrame:
    """
    Завантажує booking-level дані та обчислює booking_date.

    booking_date = arrival_date - lead_time (день коли бронювання було зроблено)
    reservation_status_date парситься для визначення дати скасування.

    Параметри:
        hotel_type: "City Hotel", "Resort Hotel" або None (всі готелі)

    Повертає:
        DataFrame з колонками: arrival_date, booking_date, is_canceled,
        cancel_date (NaT якщо не скасовано)
    """
    data_path = Path(__file__).parent.parent.parent / "data" / "processed" / "cleaned_bookings.parquet"
    df = pd.read_parquet(data_path)

    # Фільтрація по типу готелю
    if hotel_type is not None:
        df = df[df["hotel"] == hotel_type]
        print(f"  OTB: фільтровано по {hotel_type} ({len(df)} бронювань)")

    # arrival_date вже є datetime
    df["arrival_date"] = pd.to_datetime(df["arrival_date"])

    # booking_date = arrival_date - lead_time
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")

    # reservation_status_date -> cancel_date (тільки для скасованих)
    df["reservation_status_date"] = pd.to_datetime(df["reservation_status_date"])
    df["cancel_date"] = pd.NaT
    mask_canceled = df["is_canceled"] == 1
    df.loc[mask_canceled, "cancel_date"] = df.loc[mask_canceled, "reservation_status_date"]

    return df[["arrival_date", "booking_date", "is_canceled", "cancel_date"]].copy()


def compute_otb_features(
    daily_dates: pd.Series,
    hotel_type: str | None = None,
) -> pd.DataFrame:
    """
    Обчислює On-the-Books features для кожного дня T.

    Для кожного T і горизонту d=1..7:
        OTB(T, d) = кількість бронювань, де:
            1. booking_date <= T (заброньовано до T включно)
            2. arrival_date == T + d (заїзд на T+d)
            3. NOT (is_canceled AND cancel_date <= T) (не скасовано до T)

    Preindex по arrival_date для O(1) lookup.

    Параметри:
        daily_dates: Series з датами (daily["date"])
        hotel_type: "City Hotel", "Resort Hotel" або None (combined)

    Повертає:
        DataFrame з колонками: date, otb_d1..otb_d7, otb_7d_sum, otb_pickup_7d
    """
    # Per-hotel кешування
    if hotel_type is not None:
        safe_name = hotel_type.lower().replace(" ", "_")
        cache_file = CACHE_DIR / f"otb_features_{safe_name}.csv"
    else:
        cache_file = CACHE_FILE

    # Перевірка кешу
    if cache_file.exists():
        cached = pd.read_csv(cache_file, parse_dates=["date"])
        cached_dates = set(cached["date"].dt.date)
        needed_dates = set(pd.to_datetime(daily_dates).dt.date)
        if needed_dates.issubset(cached_dates):
            mask = cached["date"].isin(pd.to_datetime(daily_dates))
            print(f"  OTB features з кешу: {cache_file}")
            return cached[mask].reset_index(drop=True)

    print(f"  Обчислення OTB features з booking-level даних (hotel_type={hotel_type})...")
    bookings = load_bookings_for_otb(hotel_type=hotel_type)

    # Preindex: arrival_date -> list of (booking_date, is_canceled, cancel_date)
    arrival_index: dict[pd.Timestamp, list[tuple]] = {}
    for _, row in bookings.iterrows():
        arr_date = row["arrival_date"]
        if arr_date not in arrival_index:
            arrival_index[arr_date] = []
        arrival_index[arr_date].append((
            row["booking_date"],
            row["is_canceled"],
            row["cancel_date"],
        ))

    dates = pd.to_datetime(daily_dates)
    results = []

    for T in dates:
        row = {"date": T}
        for d in range(1, 8):
            target_date = T + pd.Timedelta(days=d)
            bookings_for_date = arrival_index.get(target_date, [])

            active_count = 0
            for booking_date, is_canceled, cancel_date in bookings_for_date:
                # Заброньовано до T включно
                if booking_date > T:
                    continue
                # Не скасовано до T
                if is_canceled and pd.notna(cancel_date) and cancel_date <= T:
                    continue
                active_count += 1

            row[f"otb_d{d}"] = active_count

        # Агреговані ознаки
        row["otb_7d_sum"] = sum(row[f"otb_d{d}"] for d in range(1, 8))
        results.append(row)

    result_df = pd.DataFrame(results)

    # otb_pickup_7d: різниця otb_7d_sum з тижнем тому
    result_df["otb_pickup_7d"] = result_df["otb_7d_sum"].diff(7).fillna(0)

    # Кешування
    result_df.to_csv(cache_file, index=False)
    print(f"  OTB features кешовано: {cache_file} ({len(result_df)} днів)")
    print(f"  Колонки: {[c for c in result_df.columns if c != 'date']}")

    return result_df
