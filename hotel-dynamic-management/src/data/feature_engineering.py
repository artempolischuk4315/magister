"""
Створення нових ознак для підвищення якості прогнозування.

Нові ознаки базуються на доменних знаннях готельної індустрії:
- Часові патерни (сезонність, день тижня)
- Агреговані характеристики бронювання
- Дохідні метрики
"""
import pandas as pd
import numpy as np


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Інженерія ознак на рівні окремих бронювань.

    Нові ознаки:
    - is_weekend_stay: чи включає перебування вихідні
    - total_guests: загальна кількість гостей
    - lead_time_bucket: категоризація lead_time (6 бакетів)
    - arrival_day_of_week: день тижня прибуття (0=Пн, 6=Нд)
    - arrival_month: місяць прибуття
    - is_summer: чи літній сезон (червень-серпень)
    - is_high_season: чи високий сезон (червень-серпень + грудень)
    - revenue: розрахунковий дохід (ADR * total_nights)
    """
    df = df.copy()

    # Бінарні ознаки
    df["is_weekend_stay"] = (df["stays_in_weekend_nights"] > 0).astype(int)
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]

    # Бакетування lead_time
    bins = [0, 7, 30, 90, 180, 365, np.inf]
    labels = ["last_minute", "week", "month", "quarter", "half_year", "year_plus"]
    df["lead_time_bucket"] = pd.cut(
        df["lead_time"], bins=bins, labels=labels, include_lowest=True
    )

    # Часові ознаки
    df["arrival_day_of_week"] = df["arrival_date"].dt.dayofweek
    df["arrival_month"] = df["arrival_date"].dt.month
    df["is_summer"] = df["arrival_month"].isin([6, 7, 8]).astype(int)
    df["is_high_season"] = df["arrival_month"].isin([6, 7, 8, 12]).astype(int)

    # Дохід
    df["revenue"] = df["adr"] * df["total_nights"]

    return df
