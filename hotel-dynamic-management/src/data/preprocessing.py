"""
Препроцесинг: очищення, обробка пропусків, кодування.

Цей модуль перетворює сирі дані бронювань у чистий формат,
готовий для feature engineering та моделювання.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

CATEGORICAL_COLS = [
    "hotel", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type",
    "assigned_room_type", "deposit_type", "customer_type",
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Базове очищення сирих даних.

    Кроки:
    1. Видалення рядків з від'ємним або аномально високим ADR
    2. Заповнення пропусків (children, country, agent, company)
    3. Створення повної дати прибуття (arrival_date)
    4. Фільтрація: мінімум 1 ніч перебування
    """
    df = df.copy()

    # Видалення аномалій ADR
    df = df[df["adr"] >= 0]
    df = df[df["adr"] < 5000]

    # Заповнення пропусків
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0).astype(int)
    df["company"] = df["company"].fillna(0).astype(int)

    # Створення повної дати прибуття
    df["arrival_date_month_num"] = df["arrival_date_month"].map(MONTH_MAP)
    df["arrival_date"] = pd.to_datetime(
        df[["arrival_date_year", "arrival_date_month_num", "arrival_date_day_of_month"]]
        .rename(columns={
            "arrival_date_year": "year",
            "arrival_date_month_num": "month",
            "arrival_date_day_of_month": "day",
        }),
        errors="coerce",
    )
    # Видалення рядків з некоректними датами
    df = df.dropna(subset=["arrival_date"])

    # Тривалість перебування
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df = df[df["total_nights"] > 0]

    return df.reset_index(drop=True)


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Кодування категоріальних змінних через LabelEncoder.

    Повертає:
        (закодований DataFrame, словник {колонка: LabelEncoder})
    """
    encoders = {}
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def scale_features(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, MinMaxScaler]:
    """
    Масштабування числових ознак через MinMaxScaler (до діапазону [0, 1]).

    MinMaxScaler обраний замість StandardScaler, оскільки LSTM
    краще працює з даними в обмеженому діапазоні.
    """
    scaler = MinMaxScaler()
    df = df.copy()
    df[columns] = scaler.fit_transform(df[columns])
    return df, scaler
