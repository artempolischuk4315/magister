"""Модуль завантаження та валідації даних."""
import pandas as pd
from pathlib import Path

from src.config import settings

EXPECTED_COLUMNS = [
    "hotel", "is_canceled", "lead_time", "arrival_date_year",
    "arrival_date_month", "arrival_date_week_number",
    "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "meal", "country", "market_segment", "distribution_channel",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type",
    "assigned_room_type", "booking_changes", "deposit_type",
    "agent", "company", "days_in_waiting_list", "customer_type",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
    "reservation_status", "reservation_status_date",
]


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """
    Завантажує сирий CSV і перевіряє наявність усіх очікуваних колонок.

    Параметри:
        path: шлях до CSV файлу (за замовчуванням з config)

    Повертає:
        DataFrame з сирими даними бронювань
    """
    path = path or settings.RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Файл даних не знайдено: {path}\n"
            f"Завантажте датасет: python scripts/download_data.py"
        )

    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Відсутні очікувані колонки: {missing}")

    return df


def load_processed_data(name: str = "cleaned_bookings") -> pd.DataFrame:
    """Завантажує оброблений Parquet файл."""
    path = settings.PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Оброблені дані не знайдено: {path}\n"
            f"Спочатку запустіть pipeline: python scripts/train_pipeline.py"
        )
    return pd.read_parquet(path)
