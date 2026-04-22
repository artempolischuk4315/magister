"""
Скрипт завантаження датасету Hotel Booking Demand з Kaggle.

Перед запуском:
1. pip install kaggle
2. Покласти kaggle.json (API token) у ~/.kaggle/kaggle.json
   Або завантажити вручну: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
"""
import sys
from pathlib import Path

# Додаємо корінь проекту до sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings


def download_from_kaggle():
    """Завантаження через Kaggle API."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        output_dir = settings.RAW_DATA_PATH.parent
        output_dir.mkdir(parents=True, exist_ok=True)

        print("Завантаження датасету з Kaggle...")
        api.dataset_download_files(
            "jessemostipak/hotel-booking-demand",
            path=str(output_dir),
            unzip=True,
        )
        print(f"Датасет завантажено до {output_dir}")

    except ImportError:
        print("Kaggle API не встановлено. Встановіть: pip install kaggle")
        print("Або завантажте вручну:")
        print("  https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand")
        print(f"  Покладіть hotel_bookings.csv до {settings.RAW_DATA_PATH}")
        sys.exit(1)
    except Exception as e:
        print(f"Помилка: {e}")
        print("Завантажте вручну:")
        print("  https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand")
        print(f"  Покладіть hotel_bookings.csv до {settings.RAW_DATA_PATH}")
        sys.exit(1)


def verify_data():
    """Перевірка наявності та базової валідності даних."""
    if not settings.RAW_DATA_PATH.exists():
        print(f"ПОМИЛКА: Файл {settings.RAW_DATA_PATH} не знайдено!")
        return False

    import pandas as pd

    df = pd.read_csv(settings.RAW_DATA_PATH)
    print(f"Датасет завантажено: {len(df)} рядків, {len(df.columns)} колонок")
    print(f"Колонки: {list(df.columns)}")
    print(f"Типи готелів: {df['hotel'].unique()}")
    print(f"Діапазон дат: {df['arrival_date_year'].min()}-{df['arrival_date_year'].max()}")
    return True


if __name__ == "__main__":
    if not settings.RAW_DATA_PATH.exists():
        download_from_kaggle()
    verify_data()
