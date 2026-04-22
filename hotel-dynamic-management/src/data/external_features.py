"""
Зовнішні ознаки для покращення прогнозування попиту.

Джерела:
1. Погода (Open-Meteo Historical API) — температура, опади, сонячні години
2. Google Trends — інтерес до запитів "hotel portugal", "hotel lisbon", "algarve vacation"
3. Свята сусідніх країн (holidays) — Іспанія, UK, Німеччина, Франція

Обґрунтування (Salamanis 2022, Rojas & Jatowt 2025):
- Погода корелює з попитом (пляжні курорти, міський туризм)
- Google Trends — leading indicator (search → book → arrive)
- Свята сусідів — генерують імпульси попиту (короткі подорожі)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "external"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Координати готелів (Португалія)
LOCATIONS = {
    "City Hotel": {"lat": 38.72, "lon": -9.14, "name": "lisbon"},
    "Resort Hotel": {"lat": 37.02, "lon": -7.93, "name": "algarve"},
}

# Країни-джерела туристів у Португалію
TOURIST_COUNTRIES = {
    "ES": "Spain",
    "GB": "UnitedKingdom",
    "DE": "Germany",
    "FR": "France",
}


def fetch_weather_data(
    start: str,
    end: str,
    lat: float,
    lon: float,
    cache_name: str = "weather",
) -> pd.DataFrame:
    """
    Завантажує погодні дані з Open-Meteo Historical API.

    Параметри:
        start: дата початку (YYYY-MM-DD)
        end: дата кінця (YYYY-MM-DD)
        lat, lon: координати
        cache_name: ім'я для кешу

    Повертає:
        DataFrame з колонками: date, temperature_mean, temperature_max,
        precipitation_sum, sunshine_duration, wind_speed_max
    """
    cache_path = CACHE_DIR / f"{cache_name}.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path, parse_dates=["date"])
        # Перевіряємо покриття
        if df["date"].min() <= pd.Timestamp(start) and df["date"].max() >= pd.Timestamp(end):
            mask = (df["date"] >= start) & (df["date"] <= end)
            return df[mask].reset_index(drop=True)

    import openmeteo_requests
    import requests_cache
    from retry_requests import retry

    # Сесія з кешем та retry
    cache_session = requests_cache.CachedSession(
        str(CACHE_DIR / ".cache"), expire_after=-1
    )
    retry_session = retry(cache_session, retries=3, backoff_factor=0.5)
    om = openmeteo_requests.Client(session=retry_session)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": [
            "temperature_2m_mean",
            "temperature_2m_max",
            "precipitation_sum",
            "sunshine_duration",
            "wind_speed_10m_max",
        ],
        "timezone": "Europe/Lisbon",
    }

    responses = om.weather_api(url, params=params)
    response = responses[0]
    daily = response.Daily()

    dates = pd.date_range(
        start=pd.to_datetime(daily.Time(), unit="s", utc=True),
        end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
        freq=pd.DateOffset(seconds=daily.Interval()),
        inclusive="left",
    )

    df = pd.DataFrame({
        "date": dates,
        "temperature_mean": daily.Variables(0).ValuesAsNumpy(),
        "temperature_max": daily.Variables(1).ValuesAsNumpy(),
        "precipitation_sum": daily.Variables(2).ValuesAsNumpy(),
        "sunshine_duration": daily.Variables(3).ValuesAsNumpy() / 3600,  # секунди → години
        "wind_speed_max": daily.Variables(4).ValuesAsNumpy(),
    })
    df["date"] = df["date"].dt.tz_localize(None)

    # Кешування
    df.to_csv(cache_path, index=False)
    print(f"  Погода кешовано: {cache_path} ({len(df)} днів)")

    return df


def fetch_google_trends(
    start: str,
    end: str,
    keywords: list[str] | None = None,
) -> pd.DataFrame:
    """
    Завантажує тижневий Google Trends, інтерполює до daily.

    Google Trends повертає тижневий індекс інтересу (0-100).
    Інтерполяція: cubic spline до daily для збереження плавності.

    Параметри:
        start: дата початку (YYYY-MM-DD)
        end: дата кінця (YYYY-MM-DD)
        keywords: список запитів (default: hotel-related)

    Повертає:
        DataFrame з колонками: date, trends_hotel_portugal, trends_hotel_lisbon, ...
    """
    cache_path = CACHE_DIR / "google_trends.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path, parse_dates=["date"])
        mask = (df["date"] >= start) & (df["date"] <= end)
        if mask.sum() > 0:
            return df[mask].reset_index(drop=True)

    if keywords is None:
        keywords = ["hotel portugal", "hotel lisbon", "algarve vacation"]

    try:
        from pytrends.request import TrendReq

        pytrends = TrendReq(hl="en-US", tz=0, timeout=(10, 25))

        # pytrends підтримує максимум 5 років за запит
        pytrends.build_payload(keywords, timeframe=f"{start} {end}", geo="")
        weekly = pytrends.interest_over_time()

        if weekly.empty:
            print("  [WARN] Google Trends: порожня відповідь, генеруємо синтетичні дані")
            return _generate_synthetic_trends(start, end, keywords)

        # Видаляємо isPartial якщо є
        if "isPartial" in weekly.columns:
            weekly = weekly.drop(columns=["isPartial"])

        weekly = weekly.reset_index()
        weekly.rename(columns={"date": "date"}, inplace=True)

        # Перейменовуємо колонки
        rename_map = {}
        for kw in keywords:
            safe_name = "trends_" + kw.replace(" ", "_")
            rename_map[kw] = safe_name
        weekly.rename(columns=rename_map, inplace=True)

        # Інтерполяція до daily (cubic)
        daily_dates = pd.date_range(start=start, end=end, freq="D")
        daily_df = pd.DataFrame({"date": daily_dates})
        weekly["date"] = pd.to_datetime(weekly["date"])
        daily_df = daily_df.merge(weekly, on="date", how="left")

        trend_cols = [c for c in daily_df.columns if c.startswith("trends_")]
        for col in trend_cols:
            daily_df[col] = daily_df[col].interpolate(method="cubic").ffill().bfill()

        daily_df.to_csv(cache_path, index=False)
        print(f"  Google Trends кешовано: {cache_path} ({len(daily_df)} днів)")
        return daily_df

    except Exception as e:
        print(f"  [WARN] Google Trends API помилка: {e}")
        print("  Генеруємо синтетичні дані на основі сезонності...")
        return _generate_synthetic_trends(start, end, keywords)


def _generate_synthetic_trends(
    start: str, end: str, keywords: list[str]
) -> pd.DataFrame:
    """
    Генерує синтетичні Google Trends на основі відомої сезонності
    туризму Португалії (пік: літо, мінімум: зима).

    Використовується як fallback коли API недоступний.
    """
    dates = pd.date_range(start=start, end=end, freq="D")
    df = pd.DataFrame({"date": dates})

    for kw in keywords:
        safe_name = "trends_" + kw.replace(" ", "_")
        day_of_year = df["date"].dt.dayofyear
        # Сезонний патерн: пік у липні-серпні (day ~200), мін у січні
        seasonal = 50 + 40 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        # Додаємо невеликий тренд та шум
        noise = np.random.RandomState(42).normal(0, 5, len(dates))
        df[safe_name] = np.clip(seasonal + noise, 0, 100)

    return df


def add_foreign_holidays(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Додає свята Іспанії, UK, Німеччини, Франції.

    Ознаки для кожної країни (XX = country code):
    - is_holiday_XX: бінарна ознака (0/1)
    - days_to_nearest_holiday_XX: відстань до найближчого свята (capped at 30)

    Обґрунтування: свята в країнах-джерелах туристів створюють
    імпульси попиту на готелі в Португалії.
    """
    import holidays as holidays_lib

    dates = pd.to_datetime(daily["date"])
    years = sorted(dates.dt.year.unique())

    for code, country_class in TOURIST_COUNTRIES.items():
        try:
            country_holidays = getattr(holidays_lib, country_class)(years=years)
        except AttributeError:
            country_holidays = holidays_lib.country_holidays(code, years=years)

        holiday_dates = sorted(country_holidays.keys())
        holiday_set = set(holiday_dates)

        is_holiday = []
        days_to_nearest = []

        for d in dates:
            d_date = d.date()
            is_holiday.append(1 if d_date in holiday_set else 0)

            # Відстань до найближчого свята
            if holiday_dates:
                min_dist = min(abs((d_date - hd).days) for hd in holiday_dates)
                days_to_nearest.append(min(min_dist, 30))
            else:
                days_to_nearest.append(30)

        daily[f"is_holiday_{code}"] = is_holiday
        daily[f"days_to_nearest_holiday_{code}"] = days_to_nearest

    return daily


def load_external_features(
    start_date,
    end_date,
    hotel_type: str | None = None,
) -> pd.DataFrame:
    """
    Об'єднує всі зовнішні ознаки в один DataFrame.

    Параметри:
        start_date: дата початку (str або Timestamp)
        end_date: дата кінця (str або Timestamp)
        hotel_type: "City Hotel", "Resort Hotel" або None (combined)

    Повертає:
        DataFrame з колонками: date + всі зовнішні ознаки
    """
    start = str(pd.Timestamp(start_date).date())
    end = str(pd.Timestamp(end_date).date())

    print(f"\n  Завантаження зовнішніх ознак ({start} — {end})...")

    # Базовий DataFrame з датами
    dates = pd.date_range(start=start, end=end, freq="D")
    result = pd.DataFrame({"date": dates})

    # === 1. Погода ===
    if hotel_type == "City Hotel":
        loc = LOCATIONS["City Hotel"]
        weather = fetch_weather_data(start, end, loc["lat"], loc["lon"], f"weather_{loc['name']}")
        weather.columns = ["date"] + [f"weather_{c}" for c in weather.columns if c != "date"]
    elif hotel_type == "Resort Hotel":
        loc = LOCATIONS["Resort Hotel"]
        weather = fetch_weather_data(start, end, loc["lat"], loc["lon"], f"weather_{loc['name']}")
        weather.columns = ["date"] + [f"weather_{c}" for c in weather.columns if c != "date"]
    else:
        # Combined: середнє двох локацій
        w_lisbon = fetch_weather_data(
            start, end, LOCATIONS["City Hotel"]["lat"], LOCATIONS["City Hotel"]["lon"], "weather_lisbon"
        )
        w_algarve = fetch_weather_data(
            start, end, LOCATIONS["Resort Hotel"]["lat"], LOCATIONS["Resort Hotel"]["lon"], "weather_algarve"
        )
        weather_cols = [c for c in w_lisbon.columns if c != "date"]
        weather = pd.DataFrame({"date": w_lisbon["date"]})
        for col in weather_cols:
            weather[f"weather_{col}"] = (w_lisbon[col].values + w_algarve[col].values) / 2

    result = result.merge(weather, on="date", how="left")

    # === 2. Google Trends ===
    trends = fetch_google_trends(start, end)
    result = result.merge(trends, on="date", how="left")

    # === 3. Свята сусідніх країн ===
    result = add_foreign_holidays(result)

    # Заповнення NaN
    for col in result.columns:
        if col != "date":
            result[col] = result[col].ffill().bfill().fillna(0)

    n_features = len(result.columns) - 1
    print(f"  Зовнішніх ознак: {n_features}")
    print(f"  Колонки: {[c for c in result.columns if c != 'date']}")

    return result
