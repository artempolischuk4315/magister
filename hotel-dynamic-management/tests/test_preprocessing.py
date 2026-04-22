"""Тести для модулю preprocessing."""
import pandas as pd
import numpy as np
import pytest

from src.data.preprocessing import clean_data, encode_categoricals


@pytest.fixture
def sample_raw_data():
    """Мінімальний набір тестових даних."""
    return pd.DataFrame({
        "hotel": ["City Hotel", "Resort Hotel", "City Hotel"],
        "is_canceled": [0, 1, 0],
        "lead_time": [10, 200, 50],
        "arrival_date_year": [2017, 2017, 2017],
        "arrival_date_month": ["July", "August", "September"],
        "arrival_date_week_number": [27, 35, 39],
        "arrival_date_day_of_month": [1, 15, 20],
        "stays_in_weekend_nights": [1, 0, 2],
        "stays_in_week_nights": [2, 3, 1],
        "adults": [2, 1, 2],
        "children": [0, np.nan, 1],
        "babies": [0, 0, 0],
        "meal": ["BB", "HB", "SC"],
        "country": ["PRT", np.nan, "GBR"],
        "market_segment": ["Direct", "Online TA", "Direct"],
        "distribution_channel": ["Direct", "TA/TO", "Direct"],
        "is_repeated_guest": [0, 0, 1],
        "previous_cancellations": [0, 0, 0],
        "previous_bookings_not_canceled": [0, 0, 1],
        "reserved_room_type": ["A", "B", "A"],
        "assigned_room_type": ["A", "B", "A"],
        "booking_changes": [0, 1, 0],
        "deposit_type": ["No Deposit", "No Deposit", "Non Refund"],
        "agent": [9, np.nan, 240],
        "company": [np.nan, np.nan, np.nan],
        "days_in_waiting_list": [0, 0, 0],
        "customer_type": ["Transient", "Transient", "Transient-Party"],
        "adr": [100.0, 150.0, 80.0],
        "required_car_parking_spaces": [0, 0, 1],
        "total_of_special_requests": [1, 0, 2],
        "reservation_status": ["Check-Out", "Canceled", "Check-Out"],
        "reservation_status_date": ["2017-07-04", "2017-08-01", "2017-09-23"],
    })


def test_clean_data_removes_negative_adr(sample_raw_data):
    """Від'ємний ADR повинен бути видалений."""
    sample_raw_data.loc[0, "adr"] = -50
    result = clean_data(sample_raw_data)
    assert (result["adr"] >= 0).all()


def test_clean_data_fills_children_na(sample_raw_data):
    """NaN в children повинен стати 0."""
    result = clean_data(sample_raw_data)
    assert result["children"].isna().sum() == 0


def test_clean_data_fills_country_na(sample_raw_data):
    """NaN в country повинен стати 'Unknown'."""
    result = clean_data(sample_raw_data)
    assert "Unknown" in result["country"].values


def test_clean_data_creates_arrival_date(sample_raw_data):
    """Повна дата прибуття повинна бути створена."""
    result = clean_data(sample_raw_data)
    assert "arrival_date" in result.columns
    assert pd.api.types.is_datetime64_any_dtype(result["arrival_date"])


def test_clean_data_creates_total_nights(sample_raw_data):
    """total_nights повинен бути створений і > 0."""
    result = clean_data(sample_raw_data)
    assert "total_nights" in result.columns
    assert (result["total_nights"] > 0).all()


def test_encode_categoricals(sample_raw_data):
    """Категоріальні змінні повинні бути закодовані числами."""
    cleaned = clean_data(sample_raw_data)
    encoded, encoders = encode_categoricals(cleaned)
    assert encoded["hotel"].dtype in [np.int32, np.int64]
    assert "hotel" in encoders
