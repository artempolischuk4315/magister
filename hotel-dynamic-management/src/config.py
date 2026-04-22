"""Централізована конфігурація проекту."""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """
    Всі налаштування проекту в одному місці.
    Значення можна перевизначити через .env файл або змінні середовища.
    """

    # Шляхи
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    RAW_DATA_PATH: Path = Path(__file__).parent.parent / "data" / "raw" / "hotel_bookings.csv"
    PROCESSED_DIR: Path = Path(__file__).parent.parent / "data" / "processed"
    SPLITS_DIR: Path = Path(__file__).parent.parent / "data" / "splits"
    MODELS_DIR: Path = Path(__file__).parent.parent / "models"
    ENSEMBLE_DIR: Path = Path(__file__).parent.parent / "models" / "ensemble"

    # ML: Random Forest
    RF_N_ESTIMATORS: int = 200
    RF_MAX_FEATURES: int = 12

    # ML: LSTM (оптимальні параметри після grid search, MAPE=14.31%)
    WINDOW_SIZE: int = 14
    HORIZON: int = 7
    LSTM_UNITS_1: int = 128
    LSTM_UNITS_2: int = 64
    LSTM_DENSE_UNITS: int = 32
    LSTM_DROPOUT: float = 0.3
    LSTM_LEARNING_RATE: float = 0.001
    LSTM_BATCH_SIZE: int = 32
    LSTM_EPOCHS: int = 150
    LSTM_PATIENCE: int = 20
    LSTM_BIDIRECTIONAL: bool = False
    LSTM_LOSS: str = "mse"            # Функція втрат: "mse", "huber", "mae"
    LSTM_HUBER_DELTA: float = 0.3     # Delta для Huber loss (на [0,1] scaled даних)
    FORCE_SEASONAL_FEATURES: str = "holidays"  # Force-include: "none", "holidays", "fourier", "all"
    SCALER_TYPE: str = "robust"  # "minmax" або "robust"

    # ML: LightGBM
    LGBM_N_ESTIMATORS: int = 300
    LGBM_MAX_DEPTH: int = 7
    LGBM_LEARNING_RATE: float = 0.05
    LGBM_NUM_LEAVES: int = 31
    LGBM_SUBSAMPLE: float = 0.8
    LGBM_COLSAMPLE_BYTREE: float = 0.8
    LGBM_MIN_CHILD_SAMPLES: int = 10

    # Ensemble (walk-forward only)
    ENSEMBLE_LSTM_WEIGHT: float = 0.5  # вага LSTM у ensemble (1-w → LightGBM)

    # Residual Correction (walk-forward only)
    RESIDUAL_CORRECTION: bool = True
    RESIDUAL_ALPHA: float = 0.5

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_BASE_URL: str = "http://localhost:8000"

    # Database
    DATABASE_URL: str = "sqlite:///./hotel.db"

    # MLflow
    MLFLOW_TRACKING_URI: str = "sqlite:///./mlruns.db"
    MLFLOW_EXPERIMENT_NAME: str = "hotel-demand-forecasting"

    # Auth (JWT/OAuth2). За замовчуванням вимкнено у dev/прототипі.
    AUTH_ENABLED: bool = False
    AUTH_SECRET_KEY: str = "change-me-in-production"  # openssl rand -hex 32
    AUTH_ALGORITHM: str = "HS256"
    AUTH_TOKEN_EXPIRE_MINUTES: int = 480              # 8 годин

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()

# Створення директорій при імпорті
settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
settings.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
(settings.MODELS_DIR / "best_model").mkdir(parents=True, exist_ok=True)
settings.ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
