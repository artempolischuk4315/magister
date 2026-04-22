"""
FastAPI додаток для обслуговування прогнозів та оптимізації цін.

Запуск:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
    або: make serve
"""
from contextlib import asynccontextmanager
from pathlib import Path
import json

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.api.routes import predictions, pricing, health, auth

# Глобальне сховище артефактів моделі
model_artifacts: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Завантаження моделей при запуску сервера, очищення при зупинці."""

    # === 1. Спроба завантажити MPT6 Ensemble ===
    ensemble_dir = settings.ENSEMBLE_DIR
    if ensemble_dir.exists() and (ensemble_dir / "ensemble_metadata.json").exists():
        try:
            from src.models.ensemble import EnsemblePredictor
            model_artifacts["ensemble"] = EnsemblePredictor.load(ensemble_dir)
            meta = model_artifacts["ensemble"].metadata
            model_artifacts["metadata"] = meta
            print(f"MPT6 Ensemble v{meta.get('version', '?')} завантажено ({meta.get('model_count', 6)} моделей)")
        except Exception as e:
            print(f"УВАГА: Не вдалося завантажити Ensemble: {e}")

    # === 2. Fallback: стара LSTM модель ===
    if "ensemble" not in model_artifacts:
        model_dir = settings.MODELS_DIR / "best_model"

        model_path = model_dir / "model.keras"
        if model_path.exists():
            import tensorflow as tf
            model_artifacts["lstm_model"] = tf.keras.models.load_model(str(model_path))
            print(f"LSTM модель завантажено з {model_path}")
        else:
            print(f"УВАГА: Модель не знайдено ({model_path}). Ендпоінти прогнозування недоступні.")

        scaler_path = model_dir / "scaler.joblib"
        if scaler_path.exists():
            import joblib
            model_artifacts["scaler"] = joblib.load(str(scaler_path))
            print("Scaler завантажено.")

        meta_path = model_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                model_artifacts["metadata"] = json.load(f)
            print("Metadata завантажено.")

    # === 3. Historical daily data ===
    daily_path = settings.PROCESSED_DIR / "time_series_daily.parquet"
    if daily_path.exists():
        model_artifacts["daily_data"] = pd.read_parquet(daily_path)
        print(f"Historical data завантажено: {len(model_artifacts['daily_data'])} днів")

    # === 4. OTB features availability ===
    otb_path = Path(__file__).parent.parent.parent / "data" / "external" / "otb_features.csv"
    model_artifacts["otb_available"] = otb_path.exists()
    if model_artifacts["otb_available"]:
        print("OTB features доступні")

    yield

    # Cleanup
    model_artifacts.clear()
    print("Ресурси звільнено.")


app = FastAPI(
    title="Hotel Dynamic Management API",
    description=(
        "API для прогнозування попиту та оптимізації цін готельного комплексу. "
        "Використовує MPT6 Ensemble (6 моделей) та стратегію Open Pricing."
    ),
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(auth.router, prefix="/api/v1")
app.include_router(predictions.router, prefix="/api/v1", tags=["Predictions"])
app.include_router(pricing.router, prefix="/api/v1", tags=["Pricing"])
