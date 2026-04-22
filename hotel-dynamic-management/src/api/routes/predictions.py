"""Ендпоінт прогнозування попиту."""
from datetime import timedelta

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import DemandPredictionRequest, DemandPredictionResponse

router = APIRouter()


@router.post("/predict/demand", response_model=DemandPredictionResponse)
async def predict_demand(request: DemandPredictionRequest):
    """
    Прогноз попиту.

    Якщо MPT6 Ensemble доступний — використовує його (Two-Tier).
    Інакше — fallback на стару LSTM модель.
    """
    from src.api.main import model_artifacts

    ensemble = model_artifacts.get("ensemble")
    daily_data = model_artifacts.get("daily_data")
    metadata = model_artifacts.get("metadata", {})

    if daily_data is None:
        raise HTTPException(status_code=400, detail="Історичні дані недоступні")

    horizon = request.horizon
    dates = [
        (request.start_date + timedelta(days=i)).isoformat()
        for i in range(horizon)
    ]

    # === Ensemble path ===
    if ensemble is not None:
        otb_available = model_artifacts.get("otb_available", False)
        # Перевіряємо наявність OTB колонок у daily_data
        has_otb_cols = any(c.startswith("otb_") for c in daily_data.columns)
        otb_for_predict = otb_available and has_otb_cols

        result = ensemble.predict(daily_data, horizon=horizon, otb_available=otb_for_predict)

        tier = result["tier_used"]
        tier_mape = metadata.get(f"tier{tier}", {}).get("mape", 0.0)

        return DemandPredictionResponse(
            dates=dates,
            predicted_demand=[round(float(x), 1) for x in result["predicted_demand"]],
            confidence_lower=[round(float(x), 1) for x in result["confidence_lower"]],
            confidence_upper=[round(float(x), 1) for x in result["confidence_upper"]],
            model_version=metadata.get("version", "3.0.0"),
            mape=tier_mape,
            tier_used=tier,
            model_type="ensemble",
            model_weights=result["model_weights"],
            per_model_predictions=result["per_model_predictions"],
        )

    # === Legacy LSTM path ===
    model = model_artifacts.get("lstm_model")
    scaler = model_artifacts.get("scaler")

    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Модель не завантажена")

    window_size = metadata["window_size"]
    lstm_cols = metadata["lstm_cols"]

    if len(daily_data) < window_size:
        raise HTTPException(
            status_code=400,
            detail=f"Недостатньо історичних даних (потрібно {window_size} днів)",
        )

    recent_data = daily_data[lstm_cols].values[-window_size:].astype(float)
    recent_scaled = scaler.transform(recent_data)

    X_input = recent_scaled.reshape(1, window_size, len(lstm_cols))
    y_pred_scaled = model.predict(X_input, verbose=0)[0]

    n_features = len(lstm_cols)
    dummy = np.zeros((len(y_pred_scaled), n_features))
    dummy[:, 0] = y_pred_scaled
    y_pred = scaler.inverse_transform(dummy)[:, 0]

    horizon = min(horizon, len(y_pred))
    predicted = y_pred[:horizon].tolist()

    predicted_arr = np.array(predicted)
    margin = predicted_arr * 0.10

    return DemandPredictionResponse(
        dates=dates[:horizon],
        predicted_demand=[round(float(x), 1) for x in predicted],
        confidence_lower=[round(float(max(0, x - m)), 1) for x, m in zip(predicted, margin)],
        confidence_upper=[round(float(x + m), 1) for x, m in zip(predicted, margin)],
        model_version=metadata.get("version", "unknown"),
        mape=metadata.get("mape", 0.0),
        model_type="lstm",
    )
