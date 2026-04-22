"""Ендпоінт оптимізації цін."""
from datetime import timedelta

import numpy as np
from fastapi import APIRouter, Depends, HTTPException

from src.api.auth import Role, require_roles
from src.api.schemas import PricingRequest, PricingResponse
from src.optimization.pricing import optimize_pricing, RoomTypeConfig

router = APIRouter()


@router.post(
    "/optimize/pricing",
    response_model=PricingResponse,
    # У dev-режимі (AUTH_ENABLED=False) dependency пропускає будь-які запити;
    # у продакшені вимагає роль revenue_manager або admin.
    dependencies=[Depends(require_roles(Role.revenue_manager, Role.admin))],
)
async def optimize_prices(request: PricingRequest):
    """
    Оптимізація цін за стратегією Open Pricing.

    1. Прогнозує попит через MPT6 Ensemble (або LSTM fallback)
    2. Оптимізує ціни через scipy SLSQP
    3. Повертає рекомендовані ціни та очікуване покращення доходу
    """
    from src.api.main import model_artifacts

    ensemble = model_artifacts.get("ensemble")
    daily_data = model_artifacts.get("daily_data")
    metadata = model_artifacts.get("metadata", {})
    n_days = request.n_days

    if daily_data is None:
        raise HTTPException(status_code=400, detail="Історичні дані недоступні")

    # === Прогноз попиту ===
    if ensemble is not None:
        otb_available = model_artifacts.get("otb_available", False)
        has_otb_cols = any(c.startswith("otb_") for c in daily_data.columns)
        result = ensemble.predict(daily_data, horizon=n_days,
                                  otb_available=otb_available and has_otb_cols)
        total_demand = np.array(result["predicted_demand"])
    else:
        model = model_artifacts.get("lstm_model")
        scaler = model_artifacts.get("scaler")

        if model is None or scaler is None:
            raise HTTPException(status_code=503, detail="Модель не завантажена")

        window_size = metadata["window_size"]
        lstm_cols = metadata["lstm_cols"]

        if len(daily_data) < window_size:
            raise HTTPException(status_code=400, detail="Недостатньо історичних даних")

        recent_data = daily_data[lstm_cols].values[-window_size:].astype(float)
        recent_scaled = scaler.transform(recent_data)
        X_input = recent_scaled.reshape(1, window_size, len(lstm_cols))
        y_pred_scaled = model.predict(X_input, verbose=0)[0]

        n_features = len(lstm_cols)
        dummy = np.zeros((len(y_pred_scaled), n_features))
        dummy[:, 0] = y_pred_scaled
        total_demand = scaler.inverse_transform(dummy)[:, 0]

    # Розподіл попиту по типах номерів (пропорційно capacity)
    total_capacity = sum(rt.capacity for rt in request.room_types)
    forecast_demands = {}
    base_prices = {}
    room_configs = []

    avg_adr = float(daily_data["avg_adr"].mean()) if "avg_adr" in daily_data.columns else 100.0

    for rt in request.room_types:
        proportion = rt.capacity / total_capacity
        forecast_demands[rt.name] = (total_demand[:n_days] * proportion).tolist()
        # Базова ціна -- середина діапазону
        base_prices[rt.name] = (rt.price_min + rt.price_max) / 2

        room_configs.append(RoomTypeConfig(
            name=rt.name,
            capacity=rt.capacity,
            price_min=rt.price_min,
            price_max=rt.price_max,
            base_demand=float(np.mean(total_demand[:n_days]) * proportion),
            elasticity=rt.elasticity,
        ))

    # Оптимізація
    result = optimize_pricing(
        room_configs=room_configs,
        forecast_demands=forecast_demands,
        base_prices=base_prices,
        n_days=n_days,
    )

    # Генерація дат
    dates = [
        (request.start_date + timedelta(days=i)).isoformat()
        for i in range(n_days)
    ]

    return PricingResponse(
        success=result["success"],
        optimal_prices={
            k: [round(v, 2) for v in vals]
            for k, vals in result["optimal_prices"].items()
        },
        expected_demand={
            k: [round(v, 1) for v in vals]
            for k, vals in result["expected_demand"].items()
        },
        expected_revenue=round(result["expected_revenue"], 2),
        baseline_revenue=round(result["baseline_revenue"], 2),
        revenue_improvement_pct=round(result["revenue_improvement_pct"], 2),
        dates=dates,
    )
