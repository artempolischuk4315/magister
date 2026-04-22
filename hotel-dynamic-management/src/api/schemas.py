"""Pydantic моделі для валідації запитів та відповідей API."""
from pydantic import BaseModel, Field
from datetime import date


class DemandPredictionRequest(BaseModel):
    """Запит на прогноз попиту."""

    hotel_type: str = Field(
        default="all",
        description="Тип готелю: 'City Hotel', 'Resort Hotel' або 'all'",
    )
    start_date: date = Field(..., description="Дата початку прогнозу")
    horizon: int = Field(
        default=7, ge=1, le=30, description="Горизонт прогнозу (днів)"
    )


class DemandPredictionResponse(BaseModel):
    """Відповідь з прогнозом попиту."""

    dates: list[str]
    predicted_demand: list[float]
    confidence_lower: list[float]
    confidence_upper: list[float]
    model_version: str
    mape: float
    # Ensemble-specific (backward-compatible)
    tier_used: int | None = None
    model_type: str | None = None
    model_weights: dict | None = None
    per_model_predictions: dict | None = None


class RoomTypeInput(BaseModel):
    """Параметри одного типу номера для оптимізації цін."""

    name: str = Field(..., description="Назва типу номера (A, B, C...)")
    capacity: int = Field(..., ge=1, description="Кількість номерів")
    price_min: float = Field(..., ge=0, description="Мінімальна ціна")
    price_max: float = Field(..., gt=0, description="Максимальна ціна")
    elasticity: float = Field(
        default=-1.5, le=-0.1, ge=-5.0, description="Цінова еластичність"
    )


class PricingRequest(BaseModel):
    """Запит на оптимізацію цін."""

    hotel_type: str = Field(default="all", description="Тип готелю")
    room_types: list[RoomTypeInput] = Field(
        ..., description="Конфігурація типів номерів"
    )
    start_date: date = Field(..., description="Дата початку")
    n_days: int = Field(default=7, ge=1, le=30, description="Горизонт (днів)")


class PricingResponse(BaseModel):
    """Відповідь з оптимальними цінами."""

    success: bool
    optimal_prices: dict[str, list[float]]
    expected_demand: dict[str, list[float]]
    expected_revenue: float
    baseline_revenue: float
    revenue_improvement_pct: float
    dates: list[str]


class HealthResponse(BaseModel):
    """Стан API."""

    status: str
    model_loaded: bool
    model_version: str | None
    uptime_seconds: float
    # Ensemble info
    ensemble_loaded: bool = False
    ensemble_models: int | None = None
    otb_available: bool = False
    tier1_mape: float | None = None
    tier2_mape: float | None = None
