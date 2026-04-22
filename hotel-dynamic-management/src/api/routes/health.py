"""Health check endpoint."""
import time

from fastapi import APIRouter

from src.api.schemas import HealthResponse

router = APIRouter()
start_time = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Перевірка стану API та завантаженості моделі."""
    from src.api.main import model_artifacts

    ensemble = model_artifacts.get("ensemble")
    metadata = model_artifacts.get("metadata", {})

    has_model = ensemble is not None or model_artifacts.get("lstm_model") is not None

    return HealthResponse(
        status="healthy" if has_model else "degraded",
        model_loaded=has_model,
        model_version=metadata.get("version"),
        uptime_seconds=time.time() - start_time,
        ensemble_loaded=ensemble is not None,
        ensemble_models=metadata.get("model_count") if ensemble else None,
        otb_available=model_artifacts.get("otb_available", False),
        tier1_mape=metadata.get("tier1", {}).get("mape") if ensemble else None,
        tier2_mape=metadata.get("tier2", {}).get("mape") if ensemble else None,
    )
