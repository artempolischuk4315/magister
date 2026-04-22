"""Тести для модулю оптимізації цін."""
import numpy as np
import pytest

from src.optimization.pricing import (
    RoomTypeConfig,
    demand_function,
    optimize_pricing,
)


def test_demand_function_base_case():
    """При базовій ціні попит = базовий попит."""
    result = demand_function(
        price=100.0, base_demand=50.0, base_price=100.0, elasticity=-1.5
    )
    assert abs(result - 50.0) < 0.01


def test_demand_function_higher_price_lower_demand():
    """Підвищення ціни повинно зменшити попит."""
    base = demand_function(100.0, 50.0, 100.0, -1.5)
    higher = demand_function(150.0, 50.0, 100.0, -1.5)
    assert higher < base


def test_demand_function_lower_price_higher_demand():
    """Зменшення ціни повинно збільшити попит."""
    base = demand_function(100.0, 50.0, 100.0, -1.5)
    lower = demand_function(70.0, 50.0, 100.0, -1.5)
    assert lower > base


def test_demand_function_zero_price():
    """Нульова ціна повинна повернути 0."""
    result = demand_function(0.0, 50.0, 100.0, -1.5)
    assert result == 0.0


def test_optimize_pricing_basic():
    """Базовий тест оптимізації: результат має бути успішним."""
    configs = [
        RoomTypeConfig(
            name="Standard",
            capacity=50,
            price_min=50.0,
            price_max=200.0,
            base_demand=30.0,
            elasticity=-1.5,
        ),
    ]
    forecast_demands = {"Standard": np.array([30, 35, 25, 40, 30, 28, 32])}
    base_prices = {"Standard": 100.0}

    result = optimize_pricing(configs, forecast_demands, base_prices, n_days=7)

    assert result["success"]
    assert result["expected_revenue"] > 0
    assert "Standard" in result["optimal_prices"]
    assert len(result["optimal_prices"]["Standard"]) == 7


def test_optimize_pricing_revenue_improvement():
    """Оптимізовані ціни повинні давати не менший дохід ніж базові."""
    configs = [
        RoomTypeConfig(
            name="A", capacity=100, price_min=50.0, price_max=300.0,
            base_demand=50.0, elasticity=-1.5,
        ),
    ]
    forecast_demands = {"A": np.array([50, 55, 45, 60, 50, 48, 52])}
    base_prices = {"A": 120.0}

    result = optimize_pricing(configs, forecast_demands, base_prices, n_days=7)

    assert result["success"]
    # Оптимізований дохід >= базового (з невеликим допуском)
    assert result["expected_revenue"] >= result["baseline_revenue"] * 0.95
