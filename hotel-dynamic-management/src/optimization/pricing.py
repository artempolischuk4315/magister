"""
Модуль динамічного ціноутворення (Open Pricing Strategy).

Математична модель з тези:
    max R = Σ_s Σ_t (P_st × D_st(P_st))

    Обмеження:
    - Σ_t D_st ≤ C_s        (ємність: попит не перевищує кількість номерів)
    - P_min_s ≤ P_st ≤ P_max_s  (ціна в допустимих межах)

    де:
    - s -- тип номера (Standard, Deluxe, Suite, тощо)
    - t -- день (1..7)
    - P_st -- ціна номера типу s в день t
    - D_st(P_st) -- попит як функція ціни
    - C_s -- ємність (кількість номерів типу s)

Простими словами:
    Ми шукаємо такі ціни для кожного типу номера на кожен день,
    щоб загальний дохід був максимальним, але при цьому:
    - Попит не перевищує кількість наявних номерів
    - Ціни залишаються в розумних межах

Метод оптимізації: scipy.optimize.minimize з методом SLSQP
(Sequential Least Squares Programming) -- працює з нелінійними обмеженнями.
"""
import numpy as np
from scipy.optimize import minimize, OptimizeResult
from dataclasses import dataclass


@dataclass
class RoomTypeConfig:
    """Конфігурація одного типу номера."""

    name: str            # Наприклад: "A", "B", "C"
    capacity: int        # Загальна кількість номерів цього типу
    price_min: float     # Мінімальна допустима ціна
    price_max: float     # Максимальна допустима ціна
    base_demand: float   # Базовий попит (від LSTM прогнозу)
    elasticity: float    # Цінова еластичність (типово -1.5 для готелів)


def demand_function(
    price: float,
    base_demand: float,
    base_price: float,
    elasticity: float,
) -> float:
    """
    Модель попиту як функція ціни (степенева / isoelastic).

    D(P) = D_base × (P / P_base) ^ elasticity

    Простими словами:
    - Якщо ціна зростає, попит падає (elasticity < 0)
    - elasticity = -1.5 означає: якщо ціна зросте на 10%,
      попит впаде приблизно на 15%

    Типові значення elasticity для готелів:
    - Luxury: -0.5 (попит слабо реагує на ціну)
    - Середній клас: -1.5
    - Бюджетний: -2.5 (попит сильно реагує на ціну)
    """
    if price <= 0 or base_price <= 0:
        return 0.0
    return max(0.0, base_demand * (price / base_price) ** elasticity)


def optimize_pricing(
    room_configs: list[RoomTypeConfig],
    forecast_demands: dict[str, np.ndarray],
    base_prices: dict[str, float],
    n_days: int = 7,
) -> dict:
    """
    Оптимізація цін для всіх типів номерів на n_days днів.

    Параметри:
        room_configs: конфігурація кожного типу номера
        forecast_demands: прогнозований попит від LSTM
            {room_type_name: [demand_day1, ..., demand_dayN]}
        base_prices: базові ціни (історичний середній ADR)
            {room_type_name: avg_price}
        n_days: горизонт оптимізації (днів)

    Повертає dict:
        success: чи зійшлась оптимізація
        optimal_prices: {room_type: [price_day1, ..., price_dayN]}
        expected_demand: {room_type: [demand_day1, ..., demand_dayN]}
        expected_revenue: очікуваний дохід при оптимальних цінах
        baseline_revenue: дохід при базових (поточних) цінах
        revenue_improvement_pct: покращення доходу (%)
    """
    n_room_types = len(room_configs)
    n_vars = n_room_types * n_days

    # --- Цільова функція: мінімізуємо -Revenue ---
    def objective(prices_flat: np.ndarray) -> float:
        prices = prices_flat.reshape(n_room_types, n_days)
        total_revenue = 0.0

        for i, config in enumerate(room_configs):
            for t in range(n_days):
                base_d = forecast_demands[config.name][t]
                base_p = base_prices[config.name]
                d = demand_function(prices[i, t], base_d, base_p, config.elasticity)
                total_revenue += prices[i, t] * d

        return -total_revenue  # Мінус, бо scipy мінімізує

    # --- Обмеження ємності ---
    constraints = []
    for i, config in enumerate(room_configs):
        def capacity_constraint(prices_flat, idx=i, cfg=config):
            prices = prices_flat.reshape(n_room_types, n_days)
            total_demand = 0.0
            for t in range(n_days):
                base_d = forecast_demands[cfg.name][t]
                base_p = base_prices[cfg.name]
                d = demand_function(prices[idx, t], base_d, base_p, cfg.elasticity)
                total_demand += d
            return cfg.capacity * n_days - total_demand  # >= 0

        constraints.append({"type": "ineq", "fun": capacity_constraint})

    # --- Bounds: мінімальна та максимальна ціна ---
    bounds = []
    for config in room_configs:
        for _ in range(n_days):
            bounds.append((config.price_min, config.price_max))

    # --- Початкове наближення: базові ціни ---
    x0 = np.array([
        base_prices[config.name]
        for config in room_configs
        for _ in range(n_days)
    ])

    # --- Оптимізація SLSQP ---
    result: OptimizeResult = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-8},
    )

    # --- Формування результату ---
    optimal_prices = result.x.reshape(n_room_types, n_days)

    output = {
        "success": bool(result.success),
        "message": str(result.message),
        "optimal_prices": {},
        "expected_demand": {},
        "expected_revenue": -result.fun,
        "baseline_revenue": 0.0,
    }

    for i, config in enumerate(room_configs):
        output["optimal_prices"][config.name] = optimal_prices[i].tolist()

        # Попит при оптимальних цінах
        demands = []
        for t in range(n_days):
            d = demand_function(
                optimal_prices[i, t],
                forecast_demands[config.name][t],
                base_prices[config.name],
                config.elasticity,
            )
            demands.append(d)
        output["expected_demand"][config.name] = demands

        # Baseline revenue (при поточних/базових цінах)
        for t in range(n_days):
            output["baseline_revenue"] += (
                base_prices[config.name] * forecast_demands[config.name][t]
            )

    # Відсоток покращення
    if output["baseline_revenue"] > 0:
        output["revenue_improvement_pct"] = (
            (output["expected_revenue"] - output["baseline_revenue"])
            / output["baseline_revenue"]
            * 100
        )
    else:
        output["revenue_improvement_pct"] = 0.0

    return output
