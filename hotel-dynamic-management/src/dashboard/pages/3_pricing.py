"""
Сторінка 3: Оптимізація цін (Open Pricing Strategy).

Standalone режим: працює без API сервера.
Використовує optimize_pricing() напряму + локальні дані для прогнозу попиту.
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Pricing Optimization", page_icon="\U0001f4b0", layout="wide")
st.title("Оптимізація цін (Open Pricing)")

st.markdown("""
**Open Pricing** -- стратегія, де ціна кожного типу номера на кожен день
встановлюється незалежно для максимізації загального доходу.
""")

# --- Додаємо src до path ---
ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from optimization.pricing import optimize_pricing, RoomTypeConfig

# --- Завантаження historical data (для прогнозу попиту) ---
DATA_DIR = ROOT / "data" / "processed"


@st.cache_data
def load_daily():
    path = DATA_DIR / "time_series_daily.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


daily = load_daily()

# --- Параметри ---
st.subheader("Параметри оптимізації")

col_p1, col_p2 = st.columns(2)
with col_p1:
    n_days = st.slider("Кількість днів", 1, 30, 7)
with col_p2:
    global_elasticity = st.slider(
        "Цінова еластичність (для всіх типів)",
        min_value=-3.0, max_value=-0.5, value=-1.5, step=0.1,
        help="Від'ємне число. -1.5 = якщо ціна зросте на 10%, попит впаде на 15%",
    )

# --- Конфігурація типів номерів ---
st.subheader("Типи номерів")

ROOM_DEFAULTS = [
    {"name": "Standard", "capacity": 120, "price_min": 50, "price_max": 160},
    {"name": "Deluxe", "capacity": 30, "price_min": 70, "price_max": 200},
    {"name": "Superior", "capacity": 15, "price_min": 75, "price_max": 210},
    {"name": "Family", "capacity": 8, "price_min": 100, "price_max": 280},
    {"name": "Suite", "capacity": 5, "price_min": 110, "price_max": 300},
    {"name": "Presidential", "capacity": 3, "price_min": 120, "price_max": 350},
]

n_room_types = st.number_input("Кількість типів номерів", 1, 6, 6)

room_configs_input = []
cols = st.columns(min(n_room_types, 3))
for i in range(n_room_types):
    with cols[i % len(cols)]:
        d = ROOM_DEFAULTS[i] if i < len(ROOM_DEFAULTS) else ROOM_DEFAULTS[0]
        name = d["name"]
        st.markdown(f"**{name}**")
        capacity = st.number_input("Кількість номерів", 1, 200, d["capacity"], key=f"cap_{i}")
        price_min = st.number_input("Мін. ціна ($)", 20, 500, d["price_min"], key=f"pmin_{i}")
        price_max = st.number_input("Макс. ціна ($)", 50, 2000, d["price_max"], key=f"pmax_{i}")
        room_configs_input.append({
            "name": name,
            "capacity": capacity,
            "price_min": float(price_min),
            "price_max": float(price_max),
            "elasticity": global_elasticity,
        })

# --- Оптимізація ---
st.markdown("---")

if st.button("Оптимізувати ціни", type="primary"):
    # Прогноз попиту: rolling 7-day average з historical data
    if daily is not None and len(daily) > 7:
        avg_demand = float(daily["demand"].iloc[-7:].mean())
        avg_adr = float(daily["avg_adr"].iloc[-7:].mean())
    else:
        avg_demand = 100.0
        avg_adr = 100.0

    # Seasonal pattern з останнього тижня
    if daily is not None and len(daily) >= 7:
        last_week = daily["demand"].iloc[-7:].values.astype(float)
        pattern = last_week / last_week.mean() if last_week.mean() > 0 else np.ones(7)
    else:
        pattern = np.ones(7)

    total_demand = np.array([
        avg_demand * pattern[i % 7] for i in range(n_days)
    ])

    # Розподіл попиту по типах
    total_capacity = sum(rc["capacity"] for rc in room_configs_input)
    forecast_demands = {}
    base_prices = {}
    room_configs = []

    for rc in room_configs_input:
        proportion = rc["capacity"] / total_capacity
        forecast_demands[rc["name"]] = (total_demand * proportion).tolist()
        base_prices[rc["name"]] = (rc["price_min"] + rc["price_max"]) / 2

        room_configs.append(RoomTypeConfig(
            name=rc["name"],
            capacity=rc["capacity"],
            price_min=rc["price_min"],
            price_max=rc["price_max"],
            base_demand=float(avg_demand * proportion),
            elasticity=rc["elasticity"],
        ))

    with st.spinner("Оптимізація (SLSQP)..."):
        result = optimize_pricing(
            room_configs=room_configs,
            forecast_demands=forecast_demands,
            base_prices=base_prices,
            n_days=n_days,
        )

    if result["success"]:
        # Метрики
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric(
            "Очікуваний дохід",
            f"${result['expected_revenue']:,.0f}",
        )
        col_r2.metric(
            "Базовий дохід",
            f"${result['baseline_revenue']:,.0f}",
        )
        improvement = result["revenue_improvement_pct"]
        col_r3.metric(
            "Покращення",
            f"{improvement:+.1f}%",
            delta=f"{improvement:+.1f}%",
        )

        # Генерація дат
        start_date = date.today()
        dates = [(start_date + timedelta(days=i)).isoformat() for i in range(n_days)]

        # Графік цін
        st.subheader("Оптимальні ціни за днями")
        fig = go.Figure()
        colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"]

        for idx, (room_name, prices) in enumerate(result["optimal_prices"].items()):
            color = colors[idx % len(colors)]
            base_p = base_prices[room_name]
            fig.add_trace(go.Scatter(
                x=dates, y=[base_p] * len(dates),
                mode="lines",
                name=f"{room_name} (базова ${base_p:.0f})",
                line=dict(color=color, dash="dash", width=1),
            ))
            fig.add_trace(go.Scatter(
                x=dates, y=prices,
                mode="lines+markers",
                name=f"{room_name} (оптимальна)",
                line=dict(color=color, width=2),
            ))

        fig.update_layout(
            title="Базові vs Оптимальні ціни",
            xaxis_title="Дата",
            yaxis_title="Ціна ($)",
            hovermode="x unified",
            height=450,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Таблиця попиту
        st.subheader("Очікуваний попит при оптимальних цінах")
        demand_data = {"Дата": dates}
        for room_name, demands in result["expected_demand"].items():
            demand_data[room_name] = [f"{d:.1f}" for d in demands]
        st.dataframe(pd.DataFrame(demand_data), use_container_width=True, hide_index=True)

        # Revenue breakdown
        st.subheader("Порівняння доходу")
        fig_rev = go.Figure()
        fig_rev.add_trace(go.Bar(
            x=["Базовий дохід", "Оптимізований дохід"],
            y=[result["baseline_revenue"], result["expected_revenue"]],
            marker_color=["#FFA15A", "#00CC96"],
            text=[f"${result['baseline_revenue']:,.0f}", f"${result['expected_revenue']:,.0f}"],
            textposition="auto",
        ))
        fig_rev.update_layout(
            yaxis_title="Дохід ($)",
            height=350,
            showlegend=False,
        )
        st.plotly_chart(fig_rev, use_container_width=True)

    else:
        st.error(f"Оптимізація не зійшлась: {result.get('message', 'невідома помилка')}")

    # Формула
    with st.expander("Математична модель"):
        st.latex(r"R = \sum_{s} \sum_{t} P_{st} \cdot D_{st}(P_{st})")
        st.latex(r"D(P) = D_{base} \cdot \left(\frac{P}{P_{base}}\right)^{\varepsilon}")
        st.markdown("""
        де:
        - $R$ — загальний дохід
        - $P_{st}$ — ціна номера типу $s$ в день $t$
        - $D_{st}$ — попит як функція ціни
        - $\\varepsilon$ — цінова еластичність
        - Обмеження: $\\sum_t D_{st} \\leq C_s$ (ємність) та $P_{min} \\leq P \\leq P_{max}$
        - Метод: SLSQP (Sequential Least Squares Programming)
        """)
