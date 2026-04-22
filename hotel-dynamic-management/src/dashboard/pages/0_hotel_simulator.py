"""
Симулятор Revenue Manager — інтерактивна демонстрація системи.

Працює з pre-computed даними з data/simulation/simulation_data.json.
Запуск: streamlit run src/dashboard/app.py → перша сторінка в sidebar.

Секції:
1. KPI поточного дня (st.metric з дельтами)
2. Прогноз попиту (30д історія + 7д forecast + факт)
3. Рекомендовані ціни по типах номерів
4. Backtesting (MAPE timeline + кумулятивний дохід)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Симулятор Revenue Manager",
    page_icon="\U0001f3e8",
    layout="wide",
)

# --- Paths ---
DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "simulation"
SIM_PATH = DATA_DIR / "simulation_data.json"

# --- Локалізація ---
SEASON_NAMES = {"summer": "Літо", "autumn": "Осінь", "winter": "Зима", "spring": "Весна"}
DOW_NAMES = ["Понеділок", "Вівторок", "Середа", "Четвер", "П'ятниця", "Субота", "Неділя"]
MONTH_NAMES_UA = [
    "", "січня", "лютого", "березня", "квітня", "травня", "червня",
    "липня", "серпня", "вересня", "жовтня", "листопада", "грудня",
]


def format_date_ua(date_str: str, dow: int, season: str) -> str:
    """Форматує дату українською: '3 серпня 2016 (Середа, Літо)'."""
    d = pd.Timestamp(date_str)
    return f"{d.day} {MONTH_NAMES_UA[d.month]} {d.year} ({DOW_NAMES[dow]}, {SEASON_NAMES.get(season, season)})"


# --- Завантаження даних ---
@st.cache_data
def load_simulation_data() -> dict | None:
    if not SIM_PATH.exists():
        return None
    with open(SIM_PATH) as f:
        return json.load(f)


sim_data = load_simulation_data()

if sim_data is None:
    st.error("Дані симуляції не знайдено. Спочатку запустіть: `make simulate`")
    st.code("python scripts/run_simulation.py", language="bash")
    st.stop()

entries = sim_data["entries"]
metadata = sim_data["metadata"]
cumulative = sim_data["cumulative"]
n_dates = len(entries)


# ========================================
# SIDEBAR
# ========================================
st.sidebar.title("Симулятор Revenue Manager")
st.sidebar.caption(f"Готель Лісабон Сіті ({metadata['total_rooms']} номерів)")

# Quick Jump buttons
st.sidebar.markdown("**Швидкий перехід:**")
qj_cols = st.sidebar.columns(2)

# Знаходимо індекси для сценаріїв
quick_jumps = {
    "Літній пік": None,
    "Зимовий спад": None,
    "Весна": None,
    "Макс. попит": None,
}

max_demand_idx = 0
max_demand_val = 0
for i, e in enumerate(entries):
    d = e["kpis"]["demand_today"]
    season = e["season"]
    if season == "summer" and quick_jumps["Літній пік"] is None:
        quick_jumps["Літній пік"] = i
    if season == "winter" and quick_jumps["Зимовий спад"] is None:
        quick_jumps["Зимовий спад"] = i
    if season == "spring" and quick_jumps["Весна"] is None:
        quick_jumps["Весна"] = i
    if d > max_demand_val:
        max_demand_val = d
        max_demand_idx = i
quick_jumps["Макс. попит"] = max_demand_idx

def _jump_to(idx: int):
    """Callback для Quick Jump — виконується ДО рерану скрипта."""
    st.session_state["date_slider"] = idx

with qj_cols[0]:
    st.button("Літній пік", use_container_width=True,
              on_click=_jump_to, args=(quick_jumps["Літній пік"] or 0,))
    st.button("Весна", use_container_width=True,
              on_click=_jump_to, args=(quick_jumps["Весна"] or 0,))

with qj_cols[1]:
    st.button("Зимовий спад", use_container_width=True,
              on_click=_jump_to, args=(quick_jumps["Зимовий спад"] or 0,))
    st.button("Макс. попит", use_container_width=True,
              on_click=_jump_to, args=(quick_jumps["Макс. попит"] or 0,))

st.sidebar.markdown("---")

# Date slider
current_idx = st.sidebar.slider(
    "Оберіть дату",
    min_value=0,
    max_value=n_dates - 1,
    key="date_slider",
    format=f"Тиждень %d / {n_dates}",
)

entry = entries[current_idx]
date_label = format_date_ua(entry["current_date"], entry["day_of_week"], entry["season"])
st.sidebar.markdown(f"### {date_label}")

st.sidebar.markdown("---")
show_actuals = st.sidebar.toggle("Показати факт", value=False)

# Model info
st.sidebar.markdown("---")
st.sidebar.markdown("**Модель:**")
mi = metadata["model_info"]
st.sidebar.caption(mi["name"])
if mi.get("tier1_mape"):
    st.sidebar.caption(f"Tier 1: {mi['tier1_mape']}% | Tier 2: {mi['tier2_mape']}% MAPE")


# ========================================
# MAIN CONTENT
# ========================================
st.title("Симулятор Revenue Manager")
st.markdown(f"**{date_label}**")

# ========================================
# СЕКЦІЯ 1: KPI
# ========================================
st.markdown("### Поточний стан")

kpis = entry["kpis"]
kpi_row1 = st.columns(4)

with kpi_row1[0]:
    st.metric(
        "Завантаженість",
        f"{kpis['occupancy_rate']:.1f}%",
        delta=f"{kpis['occupancy_delta']:+.1f}%" if kpis["occupancy_delta"] != 0 else None,
    )
with kpi_row1[1]:
    st.metric(
        "ADR",
        f"${kpis['adr']:.0f}",
        delta=f"${kpis['adr_delta']:+.0f}" if kpis["adr_delta"] != 0 else None,
    )
with kpi_row1[2]:
    st.metric(
        "RevPAR",
        f"${kpis['revpar']:.1f}",
        delta=f"${kpis['revpar_delta']:+.1f}" if kpis["revpar_delta"] != 0 else None,
    )
with kpi_row1[3]:
    st.metric("Revenue MTD", f"${kpis['revenue_mtd']:,.0f}")

kpi_row2 = st.columns(4)
with kpi_row2[0]:
    st.metric("Попит сьогодні", f"{kpis['demand_today']}")
with kpi_row2[1]:
    st.metric("Попит 7д (avg)", f"{kpis['demand_7d_avg']:.0f}")
with kpi_row2[2]:
    st.metric("Скасування 7д", f"{kpis['cancel_rate_7d']:.0%}")
with kpi_row2[3]:
    otb = entry.get("otb")
    if otb:
        st.metric("OTB 7д", f"{otb['sum_7d']}", delta=f"+{otb['pickup']}" if otb["pickup"] > 0 else str(otb["pickup"]))
    else:
        st.metric("OTB 7д", "N/A")

st.markdown("---")


# ========================================
# СЕКЦІЯ 2: ПРОГНОЗ ПОПИТУ
# ========================================
st.markdown("### Прогноз попиту (7 днів)")

forecast = entry["forecast"]
history = entry["history_30d"]

# Графік: 30д історія + 7д forecast
fig_forecast = go.Figure()

# Історія (30 днів)
fig_forecast.add_trace(go.Scatter(
    x=history["dates"],
    y=history["demand"],
    mode="lines",
    name="Історія",
    line=dict(color="#636EFA", width=2),
))

# Прогноз
fig_forecast.add_trace(go.Scatter(
    x=entry["forecast_dates"],
    y=forecast["predicted"],
    mode="lines+markers",
    name="Прогноз",
    line=dict(color="#FFA15A", width=2, dash="dash"),
    marker=dict(size=8),
))

# Факт (toggle)
if show_actuals:
    actual_vals = [a for a in forecast["actual"] if a is not None]
    actual_dates = entry["forecast_dates"][: len(actual_vals)]
    fig_forecast.add_trace(go.Scatter(
        x=actual_dates,
        y=actual_vals,
        mode="markers",
        name="Факт",
        marker=dict(color="#00CC96", size=10, symbol="diamond"),
    ))

    # Confidence fill between predicted and actual
    mape = forecast.get("fold_mape")
    if mape is not None:
        fig_forecast.add_annotation(
            text=f"MAPE = {mape:.1f}%",
            xref="paper", yref="paper",
            x=0.98, y=0.95,
            showarrow=False,
            font=dict(size=14, color="#00CC96"),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#00CC96",
            borderwidth=1,
        )

# З'єднуючий штрих від останньої точки історії до першого прогнозу
fig_forecast.add_trace(go.Scatter(
    x=[history["dates"][-1], entry["forecast_dates"][0]],
    y=[history["demand"][-1], forecast["predicted"][0]],
    mode="lines",
    line=dict(color="#FFA15A", width=1, dash="dot"),
    showlegend=False,
))

fig_forecast.update_layout(
    title="Попит: історія 30д + прогноз 7д",
    xaxis_title="Дата",
    yaxis_title="Попит (бронювань/день)",
    hovermode="x unified",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_forecast, use_container_width=True)

# OTB bar chart + actual
otb_data = entry.get("otb")
if otb_data:
    col_otb, col_detail = st.columns([1, 1])

    with col_otb:
        otb_days = [f"d+{i}" for i in range(1, 8)]
        otb_vals = [otb_data[f"d{i}"] for i in range(1, 8)]

        fig_otb = go.Figure()
        fig_otb.add_trace(go.Bar(
            x=otb_days,
            y=otb_vals,
            name="OTB (бронювання)",
            marker_color="#AB63FA",
        ))

        if show_actuals:
            actual_vals_otb = [a for a in forecast["actual"] if a is not None]
            fig_otb.add_trace(go.Scatter(
                x=otb_days[: len(actual_vals_otb)],
                y=actual_vals_otb,
                mode="markers+lines",
                name="Факт (заїзди)",
                marker=dict(color="#00CC96", size=10),
                line=dict(color="#00CC96", width=2),
            ))

        fig_otb.update_layout(
            title="On-the-Books vs Факт",
            xaxis_title="Горизонт",
            yaxis_title="Кількість",
            height=350,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_otb, use_container_width=True)

    with col_detail:
        # Per-model predictions
        per_model = forecast.get("per_model", {})
        if per_model and len(per_model) > 1:
            fig_models = go.Figure()
            colors = ["#EF553B", "#636EFA", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"]
            for i, (name, preds) in enumerate(per_model.items()):
                fig_models.add_trace(go.Scatter(
                    x=entry["forecast_dates"][: len(preds)],
                    y=preds,
                    mode="lines",
                    name=name,
                    line=dict(color=colors[i % len(colors)], width=1),
                    opacity=0.7,
                ))
            if show_actuals:
                actual_v = [a for a in forecast["actual"] if a is not None]
                fig_models.add_trace(go.Scatter(
                    x=entry["forecast_dates"][: len(actual_v)],
                    y=actual_v,
                    mode="markers",
                    name="Факт",
                    marker=dict(color="black", size=8, symbol="diamond"),
                ))
            fig_models.update_layout(
                title="Прогнози окремих моделей",
                xaxis_title="Дата",
                yaxis_title="Попит",
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_models, use_container_width=True)
        else:
            st.info("Деталі по моделях недоступні (fallback режим)")

# Expander: day-by-day table
with st.expander("Деталі прогнозу по днях"):
    table_data = {
        "Дата": entry["forecast_dates"],
        "Прогноз": forecast["predicted"],
    }
    if show_actuals:
        table_data["Факт"] = forecast["actual"]
        table_data["Помилка %"] = [
            f"{abs(p - a) / a * 100:.1f}%" if a and a > 0 else "—"
            for p, a in zip(forecast["predicted"], forecast["actual"])
        ]
    if otb_data:
        table_data["OTB"] = [otb_data[f"d{i}"] for i in range(1, 8)]

    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

st.markdown("---")


# ========================================
# СЕКЦІЯ 3: РЕКОМЕНДОВАНІ ЦІНИ
# ========================================
st.markdown("### Рекомендовані ціни")

pricing = entry["pricing"]
rooms = pricing.get("rooms", {})

if rooms:
    # Pricing table
    pricing_rows = []
    for rt_name, rt_data in rooms.items():
        base_p = rt_data["base_price"]
        opt_prices = rt_data.get("optimal", [])
        exp_demands = rt_data.get("exp_demand", [])
        avg_opt = np.mean(opt_prices) if opt_prices else base_p
        avg_demand = np.mean(exp_demands) if exp_demands else 0
        change_pct = ((avg_opt - base_p) / base_p * 100) if base_p > 0 else 0

        pricing_rows.append({
            "Тип номера": rt_name,
            "Базова ціна": f"${base_p:.0f}",
            "Рекомендована (avg)": f"${avg_opt:.0f}",
            "Зміна": f"{change_pct:+.1f}%",
            "Очікуваний попит/день": f"{avg_demand:.1f}",
        })

    st.dataframe(pd.DataFrame(pricing_rows), use_container_width=True, hide_index=True)

    # Revenue comparison
    rev_cols = st.columns(3)
    with rev_cols[0]:
        st.metric("Фактичний дохід (7д)", f"${pricing['total_actual_revenue']:,.0f}")
    with rev_cols[1]:
        st.metric("Оптимізований дохід", f"${pricing['total_optimized_revenue']:,.0f}")
    with rev_cols[2]:
        lift = pricing.get("lift_pct", 0)
        color = "normal" if lift >= 0 else "inverse"
        st.metric(
            "Потенціал оптимізації",
            f"{lift:+.1f}%",
            delta=f"${pricing['total_optimized_revenue'] - pricing['total_baseline_revenue']:+,.0f} vs baseline",
            delta_color=color,
        )

    # Revenue bar chart
    fig_rev = go.Figure()
    labels = ["Факт", "Baseline (поточні ціни)", "Оптимізовані ціни"]
    values = [
        pricing["total_actual_revenue"],
        pricing["total_baseline_revenue"],
        pricing["total_optimized_revenue"],
    ]
    colors_rev = ["#636EFA", "#FFA15A", "#00CC96"]

    fig_rev.add_trace(go.Bar(
        x=labels,
        y=values,
        marker_color=colors_rev,
        text=[f"${v:,.0f}" for v in values],
        textposition="auto",
    ))
    fig_rev.update_layout(
        title="Порівняння доходу (7 днів)",
        yaxis_title="Дохід ($)",
        height=350,
        showlegend=False,
    )
    st.plotly_chart(fig_rev, use_container_width=True)

    # Pricing heatmap по днях
    with st.expander("Ціни по днях та типах номерів"):
        price_matrix = {}
        for rt_name, rt_data in rooms.items():
            opt_prices = rt_data.get("optimal", [])
            if opt_prices:
                for i, p in enumerate(opt_prices):
                    day_key = entry["forecast_dates"][i] if i < len(entry["forecast_dates"]) else f"День {i+1}"
                    if day_key not in price_matrix:
                        price_matrix[day_key] = {}
                    price_matrix[day_key][rt_name] = f"${p:.0f}"
        if price_matrix:
            st.dataframe(pd.DataFrame(price_matrix).T, use_container_width=True)
else:
    st.info("Дані ціноутворення недоступні для цієї дати.")

st.markdown("---")


# ========================================
# СЕКЦІЯ 4: BACKTESTING
# ========================================
st.markdown("### Backtesting")

# MAPE bar chart across all folds
mapes = []
dates_list = []
for e in entries:
    m = e["forecast"]["fold_mape"]
    mapes.append(m if m is not None else 0)
    dates_list.append(e["current_date"])

colors_mape = []
for i in range(len(mapes)):
    if i == current_idx:
        colors_mape.append("#EF553B")  # Поточна дата — червоний
    else:
        s = entries[i]["season"]
        c_map = {"summer": "#FFA15A", "autumn": "#AB63FA", "winter": "#636EFA", "spring": "#00CC96"}
        colors_mape.append(c_map.get(s, "#636EFA"))

fig_mape = go.Figure()
fig_mape.add_trace(go.Bar(
    x=dates_list,
    y=mapes,
    marker_color=colors_mape,
    hovertemplate="%{x}<br>MAPE: %{y:.1f}%<extra></extra>",
))

# Лінія середнього MAPE
avg_mape = cumulative["avg_mape"]
fig_mape.add_hline(
    y=avg_mape,
    line_dash="dash",
    line_color="red",
    annotation_text=f"Avg MAPE = {avg_mape:.1f}%",
    annotation_position="top right",
)

fig_mape.update_layout(
    title=f"MAPE по тижнях ({n_dates} фолдів, поточний — червоний)",
    xaxis_title="Дата",
    yaxis_title="MAPE (%)",
    height=350,
)
st.plotly_chart(fig_mape, use_container_width=True)

# Кумулятивний дохід
cum_actual = []
cum_optimized = []
running_actual = 0
running_optimized = 0
cum_dates = []

for i, e in enumerate(entries):
    running_actual += e["pricing"]["total_actual_revenue"]
    running_optimized += e["pricing"]["total_optimized_revenue"]
    cum_actual.append(running_actual)
    cum_optimized.append(running_optimized)
    cum_dates.append(e["current_date"])

fig_cum = go.Figure()
fig_cum.add_trace(go.Scatter(
    x=cum_dates,
    y=cum_actual,
    mode="lines",
    name="Фактичний дохід",
    line=dict(color="#636EFA", width=2),
    fill="tozeroy",
    fillcolor="rgba(99,110,250,0.1)",
))
fig_cum.add_trace(go.Scatter(
    x=cum_dates,
    y=cum_optimized,
    mode="lines",
    name="Оптимізований дохід",
    line=dict(color="#00CC96", width=2),
    fill="tozeroy",
    fillcolor="rgba(0,204,150,0.1)",
))

# Позначка поточної дати (annotation окремо — plotly не підтримує annotation на string-осі)
if current_idx < len(cum_dates):
    fig_cum.add_vline(
        x=cum_dates[current_idx],
        line_dash="dot",
        line_color="red",
    )
    fig_cum.add_annotation(
        x=cum_dates[current_idx],
        y=cum_optimized[current_idx] if current_idx < len(cum_optimized) else 0,
        text="Поточна дата",
        showarrow=True,
        arrowhead=2,
        font=dict(color="red", size=11),
    )

fig_cum.update_layout(
    title="Кумулятивний дохід: факт vs оптимізований",
    xaxis_title="Дата",
    yaxis_title="Кумулятивний дохід ($)",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_cum, use_container_width=True)

# Summary metrics
sum_cols = st.columns(4)
with sum_cols[0]:
    st.metric("Avg MAPE", f"{cumulative['avg_mape']:.1f}%")
with sum_cols[1]:
    st.metric("Revenue Lift", f"{cumulative['overall_lift_pct']:+.1f}%")
with sum_cols[2]:
    st.metric("Факт дохід", f"${cumulative['total_actual_revenue']:,.0f}")
with sum_cols[3]:
    st.metric("Оптим. дохід", f"${cumulative['total_optimized_revenue']:,.0f}")

# MAPE by season
with st.expander("MAPE по сезонах"):
    season_data = []
    for s, m in cumulative.get("mape_by_season", {}).items():
        season_data.append({"Сезон": SEASON_NAMES.get(s, s), "MAPE %": m})
    if season_data:
        st.dataframe(pd.DataFrame(season_data), use_container_width=True, hide_index=True)
