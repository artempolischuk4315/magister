"""
Сторінка 2: Прогноз попиту.

Standalone режим: працює без API.
Використовує EnsemblePredictor (якщо натренований) або fallback (rolling + seasonal).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Demand Forecast", page_icon="\U0001f4c8", layout="wide")
st.title("Прогноз попиту (MPT6 Ensemble)")

# --- Paths ---
ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

DATA_DIR = ROOT / "data" / "processed"
EXTERNAL_DIR = ROOT / "data" / "external"
ENSEMBLE_DIR = ROOT / "models" / "ensemble"


@st.cache_data
def load_daily():
    path = DATA_DIR / "time_series_daily.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_resource
def load_ensemble():
    meta_path = ENSEMBLE_DIR / "ensemble_metadata.json"
    if not meta_path.exists():
        return None
    try:
        from models.ensemble import EnsemblePredictor
        return EnsemblePredictor.load(ENSEMBLE_DIR)
    except Exception:
        return None


daily = load_daily()
if daily is None:
    st.error("Дані не знайдено. Запустіть pipeline: `make train`")
    st.stop()

ensemble = load_ensemble()

# --- Параметри ---
col1, col2 = st.columns(2)
with col1:
    # Дозволяємо обрати дату з діапазону датасету
    max_date_idx = len(daily) - 8  # мінімум 7 днів після для перевірки
    date_idx = st.slider(
        "Дата початку прогнозу",
        min_value=30,
        max_value=max_date_idx,
        value=max_date_idx,
        format=f"День %d / {len(daily)}",
    )
    current_date = daily.iloc[date_idx]["date"]
    st.caption(f"**{current_date.strftime('%d.%m.%Y')}** ({daily.iloc[date_idx]['demand']:.0f} бронювань)")
with col2:
    horizon = st.slider("Горизонт прогнозу (днів)", 1, 30, 7)
    show_actuals = st.checkbox("Показати факт", value=True)

# --- Прогноз ---
if st.button("Отримати прогноз", type="primary"):
    train_data = daily.iloc[: date_idx + 1].copy()
    demand = daily["demand"].values.astype(float)

    # OTB features
    otb_path = EXTERNAL_DIR / "otb_features.csv"
    otb_available = False
    if otb_path.exists():
        otb = pd.read_csv(otb_path, parse_dates=["date"])
        train_data = train_data.merge(otb, on="date", how="left")
        for col in otb.columns:
            if col != "date" and col in train_data.columns:
                train_data[col] = train_data[col].fillna(0)
        otb_available = "otb_d1" in train_data.columns

    predicted = None
    per_model = {}
    weights = {}
    tier = None
    method = "fallback"

    if ensemble is not None and ensemble.loaded:
        with st.spinner("Прогнозування (MPT6 Ensemble)..."):
            try:
                result = ensemble.predict(train_data, horizon=horizon, otb_available=otb_available)
                predicted = np.array(result["predicted_demand"])
                per_model = {k: v for k, v in result.get("per_model_predictions", {}).items() if v is not None}
                weights = result.get("model_weights", {})
                tier = result.get("tier_used")
                method = "ensemble"
            except Exception as e:
                st.warning(f"Ensemble predict failed: {e}")

    if predicted is None:
        # Fallback: rolling + seasonal
        with st.spinner("Прогнозування (fallback: rolling + seasonal)..."):
            end = date_idx + 1
            rolling_7 = float(np.mean(demand[max(0, end - 7) : end]))
            rolling_14 = float(np.mean(demand[max(0, end - 14) : end]))
            trend = rolling_7 - rolling_14

            last_week = demand[max(0, end - 7) : end]
            if len(last_week) == 7 and last_week.mean() > 0:
                pattern = last_week / last_week.mean()
            else:
                pattern = np.ones(7)

            predicted = np.array([
                max(0, (rolling_7 + trend * (i + 1) / 7) * pattern[i % len(pattern)])
                for i in range(horizon)
            ])
            per_model = {"Fallback (Rolling+Trend)": predicted.tolist()}

    # Actual values
    actual_start = date_idx + 1
    actual_end = min(actual_start + horizon, len(demand))
    actual = demand[actual_start:actual_end]
    forecast_dates = pd.date_range(current_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    # MAPE
    valid = [(p, a) for p, a in zip(predicted, actual) if a > 0]
    mape = np.mean([abs(p - a) / a * 100 for p, a in valid]) if valid else None

    # Confidence interval (~10% margin)
    margin = predicted * 0.10
    lower = np.maximum(predicted - margin, 0)
    upper = predicted + margin

    # === Графік ===
    # Історія (останні 30 днів)
    hist_start = max(0, date_idx - 29)
    hist = daily.iloc[hist_start : date_idx + 1]

    fig = go.Figure()

    # Історія
    fig.add_trace(go.Scatter(
        x=hist["date"], y=hist["demand"],
        mode="lines", name="Історія",
        line=dict(color="#636EFA", width=2),
    ))

    # Confidence interval
    fig.add_trace(go.Scatter(
        x=list(forecast_dates) + list(forecast_dates[::-1]),
        y=list(upper) + list(lower[::-1]),
        fill="toself",
        fillcolor="rgba(255,161,90,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Confidence (90%)",
    ))

    # Прогноз
    tier_label = f" (Tier {tier})" if tier else ""
    fig.add_trace(go.Scatter(
        x=forecast_dates, y=predicted,
        mode="lines+markers",
        name=f"Прогноз{tier_label}",
        line=dict(color="#FFA15A", width=2, dash="dash"),
        marker=dict(size=8),
    ))

    # Факт
    if show_actuals and len(actual) > 0:
        fig.add_trace(go.Scatter(
            x=forecast_dates[:len(actual)], y=actual,
            mode="markers",
            name="Факт",
            marker=dict(color="#00CC96", size=10, symbol="diamond"),
        ))

    # З'єднуючий штрих
    fig.add_trace(go.Scatter(
        x=[hist["date"].iloc[-1], forecast_dates[0]],
        y=[hist["demand"].iloc[-1], predicted[0]],
        mode="lines",
        line=dict(color="#FFA15A", width=1, dash="dot"),
        showlegend=False,
    ))

    model_name = "MPT6 Ensemble" if method == "ensemble" else "Fallback (Rolling+Trend)"
    fig.update_layout(
        title=f"Прогноз попиту: {model_name}",
        xaxis_title="Дата",
        yaxis_title="Попит (бронювань/день)",
        hovermode="x unified",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Метрики
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("MAPE", f"{mape:.1f}%" if mape else "N/A")
    col_m2.metric("Avg прогноз", f"{np.mean(predicted):.1f}")
    col_m3.metric("Метод", model_name[:20])
    if tier:
        col_m4.metric("Tier", f"Tier {tier}" + (" (OTB)" if tier == 1 else ""))
    else:
        col_m4.metric("Горизонт", f"{horizon} днів")

    # Ваги MPT6
    if weights:
        with st.expander("Ваги MPT6 Ensemble"):
            weights_df = pd.DataFrame([
                {"Модель": k, "Вага": round(v, 4)}
                for k, v in sorted(weights.items(), key=lambda x: -x[1])
            ])
            fig_w = px.bar(
                weights_df, x="Вага", y="Модель",
                orientation="h", title="Ваги моделей",
                color="Вага", color_continuous_scale="Blues",
            )
            fig_w.update_layout(yaxis=dict(autorange="reversed"), height=250)
            st.plotly_chart(fig_w, use_container_width=True)

    # Per-model
    if per_model and len(per_model) > 1:
        with st.expander("Прогнози окремих моделей"):
            fig_m = go.Figure()
            colors = ["#EF553B", "#636EFA", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"]
            for i, (name, preds) in enumerate(per_model.items()):
                preds_arr = np.array(preds)[:horizon]
                fig_m.add_trace(go.Scatter(
                    x=forecast_dates[:len(preds_arr)], y=preds_arr,
                    mode="lines", name=name,
                    line=dict(color=colors[i % len(colors)], dash="dot"),
                    opacity=0.7,
                ))
            if show_actuals and len(actual) > 0:
                fig_m.add_trace(go.Scatter(
                    x=forecast_dates[:len(actual)], y=actual,
                    mode="markers", name="Факт",
                    marker=dict(color="black", size=8, symbol="diamond"),
                ))
            fig_m.update_layout(
                title="Порівняння моделей",
                xaxis_title="Дата", yaxis_title="Попит",
                hovermode="x unified", height=350,
            )
            st.plotly_chart(fig_m, use_container_width=True)

    # Таблиця
    with st.expander("Детальний прогноз"):
        table = {
            "Дата": [d.strftime("%Y-%m-%d") for d in forecast_dates],
            "Прогноз": [round(float(p), 1) for p in predicted],
            "Мін (90%)": [round(float(l), 1) for l in lower],
            "Макс (90%)": [round(float(u), 1) for u in upper],
        }
        if show_actuals and len(actual) > 0:
            table["Факт"] = list(actual) + [None] * (horizon - len(actual))
        st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)

# --- Історичні дані (завжди показуються) ---
st.markdown("---")
st.subheader("Історичні дані попиту")

recent = daily.tail(90)
fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(
    x=recent["date"], y=recent["demand"],
    mode="lines", name="Фактичний попит",
    line=dict(color="gray"),
))
fig_hist.update_layout(
    title="Фактичний попит (останні 90 днів)",
    xaxis_title="Дата", yaxis_title="Попит",
)
st.plotly_chart(fig_hist, use_container_width=True)
