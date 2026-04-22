"""
Сторінка 5: Інформація про модель.

Відображає:
- Two-Tier архітектура MPT6 Ensemble
- Порівняння 6 моделей з вагами Tier 1 / Tier 2
- Feature importance (що впливає на прогноз)
- Конфігурація моделі
"""
import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Model Info", page_icon="\U0001f916", layout="wide")
st.title("Інформація про модель")

PROJECT_DIR = Path(__file__).parent.parent.parent.parent
MODELS_DIR = PROJECT_DIR / "models" / "best_model"
ENSEMBLE_DIR = PROJECT_DIR / "models" / "ensemble"
DATA_DIR = PROJECT_DIR / "data" / "processed"

# === MPT6 Ensemble Info ===
ensemble_meta_path = ENSEMBLE_DIR / "ensemble_metadata.json"
if ensemble_meta_path.exists():
    with open(ensemble_meta_path) as f:
        meta = json.load(f)

    st.subheader("MPT6 Ensemble (Two-Tier)")

    # Метрики по тірах
    tier1 = meta.get("tier1", {})
    tier2 = meta.get("tier2", {})

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tier 1 MAPE", f"{tier1.get('mape', '?')}%",
                help="7-day + OTB features. CatBoost + LightGBM домінують.")
    col2.metric("Tier 2 MAPE", f"{tier2.get('mape', '?')}%",
                help="До 30 днів, без OTB. Всі 6 моделей.")
    col3.metric("Моделей", meta.get("model_count", 6))
    col4.metric("Версія", meta.get("version", "?"))

    # Two-Tier опис
    st.markdown("---")
    st.subheader("Two-Tier архітектура")

    st.markdown("""
    | Tier | Горизонт | OTB | MAPE | Ключові моделі |
    |------|----------|-----|------|---------------|
    | **Tier 1** | 1-7 днів | Так | ~6% | CatBoost (67%), LightGBM (31%) |
    | **Tier 2** | 8-30 днів | Ні | ~19% | CatBoost (30%), LSTM (26%), STL+LGB (21%) |

    **OTB (On-the-Books)** -- forward-looking ознаки: кількість вже підтверджених
    бронювань на T+1..T+7. Дає пряму інформацію про майбутній попит.

    **MPT (Modern Portfolio Theory)** -- мінімізація дисперсії помилок ансамблю
    через оптимальне зважування, аналогічно диверсифікації інвестиційного портфеля.
    """)

    # Таблиця порівняння: 6 моделей × ваги
    st.markdown("---")
    st.subheader("Порівняння моделей")

    tier1_w = tier1.get("weights", {})
    tier2_w = tier2.get("weights", {})
    model_names = meta.get("model_names", list(tier2_w.keys()))

    comparison_data = []
    for name in model_names:
        w1 = tier1_w.get(name, 0)
        w2 = tier2_w.get(name, 0)
        desc = {
            "SARIMAX": "Статистична: ARIMA + сезонність + свята (exog)",
            "ETS": "Holt-Winters: тренд + сезонність (7 днів)",
            "LightGBM": "Gradient Boosting (MAPE loss, MultiOutput)",
            "CatBoost": "Ordered Boosting (RMSE loss, MultiOutput)",
            "LSTM+RC": "Нейромережа з пам'яттю + Residual Correction",
            "STL+LightGBM": "Сезонна декомпозиція + LightGBM на залишках",
        }
        comparison_data.append({
            "Модель": name,
            "Tier 1 (OTB)": f"{w1:.1%}",
            "Tier 2": f"{w2:.1%}",
            "Тип": desc.get(name, ""),
        })

    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    # Візуалізація ваг
    col_w1, col_w2 = st.columns(2)

    with col_w1:
        if tier1_w:
            fig_t1 = px.bar(
                pd.DataFrame([{"Модель": k, "Вага": v} for k, v in tier1_w.items()
                              if v > 0.001]).sort_values("Вага", ascending=True),
                x="Вага", y="Модель", orientation="h",
                title="Ваги Tier 1 (OTB, 7 днів)",
                color="Вага", color_continuous_scale="Greens",
            )
            fig_t1.update_layout(height=250)
            st.plotly_chart(fig_t1, use_container_width=True)

    with col_w2:
        if tier2_w:
            fig_t2 = px.bar(
                pd.DataFrame([{"Модель": k, "Вага": v} for k, v in tier2_w.items()
                              if v > 0.001]).sort_values("Вага", ascending=True),
                x="Вага", y="Модель", orientation="h",
                title="Ваги Tier 2 (до 30 днів)",
                color="Вага", color_continuous_scale="Blues",
            )
            fig_t2.update_layout(height=250)
            st.plotly_chart(fig_t2, use_container_width=True)

    # Порівняння з baseline
    st.markdown("---")
    st.subheader("Покращення відносно baseline")

    baselines = pd.DataFrame({
        "Модель": ["SARIMA (baseline)", "Одна LSTM", "MPT6 Tier 2", "MPT6 Tier 1 (OTB)"],
        "MAPE (%)": [21.0, 15.5, tier2.get("mape", 19.0), tier1.get("mape", 6.1)],
        "Підхід": [
            "Статистична модель, тільки часовий ряд",
            "RF відбір ознак + Bidirectional LSTM",
            "6 моделей, MPT ваги (без OTB)",
            "6 моделей, MPT ваги + OTB features",
        ],
    })
    st.dataframe(baselines, use_container_width=True, hide_index=True)

    best_mape = tier1.get("mape", 6.1)
    improvement = ((21.0 - best_mape) / 21.0) * 100
    st.success(f"MPT6 Ensemble (Tier 1) краще за SARIMA baseline на {improvement:.0f}%: "
               f"21.0% -> {best_mape}% MAPE")

    # Конфігурація
    st.markdown("---")
    st.subheader("Конфігурація")
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.markdown("**Параметри:**")
        st.markdown(f"""
        - Window Size: **{meta.get('window_size', 14)}** днів
        - Horizon: **{meta.get('horizon', 7)}** днів
        - LSTM ознак: **{meta.get('n_features', '?')}**
        - Tabular ознак: **{len(meta.get('tabular_feature_cols', []))}**
        """)

    with col_c2:
        st.markdown("**Відібрані ознаки (RF):**")
        for i, feat in enumerate(meta.get("selected_features", []), 1):
            st.markdown(f"{i}. `{feat}`")

else:
    # --- Fallback: стара LSTM metadata ---
    meta_path = MODELS_DIR / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)

        st.subheader("Метрики моделі LSTM")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("MAPE", f"{metadata['mape']:.2f}%")
        col2.metric("MAE", f"{metadata['mae']:.2f}")
        col3.metric("RMSE", f"{metadata['rmse']:.2f}")
        col4.metric("Версія", metadata["version"])

        comparison = pd.DataFrame({
            "Модель": ["SARIMA (baseline)", "RF+LSTM (гібридна)"],
            "MAPE (%)": [20.7, metadata["mape"]],
        })
        st.dataframe(comparison, use_container_width=True)
    else:
        st.warning("Metadata моделі не знайдено. Запустіть: `make train-ensemble`")

# --- Feature Importance ---
st.markdown("---")
st.subheader("Важливість ознак (Random Forest)")

importance_path = DATA_DIR / "feature_importances.parquet"
if importance_path.exists():
    importance_df = pd.read_parquet(importance_path)

    fig_imp = px.bar(
        importance_df.head(20),
        x="importance",
        y="feature",
        orientation="h",
        title="Top-20 ознак за важливістю (Random Forest)",
        labels={"importance": "Важливість", "feature": "Ознака"},
    )
    fig_imp.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("""
    **Як читати цей графік:**
    Кожна ознака отримує "оцінку важливості" від Random Forest.
    Ознаки з вищою важливістю мають більший вплив на прогноз попиту.
    Тільки top-ознаки передаються в моделі ансамблю.
    """)
else:
    st.info("Feature importances недоступні. Запустіть pipeline: `make train`")
